// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/multigrid_mesh.hpp"
#include "comm.h"
#include "poisson/poisson.h"
#include "poisson/hanawa_boundary_plan.hpp"
#include <optional>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace octotiger::multigrid {
namespace {

constexpr double four_pi = 12.56637061435917295385;

// All blocks reference the same problem on their process. The octree owns the
// child blocks. Density and solution fields reside only on the owning rank.
struct solve_state {
    const problem& input;
    const mesh_fields* mesh;
    double source_scale;
    double inverse_width;
    bool signed_source;
    // L1 source norm, three first moments, and (for signed isolated solves)
    // the signed source integral. Share one reduction across these scalars.
    std::array<double, 5> source_moments{};
    bool invalid_input = false;
    bool converged_potential = false;
    std::unique_ptr<detail::FourthOrderHalo> fourth_halo{};
    std::unique_ptr<detail::FourthOrderHalo> stage_halo{};
    std::optional<detail::HanawaBoundaryPlan> boundary_rows{};
};

class gravity_block final : public detail::Poisson {
public:
    explicit gravity_block(solve_state& state) : state_(state) {}

    void prepare(const solve_options& o, const std::vector<mesh_block>* local) {
        h0 = 2 * o.half_width / OCTOTIGER_GRIDDIM;
        init();
        if (local) {
            import_mesh(*local);
        } else {
            set_max_level_allowed(o.max_level);
            if (state_.input.refine) {
                for (int level = 0; level < o.max_level; ++level) {
                    // Each pass introduces at most one level and enforces proper nesting.
                    if (!check_for_refine()) break;
                }
            } else {
                refine_uniformly();
            }
            compute_distribution();
            find_local_nodes();
        }
        prepare_blocks();
        volume_potential = o.hanawa_mullen;
        fourth_order = volume_potential || o.spatial_order == 4;
        if (fourth_order)
            state_.fourth_halo = std::make_unique<detail::FourthOrderHalo>(false, o.cuda);
        direct_defect = volume_potential && state_.fourth_halo->uniform();
        if (volume_potential && state_.mesh && state_.mesh->stage_potential) {
            int failed = 0;
            for (int n = 0; n < get_local_node_cnt(); ++n) {
                auto& block = static_cast<gravity_block&>(*get_local_node(n));
                if (!block.wide())
                    continue;
                try {
                    auto* buffer = state_.mesh->stage_potential(n);
                    if (!buffer)
                        failed = 1;
                    block.set_stage_output(buffer);
                } catch (...) {
                    failed = 1;
                }
            }
            MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, detail::mpi_comm());
            if (failed)
                throw std::runtime_error("Cannot allocate stage gravity potentials");
            state_.stage_halo = std::make_unique<detail::FourthOrderHalo>(true);
        }
        if (volume_potential && !state_.input.boundary_potential)
            state_.boundary_rows.emplace(detail::FourthOrderHalo::isolated_boundary_plan(state_.stage_halo.get()));
    }

    solve_result run(const solve_options& o, const cell_visitor& visit) {
        const bool warm_start = state_.converged_potential;
        state_.converged_potential = false;
        state_.source_moments = {};
        for (int n = 0; n < get_local_node_cnt(); ++n) {
            auto& block = static_cast<gravity_block&>(*get_local_node(n));
            if (!warm_start) block.clear_potential();
            if (state_.mesh) {
                block.initialize([&](int i, int j, int k, const cell&) {
                    return state_.mesh->density(n, i - 1, j - 1, k - 1);
                });
            } else {
                block.initialize([&](int, int, int, const cell& c) { return state_.input.density(c); });
            }
        }

        if (state_.input.boundary_potential) {
            set_physical_boundaries(
                [this](double x, double y, double z) {
                    try {
                        const double value = state_.input.boundary_potential(x, y, z);
                        if (std::isfinite(value))
                            return value;
                    } catch (...) {
                        // Propagate failures collectively before starting the cycle.
                    }
                    state_.invalid_input = true;
                    return 0.0;
                },
                state_.stage_halo.get());
        }
        auto& moments = state_.source_moments;
        if (state_.invalid_input) {
            moments[0] = std::numeric_limits<double>::infinity();
            state_.invalid_input = false;
        }
        if (detail::MPI_size() > 1) {
            const int count = state_.input.boundary_potential ? 1 : (state_.signed_source ? 5 : 4);
            MPI_Allreduce(MPI_IN_PLACE, moments.data(), count,
                MPI_DOUBLE, MPI_SUM, detail::mpi_comm());
        }
        const double source_norm = moments[0];
        if (!std::isfinite(source_norm)) {
            throw std::domain_error("Invalid multigrid density, boundary potential or refinement callback");
        }
        if (!state_.input.boundary_potential) {
            if (warm_start && source_norm == 0.0) {
                for (int n = 0; n < get_local_node_cnt(); ++n) {
                    static_cast<gravity_block&>(*get_local_node(n)).clear_potential();
                }
            }
            const std::array<double, 4> mass_moments{
                state_.signed_source ? moments[4] : source_norm, moments[1], moments[2], moments[3]};
            compute_physical_boundaries(mass_moments, o.boundary_multipole_degree,
                state_.boundary_rows ? &*state_.boundary_rows : nullptr,
                state_.signed_source && source_norm != 0.0);
        }
        if (fourth_order)
            fourth_residual(*state_.fourth_halo);
        else
            exchange_potential();

        const double threshold = std::max(o.absolute_tolerance, o.relative_tolerance * source_norm);
        solve_result result{0, 0.0, false};
        do {
            result.residual = vcycle(state_.fourth_halo.get());
            ++result.cycles;
            if (!std::isfinite(result.residual)) {
                if (state_.fourth_halo && !state_.fourth_halo->cuda_error().empty())
                    throw std::runtime_error("CUDA Poisson operator failed: " +
                                             state_.fourth_halo->cuda_error());
                throw std::runtime_error("Nonfinite multigrid Poisson residual");
            }
            result.converged = result.residual <= threshold;
        } while (!result.converged && result.cycles < o.max_cycles);

        state_.converged_potential = result.converged;
        if (fourth_order)
            detail::FourthOrderHalo::restore_interiors();
        if (result.converged && state_.stage_halo)
            state_.stage_halo->exchange();
        if (state_.input.boundary_flux) {
            for (int n = 0; n < get_local_node_cnt(); ++n)
                static_cast<gravity_block&>(*get_local_node(n)).visit_boundary_flux();
        }
        if (state_.mesh && state_.mesh->store && result.converged) {
            for (int n = 0; n < get_local_node_cnt(); ++n) {
                const auto& block = static_cast<const gravity_block&>(*get_local_node(n));
                block.visit_cells([&](int i, int j, int k, double phi, const std::array<double, 3>& g) {
                    state_.mesh->store(n, i - 1, j - 1, k - 1, phi, g);
                });
            }
        } else if (visit) {
            for (int n = 0; n < get_local_node_cnt(); ++n) {
                const auto& block = static_cast<const gravity_block&>(*get_local_node(n));
                block.visit_cells([&](int i, int j, int k, double phi, const std::array<double, 3>& g) {
                    visit(block.geometry(i,j,k), phi, g);
                });
            }
        }
        return result;
    }

private:
    void visit_boundary_flux() const {
        constexpr int n = OCTOTIGER_GRIDDIM;
        const double h = get_dx();
        for (int face = 0; face < 6; ++face) {
            if (!is_phys_bound(face)) continue;
            const int axis = face / 2, side = face & 1;
            const int a = (axis + 1) % 3, b = (axis + 2) % 3;
            const double sign = side ? 1.0 : -1.0;
            int c[3];
            c[axis] = side ? n : 1;
            for (c[b] = 1; c[b] <= n; ++c[b]) {
                for (c[a] = 1; c[a] <= n; ++c[a]) {
                    const int octant = (c[0] > n/2) + 2*(c[1] > n/2) + 4*(c[2] > n/2);
                    if (get_child(octant)) continue;
                    cell center = geometry(c[0], c[1], c[2]);
                    if (axis == 0) center.x += sign * h / 2;
                    if (axis == 1) center.y += sign * h / 2;
                    if (axis == 2) center.z += sign * h / 2;
                    const double g = face_force(axis, c[0] + (face == 1), c[1] + (face == 3),
                        c[2] + (face == 5));
                    state_.input.boundary_flux(center, face, sign * h * h * g);
                }
            }
        }
    }

    gravity_block* new_octnode() const override { return new gravity_block(state_); }

    void set_refine_flags() override {
        const int level = get_level() + 1;
        if (level > get_max_level_allowed()) return;
        const auto& parent = get_location();
        for (int n = 0; n < 8; ++n) {
            const detail::ChildIndex child(n);
            const std::array<int, 3> location{{2 * parent[0] + child.get_x(),
                2 * parent[1] + child.get_y(), 2 * parent[2] + child.get_z()}};
            try {
                set_refine_flag(child, state_.input.refine(level, location));
            } catch (...) {
                state_.invalid_input = true;
            }
        }
    }

    cell geometry(int i, int j, int k) const {
        return {xc(i), yc(j), zc(k), get_dx()};
    }

    template<class Density>
    void initialize(Density&& density) {
        std::array<double, 5> block_sum{};
        for_each_uncovered_cell([&](int i, int j, int k) {
            const cell c = geometry(i, j, k);
            double source = 0.0;
            try {
                source = state_.source_scale * density(i, j, k, c);
            } catch (...) {
                state_.invalid_input = true;
            }
            if ((!state_.signed_source && source < 0) || !std::isfinite(source)) state_.invalid_input = true;
            set_source(i, j, k, source);
            block_sum[0] += std::abs(source);
            if (!state_.input.boundary_potential) {
                if (state_.signed_source) block_sum[4] += source;
                block_sum[1] += source * (c.x * state_.inverse_width);
                block_sum[2] += source * (c.y * state_.inverse_width);
                block_sum[3] += source * (c.z * state_.inverse_width);
            }
        });
        const double h = get_dx();
        if (fourth_order && !state_.input.boundary_potential) {
            const double scale = h * state_.inverse_width;
            for_each_uncovered_cell([&](int i, int j, int k) {
                moment_surface(i, j, k, [&](int axis, int sign, double face) {
                    block_sum[axis + 1] += scale * sign * face;
                });
            });
        }
        const double volume = h * h * h;
        for (std::size_t m = 0; m < block_sum.size(); ++m) {
            state_.source_moments[m] += block_sum[m] * volume;
        }
    }

    template<class Visit>
    void visit_cells(Visit&& visit) const {
        for_each_uncovered_cell([&](int i, int j, int k) {
            if (fourth_order) {
                visit(i, j, k, get_phi(i, j, k), wide()->acceleration(i, j, k, get_dx()));
                return;
            }
            visit(i, j, k, get_phi(i, j, k), {{
                0.5 * (get_fx(i, j, k) + get_fx(i + 1, j, k)),
                0.5 * (get_fy(i, j, k) + get_fy(i, j + 1, k)),
                0.5 * (get_fz(i, j, k) + get_fz(i, j, k + 1))}});
        });
    }

    solve_state& state_;
};

struct mpi_types {
    ~mpi_types() { detail::MultiGrid::release_mpi_types(); }
};

solve_state make_state(const solve_options& options, const problem& input,
    const mesh_fields* fields, bool supplied_mesh) {
    if (options.cuda && !options.hanawa_mullen)
        throw std::invalid_argument("CUDA Poisson requires the Hanawa-Mullen discretization");
    if (options.spatial_order != 2 && options.spatial_order != 4)
        throw std::invalid_argument("multigrid_order must be 2 or 4");
    if (options.boundary_multipole_degree < 0 || options.boundary_multipole_degree > max_boundary_multipole_degree)
        throw std::invalid_argument("boundary_multipole_degree must be between 0 and 15");
    if (!(options.half_width > 0) || !std::isfinite(2 * options.half_width) ||
        !(options.gravitational_constant > 0) || !std::isfinite(four_pi * options.gravitational_constant) ||
        (!supplied_mesh && options.max_level < 0) ||
        options.max_cycles < 1 || !(options.absolute_tolerance >= 0) ||
        !(options.relative_tolerance >= 0) || !std::isfinite(options.absolute_tolerance) ||
        !std::isfinite(options.relative_tolerance)) {
        throw std::invalid_argument("Invalid multigrid gravity solve options");
    }
    return {input, fields, four_pi * options.gravitational_constant, 0.5 / options.half_width, options.signed_source};
}

struct hierarchy {
    solve_state state;
    detail::Communicator context;
    mpi_types types;
    gravity_block root;

    hierarchy(MPI_Comm comm, const solve_options& options, const problem& input,
        const mesh_fields* fields, const std::vector<mesh_block>* local)
      : state(make_state(options, input, fields, local != nullptr)), context(comm), root(state) {
        root.prepare(options, local);
    }
};

} // namespace

struct mesh_solver::implementation {
    solve_options options;
    mesh_fields fields;
    problem input;
    hierarchy tree;

    implementation(MPI_Comm comm, const solve_options& o, const std::vector<mesh_block>& local,
                   const mesh_fields& callbacks)
        : options(o), fields(callbacks), input{{}, {}, fields.boundary_potential, {}},
          tree(comm, options, input, &fields, &local) {}
};

mesh_solver::mesh_solver(MPI_Comm comm, const solve_options& options,
    const std::vector<mesh_block>& local, const mesh_fields& fields)
  : impl_(std::make_unique<implementation>(comm, options, local, fields)) {}

mesh_solver::~mesh_solver() = default;

solve_result mesh_solver::solve() {
    return impl_->tree.root.run(impl_->options, {});
}

solve_result solve(MPI_Comm comm, const solve_options& options, const problem& input,
    const cell_visitor& visit) {
    hierarchy tree(comm, options, input, nullptr, nullptr);
    return tree.root.run(options, visit);
}

solve_result solve_mesh(MPI_Comm comm, const solve_options& options,
    const std::vector<mesh_block>& local, const mesh_fields& fields) {
    const problem input{{}, {}, fields.boundary_potential, {}};
    hierarchy tree(comm, options, input, &fields, &local);
    return tree.root.run(options, {});
}

} // namespace octotiger::multigrid
