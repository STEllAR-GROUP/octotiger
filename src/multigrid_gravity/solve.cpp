// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/multigrid.hpp"
#include "comm.h"
#include "poisson/poisson.h"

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
    double source_scale;
    double inverse_width;
    std::array<double, 4> source_moments{};
    bool invalid_input = false;
};

class gravity_block final : public detail::Poisson {
public:
    explicit gravity_block(solve_state& state) : state_(state) {}

    solve_result run(const solve_options& o, const cell_visitor& visit) {
        h0 = 2 * o.half_width / OCTOTIGER_GRIDDIM;
        set_max_level_allowed(o.max_level);
        init();
        if (state_.input.refine) {
            for (int level = 0; level < o.max_level; ++level) {
                // Each pass introduces at most one level and enforces proper nesting.
                if (!check_for_refine()) break;
            }
        } else {
            refine_uniformly();
        }
        prepare_blocks();
        for (int n = 0; n < get_local_node_cnt(); ++n) {
            static_cast<gravity_block*>(get_local_node(n))->initialize();
        }

        if (state_.input.boundary_potential) {
            set_physical_boundaries([this](double x, double y, double z) {
                try {
                    const double value = state_.input.boundary_potential(x, y, z);
                    if (std::isfinite(value)) return value;
                } catch (...) {
                    // Propagate failures collectively before starting the cycle.
                }
                state_.invalid_input = true;
                return 0.0;
            });
        }
        auto& moments = state_.source_moments;
        if (state_.invalid_input) moments[0] = std::numeric_limits<double>::infinity();
        if (detail::MPI_size() > 1) {
            MPI_Allreduce(MPI_IN_PLACE, moments.data(), state_.input.boundary_potential ? 1 : 4,
                MPI_DOUBLE, MPI_SUM, detail::mpi_comm());
        }
        const double source_norm = moments[0];
        if (!std::isfinite(source_norm)) {
            throw std::domain_error("Invalid multigrid density, boundary potential or refinement callback");
        }
        if (!state_.input.boundary_potential) {
            compute_physical_boundaries(moments);
        }
        exchange_potential();

        const double threshold = std::max(o.absolute_tolerance, o.relative_tolerance * source_norm);
        solve_result result{0, 0.0, false};
        do {
            result.residual = vcycle();
            ++result.cycles;
            if (!std::isfinite(result.residual)) {
                throw std::runtime_error("Nonfinite multigrid Poisson residual");
            }
            result.converged = result.residual <= threshold;
        } while (!result.converged && result.cycles < o.max_cycles);

        if (visit) {
            for (int n = 0; n < get_local_node_cnt(); ++n) {
                static_cast<const gravity_block*>(get_local_node(n))->visit_cells(visit);
            }
        }
        return result;
    }

private:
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

    void initialize() {
        clear_potential(); // Zero initial guess, including coarse/fine halos.
        std::array<double, 4> block_sum{};
        for_each_uncovered_cell([&](int i, int j, int k) {
            const cell c = geometry(i, j, k);
            double source = 0.0;
            try {
                source = state_.source_scale * state_.input.density(c);
            } catch (...) {
                state_.invalid_input = true;
            }
            if (!(source >= 0) || !std::isfinite(source)) state_.invalid_input = true;
            set_source(i, j, k, source);
            block_sum[0] += source;
            if (!state_.input.boundary_potential) {
                block_sum[1] += source * (c.x * state_.inverse_width);
                block_sum[2] += source * (c.y * state_.inverse_width);
                block_sum[3] += source * (c.z * state_.inverse_width);
            }
        });
        const double h = get_dx();
        const double volume = h * h * h;
        for (std::size_t m = 0; m < block_sum.size(); ++m) {
            state_.source_moments[m] += block_sum[m] * volume;
        }
    }

    void visit_cells(const cell_visitor& visit) const {
        for_each_uncovered_cell([&](int i, int j, int k) {
            visit(geometry(i, j, k), get_phi(i, j, k), {{
                0.5 * (get_fx(i, j, k) + get_fx(i + 1, j, k)),
                0.5 * (get_fy(i, j, k) + get_fy(i, j + 1, k)),
                0.5 * (get_fz(i, j, k) + get_fz(i, j, k + 1))}});
        });
    }

    solve_state& state_;
};

} // namespace

solve_result solve(MPI_Comm comm, const solve_options& options, const problem& input,
    const cell_visitor& visit) {
    if (!(options.half_width > 0) || !std::isfinite(2 * options.half_width) ||
        !(options.gravitational_constant > 0) || !std::isfinite(four_pi * options.gravitational_constant) ||
        options.max_level < 0 ||
        options.max_cycles < 1 || !(options.absolute_tolerance >= 0) ||
        !(options.relative_tolerance >= 0) || !std::isfinite(options.absolute_tolerance) ||
        !std::isfinite(options.relative_tolerance)) {
        throw std::invalid_argument("Invalid multigrid gravity solve options");
    }
    detail::Communicator context(comm);
    struct type_guard {
        ~type_guard() { detail::MultiGrid::release_mpi_types(); }
    } types;
    solve_state state{input, four_pi * options.gravitational_constant, 0.5 / options.half_width};
    gravity_block root(state);
    return root.run(options, visit);
}

} // namespace octotiger::multigrid
