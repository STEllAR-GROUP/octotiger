#include <silo.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using vector3 = std::array<long double, 3>;
using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using field_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;

long double squared_norm(const vector3& v) {
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

struct balance {
    vector3 net_force{}, net_torque{};
    long double sum_force = 0, sum_torque = 0;

    void add(long double mass, const vector3& position, const vector3& g) {
        const vector3 torque = {position[1] * g[2] - position[2] * g[1],
            position[2] * g[0] - position[0] * g[2], position[0] * g[1] - position[1] * g[0]};
        for (int d = 0; d < 3; ++d) {
            net_force[d] += mass * g[d];
            net_torque[d] += mass * torque[d];
        }
        sum_force += mass * std::sqrt(squared_norm(g));
        sum_torque += mass * std::sqrt(squared_norm(torque));
    }
};

struct force_difference {
    long double reference = 0, error = 0, peak_reference = 0, peak_error = 0;

    void add(long double mass, const vector3& a, const vector3& b) {
        vector3 delta = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        const auto a2 = squared_norm(a), d2 = squared_norm(delta);
        reference += mass * a2;
        error += mass * d2;
        peak_reference = std::max(peak_reference, a2);
        peak_error = std::max(peak_error, d2);
    }
};

// The probe is a coarse leaf whose neighbor on the negative x face contains
// the whole sphere in its eight fine cells. Coordinates are binary fractions.
struct amr_probe {
    static constexpr long double coarse_dx = 1.0L / 16;
    static constexpr vector3 target = {17.0L / 32, 21.0L / 32, 5.0L / 32};
    static constexpr vector3 parent = {target[0] - coarse_dx, target[1], target[2]};
    vector3 reference{};
    std::array<vector3, 2> measured{};
    int targets = 0, children = 0;
    long double child_mass = 0, outside_mass = 0;
    long double min_mass = std::numeric_limits<long double>::max(), max_mass = 0;

    void add(long double dx, long double mass, const vector3& x, const std::array<vector3, 4>& g) {
        if (x == target) {
            if (dx != coarse_dx) throw std::runtime_error("probe is not a coarse leaf cell");
            ++targets;
            measured = {g[0], g[1]};
        } else {
            const vector3 r = {x[0] - target[0], x[1] - target[1], x[2] - target[2]};
            const auto r2 = squared_norm(r);
            // G in the CGS units of the saved density, coordinates and acceleration.
            const auto scale = 6.67259e-8L * mass / (r2 * std::sqrt(r2));
            for (int d = 0; d < 3; ++d) reference[d] += scale * r[d];
        }
        if (std::abs(x[0] - parent[0]) < coarse_dx / 2 &&
            std::abs(x[1] - parent[1]) < coarse_dx / 2 && std::abs(x[2] - parent[2]) < coarse_dx / 2) {
            if (dx != coarse_dx / 2) throw std::runtime_error("sphere is not on the fine side");
            ++children;
            child_mass += mass;
            min_mass = std::min(min_mass, mass);
            max_mass = std::max(max_mass, mass);
        } else {
            outside_mass += mass;
        }
    }

    bool agrees() const {
        if (targets != 1 || children != 8 || std::abs(child_mass - 1) > 0.01L ||
            min_mass < 1e-6L || max_mass < 2 * min_mass || outside_mass > 1e-18L) {
            throw std::runtime_error("expected one coarse probe and eight unequally populated fine sources");
        }
        bool success = true;
        for (std::size_t mode = 0; mode < measured.size(); ++mode) {
            vector3 delta;
            for (int d = 0; d < 3; ++d) delta[d] = measured[mode][d] - reference[d];
            const auto error = std::sqrt(squared_norm(delta) / squared_norm(reference));
            std::cout << (mode == 0 ? "Cartesian" : "STF") << " coarse probe relative force error " << error << '\n';
            success &= error < 128 * std::numeric_limits<double>::epsilon();
        }
        return success;
    }
};

field_ptr read_field(DBfile* db, const std::string& name, int size) {
    field_ptr field(DBGetQuadvar(db, name.c_str()), &DBFreeQuadvar);
    if (!field || field->datatype != DB_DOUBLE || field->nvals != 1 || field->nels != size) {
        throw std::runtime_error("invalid Silo field " + name);
    }
    return field;
}
}

int main(int argc, char** argv) {
    // Argument order is raw/STF with correction off, then raw/STF with correction on.
    const bool check_probe = argc == 4 && std::string(argv[1]) == "--amr-probe";
    const bool higher_order = argc == 6 && (std::string(argv[1]) == "--higher-order" || std::string(argv[1]) == "--quartic");
    if (!check_probe && !higher_order && argc != 5) throw std::runtime_error("expected four Silo files or --amr-probe and two files");
    amr_probe probe;
    std::vector<file_ptr> files;
    for (int i = (check_probe || higher_order) ? 2 : 1; i < argc; ++i) {
        files.emplace_back(DBOpen(argv[i], DB_UNKNOWN, DB_READ), &DBClose);
        if (!files.back()) throw std::runtime_error("cannot open " + std::string(argv[i]));
    }
    std::vector<std::string> blocks;
    for (auto& file : files) {
        auto* toc = DBGetToc(file.get());
        if (!toc || !toc->ndir) throw std::runtime_error("missing block directory");
        std::vector<std::string> dirs(toc->dir_names, toc->dir_names + toc->ndir);
        std::sort(dirs.begin(), dirs.end());
        if (blocks.empty()) blocks = std::move(dirs);
        else if (blocks != dirs) throw std::runtime_error("raw/STF runs used different meshes");
    }
    std::array<balance, 4> totals{};
    std::array<force_difference, 2> differences{};
    std::map<double, int> blocks_by_spacing;
    std::size_t count = 0;
    for (const auto& block : blocks) {
        if (block.empty() || block.find_first_not_of("01234567") != std::string::npos) continue;
        // All four solves use the same static mesh and the same single populated species.
        std::unique_ptr<DBquadmesh, decltype(&DBFreeQuadmesh)> mesh(
            DBGetQuadmesh(files[0].get(), (block + "/quadmesh").c_str()), &DBFreeQuadmesh);
        if (!mesh || mesh->datatype != DB_DOUBLE || mesh->ndims != 3 || mesh->coordtype != DB_COLLINEAR) {
            throw std::runtime_error("invalid mesh for block " + block);
        }
        const int nx = mesh->dims[0] - 1, ny = mesh->dims[1] - 1, nz = mesh->dims[2] - 1;
        const int size = nx * ny * nz;
        const auto density = read_field(files[0].get(), block + "/rho_1", size);
        std::vector<field_ptr> gravity;
        for (auto& file : files) {
            for (const auto* component : {"/gx", "/gy", "/gz"}) {
                gravity.push_back(read_field(file.get(), block + component, size));
            }
        }
        const auto* x = static_cast<const double*>(mesh->coords[0]);
        const auto* y = static_cast<const double*>(mesh->coords[1]);
        const auto* z = static_cast<const double*>(mesh->coords[2]);
        const long double volume = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0]);
        ++blocks_by_spacing[x[1] - x[0]];
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int n = i + nx * (j + ny * k);
                    const vector3 position = {(x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2, (z[k] + z[k + 1]) / 2};
                    const long double mass = volume * static_cast<const double*>(density->vals[0])[n];
                    std::array<vector3, 4> g;
                    for (std::size_t mode = 0; mode < files.size(); ++mode) {
                        for (int d = 0; d < 3; ++d) {
                            g[mode][d] = static_cast<const double*>(gravity[3 * mode + d]->vals[0])[n];
                        }
                        if (!check_probe) totals[mode].add(mass, position, g[mode]);
                    }
                    if (check_probe) {
                        probe.add(x[1] - x[0], mass, position, g);
                        continue;
                    }
                    differences[0].add(mass, g[0], g[1]);
                    differences[1].add(mass, g[2], g[3]);
                }
            }
        }
        count += size;
    }
    if (check_probe) return probe.agrees() ? 0 : 1;
    const auto tolerance = 128 * std::numeric_limits<double>::epsilon();
    bool success = count != 0;
    std::cout << "Leaf cells " << count << '\n';
    for (const auto& [spacing, block_count] : blocks_by_spacing) {
        std::cout << block_count << " leaf blocks, zone width " << spacing << '\n';
    }
    const char* names[] = {"raw uncorrected", "STF uncorrected", "raw corrected", "STF corrected"};
    for (int mode = 0; mode < 4; ++mode) {
        const auto& t = totals[mode];
        const auto force = std::sqrt(squared_norm(t.net_force)) / t.sum_force;
        const auto torque = std::sqrt(squared_norm(t.net_torque)) / t.sum_torque;
        std::cout << names[mode] << " residual force " << force << " torque " << torque << '\n';
        // Verify that this density actually exposes a torque imbalance when correction is disabled.
        success &= force < tolerance && (mode < 2 ? torque > 100 * tolerance : torque < tolerance);
    }
    for (int correction = 0; correction < 2; ++correction) {
        const auto& diff = differences[correction];
        const auto rms = std::sqrt(diff.error / diff.reference);
        const auto peak = std::sqrt(diff.peak_error / diff.peak_reference);
        std::cout << "raw/STF " << (correction ? "corrected" : "uncorrected") << " relative acceleration delta, mass-weighted RMS "
                  << rms << " peak " << peak << '\n';
        // Bound the radial change on this fixture while allowing for different subgrid sizes.
        success &= (correction && !higher_order) ? (rms > 100 * tolerance && rms < 0.01L && peak < 0.02L)
                              : (rms < tolerance && peak < tolerance);
    }
    return success ? 0 : 1;
}
