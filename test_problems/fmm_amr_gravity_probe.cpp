// Distributed under the Boost Software License, Version 1.0.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <silo.h>

namespace {
using vector3 = std::array<long double, 3>;
using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using field_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;

long double squared_norm(vector3 const & v) {
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

// The probe is a coarse leaf whose neighbor on the negative x face contains
// the whole sphere in its eight fine cells. Coordinates are binary fractions.
struct amr_probe {
    static constexpr long double coarse_dx = 1.0L / 16;
    static constexpr vector3 target = {17.0L / 32, 21.0L / 32, 5.0L / 32};
    static constexpr vector3 parent = {target[0] - coarse_dx, target[1], target[2]};
    vector3 reference{};
    vector3 measured{};
    int targets = 0, children = 0;
    long double child_mass = 0, outside_mass = 0;
    long double min_mass = std::numeric_limits<long double>::max(), max_mass = 0;

    void add(long double dx, long double mass, vector3 const & x, vector3 const & g) {
        if (x == target) {
            if (dx != coarse_dx) throw std::runtime_error("probe is not a coarse leaf cell");
            ++targets;
            measured = g;
        } else {
            vector3 const r = {x[0] - target[0], x[1] - target[1], x[2] - target[2]};
            auto const r2 = squared_norm(r);
            // G in the CGS units of the saved density, coordinates and acceleration.
            auto const scale = 6.67259e-8L * mass / (r2 * std::sqrt(r2));
            for (int d = 0; d < 3; ++d) {
                reference[d] += scale * r[d];
            }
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
        vector3 delta;
        for (int d = 0; d < 3; ++d) {
            delta[d] = measured[d] - reference[d];
        }
        auto const error = std::sqrt(squared_norm(delta) / squared_norm(reference));
        std::cout << "Cartesian coarse probe relative force error " << error << '\n';
        return error < 128 * std::numeric_limits<double>::epsilon();
    }
};

field_ptr read_field(DBfile * db, std::string const & name, int size) {
    field_ptr field(DBGetQuadvar(db, name.c_str()), &DBFreeQuadvar);
    if (!field || field->datatype != DB_DOUBLE || field->nvals != 1 || field->nels != size) {
        throw std::runtime_error("invalid Silo field " + name);
    }
    return field;
}
}

int main(int argc, char ** argv) {
    if (argc != 2) throw std::runtime_error("expected one Silo file");
    amr_probe probe;
    file_ptr file(DBOpen(argv[1], DB_UNKNOWN, DB_READ), &DBClose);
    if (!file) throw std::runtime_error("cannot open " + std::string(argv[1]));
    auto * toc = DBGetToc(file.get());
    if (!toc || !toc->ndir) throw std::runtime_error("missing block directory");
    std::vector<std::string> blocks(toc->dir_names, toc->dir_names + toc->ndir);
    std::sort(blocks.begin(), blocks.end());
    for (auto const & block : blocks) {
        if (block.empty() || block.find_first_not_of("01234567") != std::string::npos) continue;
        std::unique_ptr<DBquadmesh, decltype(&DBFreeQuadmesh)> mesh(
            DBGetQuadmesh(file.get(), (block + "/quadmesh").c_str()), &DBFreeQuadmesh);
        if (!mesh || mesh->datatype != DB_DOUBLE || mesh->ndims != 3 || mesh->coordtype != DB_COLLINEAR) {
            throw std::runtime_error("invalid mesh for block " + block);
        }
        int const nx = mesh->dims[0] - 1, ny = mesh->dims[1] - 1, nz = mesh->dims[2] - 1;
        int const size = nx * ny * nz;
        auto const density = read_field(file.get(), block + "/rho_1", size);
        std::array<field_ptr, 3> const gravity = {read_field(file.get(), block + "/gx", size),
            read_field(file.get(), block + "/gy", size), read_field(file.get(), block + "/gz", size)};
        auto const * x = static_cast<double const *>(mesh->coords[0]);
        auto const * y = static_cast<double const *>(mesh->coords[1]);
        auto const * z = static_cast<double const *>(mesh->coords[2]);
        long double const volume = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0]);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    int const n = i + nx * (j + ny * k);
                    vector3 const position = {(x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2, (z[k] + z[k + 1]) / 2};
                    long double const mass = volume * static_cast<double const *>(density->vals[0])[n];
                    vector3 g;
                    for (int d = 0; d < 3; ++d) {
                        g[d] = static_cast<double const *>(gravity[d]->vals[0])[n];
                    }
                    probe.add(x[1] - x[0], mass, position, g);
                }
            }
        }
    }
    return probe.agrees() ? 0 : 1;
}
