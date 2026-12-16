// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <silo.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

// The level-2 Marshak solution at t=1 is planar. Store one value per x
// plane, but compare every zone using the SILO diff -x 1 -R 1e-12 criterion.
int main(int argc, char** argv) {
    if (argc != 3) {
        return 1;
    }
    std::ifstream input(argv[1]);
    constexpr int nx = 8;
    constexpr const char* fields[] = {"egas", "tau", "er", "fx"};
    double profile[4 * nx][4];
    for (auto& row : profile) {
        for (double& v : row) {
            if (!(input >> v) || !std::isfinite(v)) {
                std::cerr << "Invalid reference profile\n";
                return 1;
            }
        }
    }
    std::unique_ptr<DBfile, decltype(&DBClose)> db(
        DBOpen(argv[2], DB_UNKNOWN, DB_READ), DBClose);
    if (!db) {
        return 1;
    }
    int count[4] = {};
    double largest[4] = {};
    for (int id = 64; id < 128; ++id) {
        std::ostringstream prefix;
        prefix << '/' << std::oct << id << '/';
        // The two octal digits after the root encode fine then coarse
        // octants. The high bit of each digit gives its x side.
        const int first = nx * (((id >> 5) & 1) + 2 * ((id >> 2) & 1));
        for (int f = 0; f < 4; ++f) {
            const auto path = prefix.str() + fields[f];
            std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)> var(
                DBGetQuadvar(db.get(), path.c_str()), DBFreeQuadvar);
            if (!var || var->datatype != DB_DOUBLE || var->nels != nx * nx * nx) {
                std::cerr << "Invalid field " << path << '\n';
                return 1;
            }
            const auto values = static_cast<const double*>(var->vals[0]);
            for (int i = 0; i < var->nels; ++i) {
                const double ref = profile[first + i % nx][f];
                const double value = values[i];
                if (!std::isfinite(value) || (f != 3 && value <= 0.)) {
                    std::cerr << path << '[' << i << "] invalid value " << value << '\n';
                    return 1;
                }
                const double error = std::abs(value - ref);
                if (error > 1.e-12 * (1. + std::abs(value) + std::abs(ref))) {
                    ++count[f];
                    largest[f] = std::max(largest[f], error);
                }
            }
        }
    }
    bool ok = true;
    for (int f = 0; f < 4; ++f) {
        if (count[f]) {
            std::cerr << fields[f] << " mismatches " << count[f]
                      << " max absolute error " << std::setprecision(17) << largest[f] << '\n';
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
