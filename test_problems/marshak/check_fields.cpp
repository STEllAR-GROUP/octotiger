// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <silo.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Expected original, restored, level and case\n";
        return 1;
    }
    using file = std::unique_ptr<DBfile, decltype(&DBClose)>;
    using variable = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
    file source(DBOpen(argv[1], DB_UNKNOWN, DB_READ), DBClose);
    file result(DBOpen(argv[2], DB_UNKNOWN, DB_READ), DBClose);
    if (!source || !result) {
        std::cerr << "Cannot open radiation snapshots\n";
        return 1;
    }

    const bool refined = std::stoi(argv[3]) == 1;
    bool have_flux = false;
    for (int leaf = 0; leaf < (refined ? 8 : 1); ++leaf) {
        // Octal block names are 1 for the root, 10 through 17 for its children.
        const std::string prefix = "/" + std::to_string(refined ? 10 + leaf : 1) + "/";
        for (const auto name : {"er", "fx", "fy", "fz"}) {
            const auto path = prefix + name;
            variable a(DBGetQuadvar(source.get(), path.c_str()), DBFreeQuadvar);
            variable b(DBGetQuadvar(result.get(), path.c_str()), DBFreeQuadvar);
            if (!a || !b || a->datatype != DB_DOUBLE || b->datatype != DB_DOUBLE ||
                a->nels == 0 || a->nels != b->nels) {
                std::cerr << "Invalid radiation field " << path << '\n';
                return 1;
            }
            const auto original = static_cast<const double*>(a->vals[0]);
            const auto actual = static_cast<const double*>(b->vals[0]);
            for (int i = 0; i < a->nels; ++i) {
                if (!std::isfinite(original[i]) || actual[i] != original[i] ||
                    (name[0] == 'e' && original[i] <= 0.)) {
                    std::cerr << path << '[' << i << "] expected " << original[i]
                              << ", got " << actual[i] << '\n';
                    return 1;
                }
                have_flux |= name[0] == 'f' && original[i] != 0.;
            }
        }
    }
    if (std::string(argv[4]) == "restart" && !have_flux) {
        std::cerr << "Checkpoint must contain nonzero radiation flux\n";
        return 1;
    }
    return 0;
}
