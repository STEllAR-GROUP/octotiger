// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <silo.h>

namespace {

using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using field_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;

field_ptr read_field(DBfile *file, std::string const &path) {
    field_ptr field(DBGetQuadvar(file, path.c_str()), DBFreeQuadvar);
    if (!field || field->datatype != DB_DOUBLE || field->centering != DB_ZONECENT ||
        field->nvals != 1 || field->ndims != 3 || field->dims[0] != 8 ||
        field->dims[1] != 8 || field->dims[2] != 8 || field->nels != 512 ||
        !field->vals || !field->vals[0] || !(std::abs(field->dtime - 1.0) <= 1e-12)) {
        throw std::runtime_error("Expected an 8 x 8 x 8 scalar field at t=1 in " + path);
    }
    return field;
}

double relative_l1(DBfile *numerical, DBfile *analytic, char const *name) {
    double error = 0.0;
    double norm = 0.0;
    // The uniform level-two fixture has 64 equal-volume leaves with octal Silo IDs.
    for (int parent = 0; parent < 8; ++parent) {
        for (int child = 0; child < 8; ++child) {
            auto const path = "/1" + std::to_string(parent) + std::to_string(child) + "/" + name;
            auto const u = read_field(numerical, path);
            auto const exact = read_field(analytic, path);
            double const *values = static_cast<double const *>(u->vals[0]);
            double const *expected = static_cast<double const *>(exact->vals[0]);
            for (int i = 0; i < u->nels; ++i) {
                error += std::abs(values[i] - expected[i]);
                norm += std::abs(expected[i]);
            }
        }
    }
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        throw std::runtime_error(std::string("Invalid analytic norm for ") + name);
    }
    return error / norm;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: marshak_accuracy numerical.silo analytic.silo\n";
        return EXIT_FAILURE;
    }
    file_ptr numerical(DBOpen(argv[1], DB_UNKNOWN, DB_READ), DBClose);
    file_ptr analytic(DBOpen(argv[2], DB_UNKNOWN, DB_READ), DBClose);
    if (!numerical || !analytic) {
        return EXIT_FAILURE;
    }
    struct tolerance {
        char const *field;
        double limit;
    };
    constexpr tolerance tolerances[] = {{"egas", 0.08}, {"tau", 0.07}, {"er", 0.09}, {"fx", 0.85}};
    bool passed = true;
    try {
        for (auto const &t : tolerances) {
            double const error = relative_l1(numerical.get(), analytic.get(), t.field);
            std::cout << t.field << " relative L1 = " << error << " (limit " << t.limit << ")\n";
            passed = passed && error <= t.limit;
        }
    } catch (std::exception const &e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
