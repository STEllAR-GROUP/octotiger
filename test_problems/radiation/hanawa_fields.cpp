// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <silo.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using field_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;

double scalar(DBfile* file, char const* name) {
    double value;
    if (DBGetVarType(file, name) != DB_DOUBLE || DBGetVarLength(file, name) != 1 ||
        DBReadVar(file, name, &value) != 0 || !std::isfinite(value))
        throw std::runtime_error(std::string("Invalid checkpoint scalar ") + name);
    return value;
}

field_ptr field(DBfile* file, std::string const& path) {
    field_ptr data(DBGetQuadvar(file, path.c_str()), DBFreeQuadvar);
    if (!data || data->datatype != DB_DOUBLE || data->centering != DB_ZONECENT ||
        data->nvals != 1 || data->nels != 512 || !data->vals || !data->vals[0])
        throw std::runtime_error("Expected 512 cell averages in " + path);
    return data;
}

double value(field_ptr const& field, int i) {
    return static_cast<double const*>(field->vals[0])[i];
}

} // namespace

int main() try {
    file_ptr master(DBOpen("final.silo", DB_UNKNOWN, DB_READ), DBClose);
    file_ptr leaves(DBOpen("final.silo.data/0.silo", DB_UNKNOWN, DB_READ), DBClose);
    if (!master || !leaves) throw std::runtime_error("Missing coupled checkpoint");
    double const seconds = scalar(master.get(), "code_to_s");
    double const velocity_unit = scalar(master.get(), "code_to_cm") / seconds;
    if (!(std::abs(scalar(master.get(), "cgs_time") / seconds - 0.008) < 1e-12))
        throw std::runtime_error("Coupled evolution did not reach the requested time");

    double max_flux_factor = 0.0, max_velocity_change = 0.0;
    for (int octant = 0; octant < 8; ++octant) {
        auto const block = "/1" + std::to_string(octant) + "/";
        auto rho = field(leaves.get(), block + "rho_1");
        auto gas = field(leaves.get(), block + "egas");
        auto sx = field(leaves.get(), block + "sx");
        auto phi = field(leaves.get(), block + "phi");
        auto er = field(leaves.get(), block + "er");
        auto fx = field(leaves.get(), block + "fx");
        auto fy = field(leaves.get(), block + "fy");
        auto fz = field(leaves.get(), block + "fz");
        for (int i = 0; i < rho->nels; ++i) {
            // Silo writes CGS fields. M1 realizability uses physical c even with RSLA.
            double const flux_factor = std::hypot(value(fx, i), value(fy, i), value(fz, i)) /
                (2.99792458e10 * value(er, i));
            double const velocity = value(sx, i) / value(rho, i) / velocity_unit;
            if (!std::isfinite(value(rho, i)) || !(value(rho, i) > 0.0) ||
                !std::isfinite(value(gas, i)) || !(value(gas, i) > 0.0) ||
                !std::isfinite(value(er, i)) || !(value(er, i) > 0.0) ||
                !std::isfinite(value(phi, i)) || !(value(phi, i) < 0.0) ||
                !std::isfinite(velocity) || !(flux_factor <= 1.0 + 1e-12))
                throw std::runtime_error("Invalid coupled state in " + block + " cell " + std::to_string(i));
            max_flux_factor = std::max(max_flux_factor, flux_factor);
            max_velocity_change = std::max(max_velocity_change, std::abs(velocity - 0.35));
        }
    }
    // HYDRO_MMS starts with zero radiation flux and uniform gas velocity (0.35,0.35,0.35).
    if (max_flux_factor <= 1e-8 || max_velocity_change <= 1e-3)
        throw std::runtime_error("Expected radiation transport and gravitational acceleration");
    std::cout << "4096 cells, max |F|/(cE) = " << max_flux_factor
              << ", max gas velocity change in x = " << max_velocity_change << '\n';
} catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
