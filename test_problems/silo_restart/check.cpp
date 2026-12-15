// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <silo.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using file = std::unique_ptr<DBfile, decltype(&DBClose)>;
using variable = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;

constexpr int grid_width = OCTOTIGER_GRIDDIM;
constexpr int largest_width = grid_width + 1;
static_assert(grid_width > 1 &&
        largest_width <= std::numeric_limits<int>::max() / largest_width / largest_width,
    "SILO test zone counts must fit in an int");
constexpr int zone_count = grid_width * grid_width * grid_width;

void require(bool ok, std::string const& error) {
    if (!ok) throw std::runtime_error(error);
}

// An absolute tolerance would allow loss of the entire radiation energy field.
bool close_enough(double a, double b) {
    return std::isfinite(a) && std::isfinite(b) &&
        std::abs(a - b) <= 1.e-12 * std::max(std::abs(a), std::abs(b));
}

struct snapshot {
    file master;
    std::map<fs::path, file> files;
    std::map<std::string, DBfile*> blocks;

    explicit snapshot(fs::path const& name)
      : master(DBOpen(name.string().c_str(), DB_UNKNOWN, DB_READ), DBClose) {
        require(bool(master), "Cannot open " + name.string());
        std::unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)> mesh(
            DBGetMultimesh(master.get(), "quadmesh"), DBFreeMultimesh);
        require(mesh && mesh->nblocks > 0 && mesh->zonecounts && mesh->meshnames,
            "Missing block names or zone counts");
        for (int i = 0; i < mesh->nblocks; ++i) {
            require(mesh->zonecounts[i] == zone_count, "Incorrect zone count");
            require(mesh->meshnames[i], "Missing mesh reference");
            std::string ref = mesh->meshnames[i];
            auto colon = ref.find(':');
            require(colon != std::string::npos, "Missing group filename");
            auto path = name.parent_path() / ref.substr(0, colon);
            if (!files.count(path)) {
                file group(DBOpen(path.string().c_str(), DB_UNKNOWN, DB_READ), DBClose);
                require(bool(group), "Cannot open " + path.string());
                files.emplace(path, std::move(group));
            }
            auto block = ref.substr(colon + 1, ref.rfind('/') - colon);
            auto group = files.at(path).get();
            require(blocks.emplace(block, group).second, "Duplicate block " + block);
            require(DBInqVarExists(group, (block + "quadmesh").c_str()), "Missing " + ref);
        }
    }

    double scalar(char const* name) const {
        double x;
        require(DBGetVarType(master.get(), name) == DB_DOUBLE &&
                DBGetVarLength(master.get(), name) == 1 && DBReadVar(master.get(), name, &x) == 0,
            std::string("Cannot read ") + name);
        return x;
    }

    void check_two_localities() const {
        long long count;
        const int type = DBGetVarType(master.get(), "locality_count");
        require((type == DB_LONG_LONG || (type == DB_LONG && sizeof(long) == sizeof(count))) &&
                DBGetVarLength(master.get(), "locality_count") == 1 &&
                DBReadVar(master.get(), "locality_count", &count) == 0 && count == 2,
            "Expected a checkpoint written by two HPX localities");
    }

    variable silo_zone_field(std::string const& block, char const* field) const {
        variable v(DBGetQuadvar(blocks.at(block), (block + field).c_str()), DBFreeQuadvar);
        require(v && v->datatype == DB_DOUBLE && v->nvals == 1 && v->vals && v->vals[0] &&
                v->centering == DB_ZONECENT && v->ndims == 3 &&
                v->nels == zone_count && v->dims[0] == grid_width &&
                v->dims[1] == grid_width && v->dims[2] == grid_width,
            "Missing or invalid " + block + field);
        return v;
    }
};

void compare(snapshot const& a, snapshot const& b, std::string const& mode) {
    require(a.blocks.size() == b.blocks.size(), "Leaf count changed");
    for (auto key : {"cgs_time", "omega"}) {
        require(close_enough(a.scalar(key), b.scalar(key)), std::string("Changed ") + key);
    }
    require(close_enough(a.scalar("xscale") * a.scalar("code_to_cm"),
                         b.scalar("xscale") * b.scalar("code_to_cm")), "Physical extent changed");
    if (mode != "physical") {
        for (auto key : {"code_to_g", "code_to_s", "code_to_cm", "xscale"}) {
            require(close_enough(a.scalar(key), b.scalar(key)), std::string("Changed ") + key);
        }
    }
    if (mode == "cold" || mode == "wd_radiation") {
        for (auto key : {"wd_eos_a", "wd_eos_b", "gravity_constant"}) {
            require(a.scalar(key) == b.scalar(key), std::string("Changed ") + key);
        }
        if (mode == "wd_radiation") {
            require(a.scalar("code_to_g") == 1 && a.scalar("code_to_s") == 1 &&
                    a.scalar("code_to_cm") == 1, "Expected CGS conversion exactly once");
        }
    }
    if (mode == "phase") {
        for (auto s : {&a, &b}) {
            require(close_enough(s->scalar("rotation_phase"), 4.e-4), "Wrong rotation phase");
        }
    }
    auto check_field = [&](char const* field, bool need_signal = false) {
        bool signal = false;
        double peak_flux = 0., flux_error = 0.;
        const bool evolved_flux = mode == "evolved" && field[0] == 'f';
        for (auto const& entry : a.blocks) {
            auto x = a.silo_zone_field(entry.first, field);
            auto y = b.silo_zone_field(entry.first, field);
            // The gravity solve adds and subtracts half the potential energy.
            // Comparing different unit systems incurs roundoff on that scale
            // even where the atmosphere's gas energy is a million times smaller.
            variable potential(nullptr, DBFreeQuadvar);
            if (mode == "physical" && std::string_view(field) == "egas") {
                potential = a.silo_zone_field(entry.first, "pot");
            }
            for (int i = 0; i < x->nels; ++i) {
                double first = static_cast<double*>(x->vals[0])[i];
                double second = static_cast<double*>(y->vals[0])[i];
                signal |= first != 0;
                // Fluxes close to zero come from cancellation after the CGS
                // round trip and two more steps. Scale only this check by
                // the component's infinity norm. Rewrites stay zone-relative.
                if (evolved_flux && std::isfinite(first) && std::isfinite(second)) {
                    peak_flux = std::max(peak_flux, std::abs(first));
                    flux_error = std::max(flux_error, std::abs(first - second));
                    continue;
                }
                if (potential) {
                    auto pot = static_cast<double*>(potential->vals[0])[i];
                    if (std::abs(first - second) <= 8 * std::numeric_limits<double>::epsilon() *
                            std::abs(pot)) continue;
                }
                if (!close_enough(first, second)) {
                    throw std::runtime_error("Changed " + entry.first + field +
                        " at zone " + std::to_string(i));
                }
            }
        }
        if (evolved_flux) {
            require(flux_error <= 64 * std::numeric_limits<double>::epsilon() * peak_flux,
                std::string("Flux drift after restart in ") + field);
        }
        require(!need_signal || signal, std::string("Empty test field ") + field);
    };
    check_field("rho_1", true);
    check_field("egas", true);
    if (mode == "physical") check_field("pot", true);
    for (auto name : {"sx", "sy", "sz", "tau"}) check_field(name);
    if (mode == "radiation" || mode == "wd_radiation" || mode == "evolved" ||
            mode == "distributed") {
        for (auto name : {"er", "fx", "fy", "fz"}) check_field(name, true);
    }
}

std::unique_ptr<double[]> test_field(int count) {
    std::unique_ptr<double[]> data(new double[count]);
#ifndef NDEBUG
    std::fill_n(data.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
    return data;
}

// The cold equilibrium has zero radiation. Give one block a finite,
// non-equilibrium state so rerunning the initializer cannot pass this test.
void seed_radiation(char const* path) {
    file group(DBOpen(path, DB_UNKNOWN, DB_APPEND), DBClose);
    require(group && DBSetDir(group.get(), "/10") == 0, "Cannot open WD block");
    DBSetAllowOverwrites(1);
    int dims[] = {grid_width, grid_width, grid_width};
    auto data = test_field(zone_count);
    double value = 1.;
    for (auto field : {"er", "fx", "fy", "fz"}) {
        std::fill_n(data.get(), zone_count, value);
        require(DBPutQuadvar1(group.get(), field, "quadmesh", data.get(), dims, 3, nullptr,
                    0, DB_DOUBLE, DB_ZONECENT, nullptr) == 0, "Cannot seed radiation");
        value *= 0.25;
    }
}

// Supply a genuine SILO quadvar of the wrong width regardless of which
// supported hydro variable the reader requests first. No second build needed.
void wrong_width(char const* path, int width) {
    require(!fs::exists(path), "Test group already exists");
    file group(DBCreate(path, DB_CLOBBER, DB_LOCAL, "Incompatible block", DB_HDF5), DBClose);
    require(group && DBMkDir(group.get(), "1") == 0 && DBSetDir(group.get(), "1") == 0,
        "Cannot create test block");
    int dims[] = {width, width, width};
    auto data = test_field(width * width * width);
    std::fill_n(data.get(), width * width * width, 1.);
    for (auto field : {"rho_1", "rho_2", "rho_3", "rho_4", "rho_5", "egas", "tau", "sx", "sy", "sz", "pot"}) {
        require(DBPutQuadvar1(group.get(), field, "quadmesh", data.get(), dims, 3, nullptr,
                    0, DB_DOUBLE, DB_ZONECENT, nullptr) == 0, "Cannot write test variable");
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 3 || argc == 4, "Expected mode and one or two paths");
    const std::string mode = argv[1];
    if (mode == "seed") {
        seed_radiation(argv[2]);
    } else if (mode == "smaller" || mode == "larger") {
        wrong_width(argv[2], mode == "smaller" ? grid_width - 1 : grid_width + 1);
    } else {
        snapshot a(argv[2]);
        if (argc == 4) {
            snapshot b(argv[3]);
            if (mode == "distributed") b.check_two_localities();
            compare(a, b, mode);
        } else {
            if (mode == "idle") a.check_two_localities();
            const bool single = mode == "root" || mode == "idle";
            require(a.blocks.size() == (single ? 1u : 8u), "Unexpected block count");
            for (auto const& block : a.blocks) {
                if (mode == "refined") {
                    auto energy = a.silo_zone_field(block.first, "er");
                    auto data = static_cast<double*>(energy->vals[0]);
                    for (int i = 0; i < energy->nels; ++i)
                        require(data[i] > 0 && std::isfinite(data[i]), "Lost radiation on refinement");
                } else {
                    a.silo_zone_field(block.first, "egas");
                }
            }
        }
    }
    return 0;
} catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
