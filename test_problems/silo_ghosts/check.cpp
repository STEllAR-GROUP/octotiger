// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <silo.h>

namespace {

void require(bool condition, std::string const &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool equal(double a, double b) {
    return a == b || (std::isnan(a) && std::isnan(b)) ||
        (std::isfinite(a) && std::isfinite(b) &&
            std::abs(a - b) <= 1.0e-12 * std::max({1.0, std::abs(a), std::abs(b)}));
}

using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using mesh_ptr = std::unique_ptr<DBquadmesh, decltype(&DBFreeQuadmesh)>;
using var_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
using multimesh_ptr = std::unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)>;
using multivar_ptr = std::unique_ptr<DBmultivar, decltype(&DBFreeMultivar)>;

double number(void const *data, int type, int i) {
    require(data != nullptr, "Missing SILO data array");
    switch (type) {
    case DB_DOUBLE: return static_cast<double const *>(data)[i];
    case DB_FLOAT: return static_cast<float const *>(data)[i];
    case DB_INT: return static_cast<int const *>(data)[i];
    case DB_LONG: return static_cast<long const *>(data)[i];
    case DB_LONG_LONG: return static_cast<long long const *>(data)[i];
    default: throw std::runtime_error("Unexpected SILO numeric type");
    }
}

std::vector<double> numbers(void const *data, int type, int count) {
    std::vector<double> result(count);
    for (int i = 0; i < count; i++) {
        result[i] = number(data, type, i);
    }
    return result;
}

struct block {
    std::array<std::vector<double>, 3> coordinates;
    std::array<int, 3> low;
    std::array<int, 3> high;
    std::map<std::string, std::vector<double>> fields;
    double time;
};

using blocks = std::map<std::string, block>;

struct snapshot {
    blocks normal;
    blocks ghosts;
};

struct reference {
    DBfile *file;
    std::string object;
};

std::string block_id(std::string const &object) {
    require(!object.empty() && object[0] == '/', "Nonabsolute block object: " + object);
    auto const end = object.find('/', 1);
    require(end != std::string::npos, "Missing block directory: " + object);
    return object.substr(1, end - 1);
}

std::set<std::string> hydro_fields() {
    return {"egas", "tau", "sx", "sy", "sz", "pot", "lx", "ly", "lz",
        "rho_1", "rho_2", "rho_3", "rho_4", "rho_5"};
}

// Derive real face contacts from the leaf octree, including their orientation.
// Boundary-condition faces have no corresponding coarse leaf in this mesh.
void check_amr_mesh(std::filesystem::path const& path, bool require_sparse_route) {
    file_ptr root(DBOpen(path.c_str(), DB_UNKNOWN, DB_READ), DBClose);
    require(root != nullptr, "Cannot open " + path.string());
    multimesh_ptr mesh(DBGetMultimesh(root.get(), "quadmesh"), DBFreeMultimesh);
    require(mesh != nullptr, "Missing leaf multimesh");
    using location = std::array<int, 4>; // x, y, z, level
    std::set<location> leaves;
    std::set<location> nodes;
    std::map<int, int> level_counts;
    for (int i = 0; i < mesh->nblocks; ++i) {
        std::string const ref = mesh->meshnames[i];
        auto const colon = ref.find(':');
        require(colon != std::string::npos, "Missing external mesh reference");
        auto const id = block_id(ref.substr(colon + 1));
        require(id.front() == '1' && id.size() < 32, "Invalid block ID " + id);
        location leaf{};
        // Octo-Tiger writes octal octants from the finest coordinate bit first.
        for (size_t bit = 0; bit + 1 < id.size(); ++bit) {
            int const octant = id[bit + 1] - '0';
            require(octant >= 0 && octant < 8, "Invalid octant in " + id);
            for (int d = 0; d < 3; ++d) {
                leaf[d] |= ((octant >> (2 - d)) & 1) << bit;
            }
        }
        leaf[3] = static_cast<int>(id.size() - 1);
        require(leaves.insert(leaf).second, "Duplicate leaf " + id);
        ++level_counts[leaf[3]];
        auto node = leaf;
        while (nodes.insert(node).second && node[3] > 0) {
            node = {node[0] / 2, node[1] / 2, node[2] / 2, node[3] - 1};
        }
    }
    std::array<int, 3> faces{};
    for (auto const& fine : leaves) {
        if (fine[3] == 0) continue;
        for (int d = 0; d < 3; ++d) {
            for (int side : {-1, 1}) {
                auto peer = fine;
                peer[d] += side;
                if (peer[d] < 0 || peer[d] >= (1 << fine[3])) continue;
                location const parent{peer[0] / 2, peer[1] / 2, peer[2] / 2, peer[3] - 1};
                faces[d] += leaves.count(parent);
            }
        }
    }
    require(faces[0] + faces[1] + faces[2] > 0, "No interior coarse/fine face contacts");
    int sparse_routes = 0;
    for (auto const& source : nodes) {
        for (int dx = -1; dx <= 1; ++dx) {
            int const x = source[0] + dx;
            for (int dy = -1; dy <= 1; ++dy) {
                int const y = source[1] + dy;
                // Endpoints with both x and xy relay nodes can always exchange via faces.
                if (nodes.count({x, source[1], source[2], source[3]}) &&
                    nodes.count({x, y, source[2], source[3]})) continue;
                for (int dz = -1; dz <= 1; ++dz) {
                    sparse_routes += nodes.count({x, y, source[2] + dz, source[3]});
                }
            }
        }
    }
    require(!require_sparse_route || sparse_routes > 0, "No same-level pair requires a direct fallback");
    for (auto const& entry : level_counts) {
        std::cout << "Level " << entry.first << " leaves " << entry.second << '\n';
    }
    std::cout << "Fine faces touching a coarse leaf (x y z) "
              << faces[0] << ' ' << faces[1] << ' ' << faces[2] << '\n';
    std::cout << "Directed same-level neighbors with a missing relay " << sparse_routes << '\n';
}

snapshot read_snapshot(std::filesystem::path const &filename, int n, bool ghost_output,
    int expected_blocks = 8) {
    file_ptr root(DBOpen(filename.c_str(), DB_UNKNOWN, DB_READ), DBClose);
    require(root != nullptr, "Cannot open " + filename.string());
    double scale = 0;
    double length_unit = 0;
    require(DBReadVar(root.get(), "xscale", &scale) == 0 && equal(scale, 1.25),
        "Nondefault mesh scale was not retained");
    require(DBReadVar(root.get(), "code_to_cm", &length_unit) == 0 && equal(length_unit, 2.5),
        "Nondefault length unit was not retained");
    std::map<std::string, file_ptr> files;
    auto resolve = [&](char const *name) {
        require(name != nullptr, "Missing multiblock reference");
        std::string const ref(name);
        auto const colon = ref.find(':');
        require(colon != std::string::npos, "Expected external reference: " + ref);
        auto const path = (filename.parent_path() / ref.substr(0, colon)).lexically_normal().string();
        if (files.find(path) == files.end()) {
            file_ptr file(DBOpen(path.c_str(), DB_UNKNOWN, DB_READ), DBClose);
            require(file != nullptr, "Cannot resolve " + ref);
            files.emplace(path, std::move(file));
        }
        return reference{files.at(path).get(), ref.substr(colon + 1)};
    };

    snapshot result;
    auto read_group = [&](std::string const &directory, blocks &output, bool ghosts) {
        require(DBSetDir(root.get(), directory.c_str()) == 0, "Missing directory " + directory);
        auto const *toc = DBGetToc(root.get());
        require(toc != nullptr, "Missing SILO table of contents");
        std::vector<std::string> names;
        for (int i = 0; i < toc->nmultivar; i++) {
            names.emplace_back(toc->multivar_names[i]);
        }
        require(toc->nmultimesh == 1, "Expected exactly one mesh in " + directory);
        std::string const mesh_name = ghosts ? "mesh" : "quadmesh";
        multimesh_ptr mesh(DBGetMultimesh(root.get(), mesh_name.c_str()), DBFreeMultimesh);
        require(mesh != nullptr && mesh->nblocks > 0 && (!expected_blocks || mesh->nblocks == expected_blocks),
            "Unexpected leaf mesh count");
        std::vector<std::string> ids;
        int const cells = n + (ghosts ? 6 : 0);
        for (int i = 0; i < mesh->nblocks; i++) {
            auto const ref = resolve(mesh->meshnames[i]);
            auto const id = block_id(ref.object);
            require(ref.object == "/" + id + (ghosts ? "/hydro_ghosts/mesh" : "/quadmesh"),
                "Unexpected mesh reference " + ref.object);
            ids.push_back(id);
            mesh_ptr leaf(DBGetQuadmesh(ref.file, ref.object.c_str()), DBFreeQuadmesh);
            require(leaf != nullptr && leaf->ndims == 3 && leaf->coordtype == DB_COLLINEAR,
                "Expected a 3D rectilinear mesh: " + ref.object);
            require(leaf->nnodes == (cells + 1) * (cells + 1) * (cells + 1), "Wrong node count");
            block data;
            data.time = leaf->dtime;
            for (int d = 0; d < 3; d++) {
                require(leaf->dims[d] == cells + 1, "Wrong mesh dimensions");
                data.low[d] = leaf->min_index[d];
                data.high[d] = leaf->max_index[d];
                require(data.low[d] == (ghosts ? 3 : 0), "Wrong native lower ghost offset");
                require(data.high[d] == n + (ghosts ? 3 : 0), "Wrong native upper ghost offset");
                data.coordinates[d] = numbers(leaf->coords[d], leaf->datatype, cells + 1);
            }
            require(output.emplace(id, std::move(data)).second, "Duplicate block " + id);
            if (!ghosts && !ghost_output) {
                require(DBInqVarExists(ref.file, ("/" + id + "/hydro_ghosts/mesh").c_str()) == 0,
                    "Disabled output has a diagnostic leaf mesh");
            }
        }
        std::set<std::string> actual_fields;
        for (auto const &name : names) {
            actual_fields.insert(name);
            multivar_ptr field(DBGetMultivar(root.get(), name.c_str()), DBFreeMultivar);
            require(field != nullptr && field->nvars == mesh->nblocks, "Wrong block count for " + name);
            for (int i = 0; i < field->nvars; i++) {
                auto const ref = resolve(field->varnames[i]);
                require(block_id(ref.object) == ids[i], "Variable and mesh block order differs");
                require(ref.object == "/" + ids[i] + (ghosts ? "/hydro_ghosts/" : "/") + name,
                    "Unexpected variable reference: " + ref.object);
                var_ptr values(DBGetQuadvar(ref.file, ref.object.c_str()), DBFreeQuadvar);
                require(values != nullptr && values->ndims == 3 && values->nvals == 1 &&
                    values->centering == DB_ZONECENT, "Wrong variable shape: " + ref.object);
                require(values->nels == cells * cells * cells, "Wrong variable element count");
                for (int d = 0; d < 3; d++) {
                    require(values->dims[d] == cells, "Wrong variable dimensions");
                }
                // Match the storage convention used by ordinary Octo-Tiger output.
                require(values->major_order == DB_ROWMAJOR, "Unexpected variable storage order");
                require(equal(values->dtime, output.at(ids[i]).time), "Variable time differs from mesh time");
                std::filesystem::path const associated = values->meshname ? values->meshname : "";
                require(!associated.empty(), "Variable has no mesh association");
                auto const resolved_mesh = associated.is_absolute() ? associated :
                    (std::filesystem::path(ref.object).parent_path() / associated).lexically_normal();
                require(resolved_mesh == std::filesystem::path("/" + ids[i]) /
                    (ghosts ? "hydro_ghosts/mesh" : "quadmesh"), "Wrong variable mesh association");
                output.at(ids[i]).fields.emplace(name, numbers(values->vals[0], values->datatype, values->nels));
            }
        }
        auto expected_fields = hydro_fields();
        if (ghosts) {
            expected_fields.insert({"is_ghost", "ghost_region", "level"});
        }
        require(actual_fields == expected_fields, "Unexpected variable inventory in " + directory);
    };

    read_group("/", result.normal, false);
    if (ghost_output) {
        read_group("/hydro_ghosts", result.ghosts, true);
        require(DBGetVarType(root.get(), "snapshot_policy") == DB_CHAR, "Missing snapshot policy string");
        int const length = DBGetVarLength(root.get(), "snapshot_policy");
        require(length > 0, "Empty snapshot policy");
        std::unique_ptr<void, decltype(&std::free)> text(DBGetVar(root.get(), "snapshot_policy"), std::free);
        require(text != nullptr, "Unreadable snapshot policy");
        std::string policy(static_cast<char const *>(text.get()), length);
        if (!policy.empty() && policy.back() == '\0') {
            policy.pop_back();
        }
        require(policy == "stored_at_output_request_no_halo_refresh", "Wrong snapshot policy");
    } else {
        require(DBInqVarExists(root.get(), "/hydro_ghosts/mesh") == 0,
            "Disabled output has a diagnostic multimesh");
    }
    return result;
}

void compare(blocks const &left, blocks const &right, std::string const &context,
    bool exact = false) {
    require(left.size() == right.size(), context + ": block count changed");
    for (auto const &entry : left) {
        require(right.count(entry.first) == 1, context + ": block missing");
        auto const &a = entry.second;
        auto const &b = right.at(entry.first);
        require(equal(a.time, b.time), context + ": time changed");
        require(a.coordinates == b.coordinates && a.low == b.low && a.high == b.high,
            context + ": mesh changed");
        require(a.fields.size() == b.fields.size(), context + ": field count changed");
        for (auto const &field : a.fields) {
            require(b.fields.count(field.first) == 1, context + ": missing field " + field.first);
            auto const &other = b.fields.at(field.first);
            require(field.second.size() == other.size(), context + ": field size changed");
            for (size_t i = 0; i < other.size(); i++) {
                double const& value = field.second[i];
                if (exact ? !std::isfinite(value) || std::memcmp(&value, &other[i], sizeof(value)) != 0 :
                            !equal(value, other[i])) {
                    throw std::runtime_error(context + ": " + field.first +
                        " differs or is nonfinite in block " + entry.first + " at cell " + std::to_string(i));
                }
            }
        }
    }
}

size_t index(int x, int y, int z, int n) {
    return size_t(x) + size_t(n) * (size_t(y) + size_t(n) * size_t(z));
}

void check_ghosts(snapshot const &data, int n, std::array<int, 3> const &offset) {
    int const h = n + 6;
    // Region numbering, with rows in y and planes in z; zero is the owned region.
    int const regions[3][3][3] = {
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
        {{10, 11, 12}, {13, 0, 14}, {15, 16, 17}},
        {{18, 19, 20}, {21, 22, 23}, {24, 25, 26}}};
    for (auto const &entry : data.normal) {
        auto const &normal = entry.second;
        auto const &ghost = data.ghosts.at(entry.first);
        require(equal(normal.time, ghost.time), "Diagnostic time differs");
        for (int d = 0; d < 3; d++) {
            double const dx = normal.coordinates[d][1] - normal.coordinates[d][0];
            require(dx > 0, "Nonincreasing mesh coordinate");
            require(equal(normal.coordinates[d].back() - normal.coordinates[d].front(), 3.125),
                "Level-one mesh width does not include the configured length conversion");
            for (int i = 0; i <= h; i++) {
                require(equal(ghost.coordinates[d][i], normal.coordinates[d][0] + (i - 3) * dx),
                    "Wrong halo coordinates");
            }
        }
        std::array<size_t, 27> counts{};
        auto const &mask = ghost.fields.at("is_ghost");
        auto const &region = ghost.fields.at("ghost_region");
        auto const &level = ghost.fields.at("level");
        for (int z = 0; z < h; z++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < h; x++) {
                    int const rx = x < 3 ? 0 : (x < n + 3 ? 1 : 2);
                    int const ry = y < 3 ? 0 : (y < n + 3 ? 1 : 2);
                    int const rz = z < 3 ? 0 : (z < n + 3 ? 1 : 2);
                    int const expected = regions[rz][ry][rx];
                    size_t const i = index(x, y, z, h);
                    require(region[i] == expected, "Incorrect face/edge/corner region");
                    require(mask[i] == (expected != 0), "Incorrect ghost mask");
                    require(level[i] == 1, "Incorrect level label");
                    counts[expected]++;
                }
            }
        }
        for (int z = 0; z < 3; z++) {
            for (int y = 0; y < 3; y++) {
                for (int x = 0; x < 3; x++) {
                    size_t const expected = size_t(x == 1 ? n : 3) * (y == 1 ? n : 3) * (z == 1 ? n : 3);
                    require(counts[regions[z][y][x]] == expected, "Wrong region population");
                }
            }
        }
        for (auto const &name : hydro_fields()) {
            auto const &owned = normal.fields.at(name);
            auto const &halo = ghost.fields.at(name);
            for (int z = 0; z < n; z++) {
                for (int y = 0; y < n; y++) {
                    for (int x = 0; x < n; x++) {
                        double const expected = halo[index(x + 3 - offset[0], y + 3 - offset[1],
                            z + 3 - offset[2], h)];
                        double const actual = owned[index(x, y, z, n)];
                        require(equal(actual, expected), "Normal/diagnostic field mismatch: " + name);
                        if (offset == std::array<int, 3>{0, 0, 0}) {
                            require(std::isfinite(actual), "Nonfinite owned hydro field");
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--amr-mesh") {
            check_amr_mesh(argv[2], false);
            return EXIT_SUCCESS;
        }
        if (argc == 6 && std::string(argv[1]) == "--compare-halos") {
            int const n = std::stoi(argv[2]);
            bool const adaptive = std::string(argv[3]) == "adaptive";
            int const leaves = adaptive ? 0 : std::stoi(argv[3]);
            if (adaptive) check_amr_mesh(argv[4], true);
            auto const direct = read_snapshot(argv[4], n, true, leaves);
            auto const staged = read_snapshot(argv[5], n, true, leaves);
            require(direct.normal.begin()->second.time > 0, "The hydro step did not advance");
            compare(direct.normal, staged.normal, "Owned hydro cells", true);
            compare(direct.ghosts, staged.ghosts, "Hydro ghost snapshot", true);
            return EXIT_SUCCESS;
        }
        require(argc == 8, "Usage: silo_ghosts_check grid_size off on shift_off shift_on restart_off restart_on");
        int const n = std::stoi(argv[1]);
        require(n > 0, "Invalid grid size");
        auto const off = read_snapshot(argv[2], n, false);
        auto const on = read_snapshot(argv[3], n, true);
        auto const shift_off = read_snapshot(argv[4], n, false);
        auto const shift_on = read_snapshot(argv[5], n, true);
        auto const restart_off = read_snapshot(argv[6], n, false);
        auto const restart_on = read_snapshot(argv[7], n, true);
        compare(off.normal, on.normal, "Enabling ghost output");
        compare(shift_off.normal, shift_on.normal, "Enabling shifted ghost output");
        compare(on.ghosts, shift_on.ghosts, "Legacy offsets must not shift diagnostic data");
        compare(restart_off.normal, restart_on.normal, "Restart with diagnostic output");
        check_ghosts(on, n, {0, 0, 0});
        check_ghosts(shift_on, n, {1, -2, 3});
        check_ghosts(restart_on, n, {0, 0, 0});
        require(restart_on.normal.begin()->second.time > on.normal.begin()->second.time,
            "Restart did not advance the simulation");
        bool shifted = false;
        for (auto const &entry : on.normal) {
            for (auto const &name : hydro_fields()) {
                shifted = shifted || entry.second.fields.at(name) != shift_on.normal.at(entry.first).fields.at(name);
            }
        }
        require(shifted, "Asymmetric fixture did not exercise legacy offset behavior");
        std::cout << "Validated SILO ghost meshes, native ghost bounds, all 26 regions, external references, "
                     "unchanged normal output, legacy offsets, and restart equivalence.\n";
        return EXIT_SUCCESS;
    } catch (std::exception const &error) {
        std::cerr << "SILO ghost regression: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
