// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <silo.h>

namespace {

using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using mesh_ptr = std::unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)>;
using var_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
std::array<char const *, 3> const retired = {"lx", "ly", "lz"};

void require(bool condition, std::string const &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

file_ptr open(std::filesystem::path const &path, int mode) {
    file_ptr file(DBOpen(path.string().c_str(), DB_UNKNOWN, mode), DBClose);
    require(bool(file), "Cannot open " + path.string());
    return file;
}

template<class T>
T read(DBfile *file, std::string const &name) {
    T value{};
    require(DBReadVar(file, name.c_str(), &value) == 0, "Cannot read " + name);
    return value;
}

std::vector<std::string> fields(DBfile *file) {
    std::vector<std::string> names = {"egas", "tau", "sx", "sy", "sz", "pot"};
    auto const species = read<long long>(file, "n_species");
    for (long long index = 1; index <= species; ++index) {
        names.push_back("rho_" + std::to_string(index));
    }
    return names;
}

struct block {
    std::filesystem::path file;
    std::string directory;
};

std::vector<block> blocks(DBfile *file, std::filesystem::path const &path) {
    mesh_ptr mesh(DBGetMultimesh(file, "quadmesh"), DBFreeMultimesh);
    require(bool(mesh), "Missing multimesh in " + path.string());
    std::vector<block> result;
    for (int index = 0; index != mesh->nblocks; ++index) {
        std::string const name = mesh->meshnames[index];
        auto const separator = name.find(':');
        require(separator != std::string::npos, "Missing block filename in " + name);
        auto const slash = name.rfind('/');
        result.push_back({path.parent_path() / name.substr(0, separator),
            name.substr(separator + 1, slash - separator - 1)});
    }
    return result;
}

void enter(DBfile *file, std::string const &directory) {
    require(DBSetDir(file, directory.c_str()) == 0, "Cannot enter " + directory);
}

var_ptr variable(DBfile *file, std::string const &name) {
    var_ptr result(DBGetQuadvar(file, name.c_str()), DBFreeQuadvar);
    require(bool(result), "Missing field " + name);
    require(result->datatype == DB_DOUBLE && result->nvals == 1,
        "Unexpected representation of " + name);
    return result;
}

void absent(DBfile *file, bool outflows) {
    for (auto const name : retired) {
        require(DBInqVarExists(file, name) == 0, "Retired field remains: " + std::string(name));
        if (outflows) {
            require(DBInqVarExists(file, (std::string(name) + "_outflow").c_str()) == 0,
                "Retired outflow remains: " + std::string(name));
        }
    }
}

void check(std::filesystem::path const &path) {
    auto master = open(path, DB_READ);
    absent(master.get(), false);
    for (auto const &block : blocks(master.get(), path)) {
        auto file = open(block.file, DB_READ);
        enter(file.get(), block.directory);
        absent(file.get(), true);
        for (auto const &name : fields(master.get())) {
            variable(file.get(), name);
            read<double>(file.get(), name + "_outflow");
        }
    }
}

void inject(std::filesystem::path const &path) {
    DBSetAllowOverwrites(1);
    auto master = open(path, DB_APPEND);
    auto const names = fields(master.get());
    auto const entries = blocks(master.get(), path);
    for (size_t index = 0; index != entries.size(); ++index) {
        auto const &block = entries[index];
        auto file = open(block.file, DB_APPEND);
        enter(file.get(), block.directory);
        auto shape = variable(file.get(), "sx");
        auto write_field = [&](std::string const &name, std::vector<double> const &values) {
            require(DBPutQuadvar1(file.get(), name.c_str(), "quadmesh", values.data(),
                shape->dims, shape->ndims, nullptr, 0, DB_DOUBLE, DB_ZONECENT, nullptr) == 0,
                "Cannot write " + name);
        };
        for (size_t field = 0; field != names.size(); ++field) {
            if (names[field].find("rho_") == 0) {
                std::vector<double> values(shape->nels);
                for (size_t cell = 0; cell != values.size(); ++cell) {
                    values[cell] = (field + 1) / 32.0 + (index + 1) / 1024.0 + cell / 65536.0;
                }
                write_field(names[field], values);
            }
            double const outflow = (field + 1) / 16.0 + (index + 1) / 256.0;
            int const one = 1;
            require(DBWrite(file.get(), (names[field] + "_outflow").c_str(),
                &outflow, &one, 1, DB_DOUBLE) == 0, "Cannot write retained outflow");
        }
        for (auto const name : retired) {
            write_field(name, std::vector<double>(shape->nels, 1.0e100));
            double const outflow = -1.0e100;
            int const one = 1;
            require(DBWrite(file.get(), (std::string(name) + "_outflow").c_str(),
                &outflow, &one, 1, DB_DOUBLE) == 0, "Cannot write retired outflow");
        }
    }
    for (auto const name : retired) {
        std::vector<std::string> references;
        std::vector<char const *> pointers;
        for (auto const &block : entries) {
            references.push_back(block.file.string() + ":" + block.directory + "/" + name);
        }
        for (auto const &reference : references) {
            pointers.push_back(reference.c_str());
        }
        std::vector<int> types(entries.size(), DB_QUADVAR);
        require(DBPutMultivar(master.get(), name, pointers.size(), pointers.data(),
            types.data(), nullptr) == 0, "Cannot write retired multivar");
    }
}

void compare(std::filesystem::path const &old_path, std::filesystem::path const &new_path) {
    check(new_path);
    auto old_master = open(old_path, DB_READ);
    auto new_master = open(new_path, DB_READ);
    require(read<long long>(old_master.get(), "n_species") ==
        read<long long>(new_master.get(), "n_species"), "Species count changed on restart");
    auto const old_blocks = blocks(old_master.get(), old_path);
    auto const new_blocks = blocks(new_master.get(), new_path);
    require(old_blocks.size() == new_blocks.size(), "Block count changed on restart");
    for (size_t index = 0; index != old_blocks.size(); ++index) {
        auto const &old_block = old_blocks[index];
        auto const &new_block = new_blocks[index];
        require(old_block.directory == new_block.directory, "Block identity changed on restart");
        auto old_file = open(old_block.file, DB_READ);
        auto new_file = open(new_block.file, DB_READ);
        enter(old_file.get(), old_block.directory);
        enter(new_file.get(), new_block.directory);
        for (auto const &name : fields(old_master.get())) {
            auto old_var = variable(old_file.get(), name);
            auto new_var = variable(new_file.get(), name);
            require(old_var->nels == new_var->nels, "Field size changed: " + name);
            auto const old_values = static_cast<double const *>(old_var->vals[0]);
            auto const new_values = static_cast<double const *>(new_var->vals[0]);
            require(std::equal(old_values, old_values + old_var->nels, new_values),
                "Field values changed: " + name);
            require(read<double>(old_file.get(), name + "_outflow") ==
                read<double>(new_file.get(), name + "_outflow"), "Outflow changed: " + name);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        require(argc >= 3, "Usage: checkpoint_fixture check|inject FILE or compare OLD NEW");
        std::string const mode = argv[1];
        if (mode == "check") {
            check(argv[2]);
        } else if (mode == "inject") {
            inject(argv[2]);
        } else if (mode == "compare" && argc == 4) {
            compare(argv[2], argv[3]);
        } else {
            throw std::runtime_error("Invalid command");
        }
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
