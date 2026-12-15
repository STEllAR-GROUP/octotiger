//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "../unitiger.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace unitiger_io {
struct close_file {
    void operator()(FILE* file) const { std::fclose(file); }
};
using file_ptr = std::unique_ptr<FILE, close_file>;

inline file_ptr open_output(const std::string& name, const char* mode) {
    file_ptr file(std::fopen(name.c_str(), mode));
    if (!file) {
        throw std::runtime_error("Cannot open " + name + " for writing");
    }
    return file;
}

inline void finish_output(file_ptr& file, const std::string& name) {
    const bool failed = std::ferror(file.get());
    if (std::fclose(file.release()) != 0 || failed) {
        throw std::runtime_error("Failed to write " + name);
    }
}

inline void write_totals(const char* name, double t, const std::vector<safe_real>& totals) {
    for (const auto value : totals) {
        if (!std::isfinite(value)) {
            throw std::runtime_error(std::string("Nonfinite field total in ") + name);
        }
    }
    auto file = open_output(name, "a");
    std::fprintf(file.get(), "%e ", t);
    for (const auto value : totals) {
        std::fprintf(file.get(), "%e ", value);
    }
    std::fprintf(file.get(), "\n");
    finish_output(file, name);
}
} // namespace unitiger_io


template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::output(const hydro::state_type &U, const hydro::x_type &X, int num, safe_real t) {

	const auto dx = X[0][geo::H_DNX] - X[0][0];
	unitiger_io::write_totals("sums.dat", t, get_field_sums(U, dx));
	unitiger_io::write_totals("mags.dat", t, get_field_mags(U, dx));

	std::string filename = "Y." + std::to_string(num);
	if constexpr (NDIM == 1) {
		filename += ".txt";
		auto file = unitiger_io::open_output(filename, "w");
		for (int i = 0; i < geo::H_NX; i++) {
			for (int dim = 0; dim < NDIM; dim++) {
				std::fprintf(file.get(), "%17.10e ", double(X[dim][i]));
			}
			for (int f = 0; f < nf_; f++) {
				std::fprintf(file.get(), "%17.10e ", double(U[f][i]));
			}
			std::fprintf(file.get(), "\n");
		}
		unitiger_io::finish_output(file, filename);
	} else {

		filename += ".silo";

		std::unique_ptr<DBfile, decltype(&DBClose)> db(
			DBCreateReal(filename.c_str(), DB_CLOBBER, DB_LOCAL, "Uni-tiger", DB_HDF5), &DBClose);
		std::unique_ptr<DBoptlist, decltype(&DBFreeOptlist)> options(DBMakeOptlist(3), &DBFreeOptlist);
		float ft = t;
		// Unitiger stores the last coordinate contiguously.
		int order = DB_COLMAJOR;
		if (!db || !options || DBAddOption(options.get(), DBOPT_TIME, &ft) < 0 ||
				DBAddOption(options.get(), DBOPT_DTIME, &t) < 0 ||
				DBAddOption(options.get(), DBOPT_MAJORORDER, &order) < 0) {
			throw std::runtime_error("Cannot create Silo output " + filename);
		}

		const char *coord_names[] = { "x", "y", "z" };
		double coords[geo::H_NX + 1];
		for (int i = 0; i <= geo::H_NX; i++) {
			coords[i] = double(i - geo::H_BW) / INX - 0.5;
		}
		void *coords_[] = { coords, coords, coords };
		int dims1[] = { geo::H_NX + 1, geo::H_NX + 1, geo::H_NX + 1 };
		int dims2[] = { geo::H_NX, geo::H_NX, geo::H_NX };
		const auto &field_names = NDIM == 2 ? PHYS::field_names2 : PHYS::field_names3;
		if (DBPutQuadmesh(db.get(), "quadmesh", coord_names, coords_, dims1, NDIM,
				DB_DOUBLE, DB_COLLINEAR, options.get()) < 0) {
			throw std::runtime_error("Failed to write quadmesh to " + filename);
		}
		for (int f = 0; f < nf_; f++) {
			if (!PHYS::is_output_field(f)) {
				continue;
			}
			if (DBPutQuadvar1(db.get(), field_names[f], "quadmesh", U[f].data(), dims2,
					NDIM, nullptr, 0, DB_DOUBLE, DB_ZONECENT, options.get()) < 0) {
				throw std::runtime_error("Failed to write " + std::string(field_names[f]) + " to " + filename);
			}
		}
		if (DBClose(db.release()) < 0) {
			throw std::runtime_error("Failed to close " + filename);
		}
	}
}

namespace unitiger_io {

inline std::string reference_filename(const std::string& problem, char field, int iteration) {
    return problem + "_" + field + "_test_" +
        (iteration > 0 ? std::to_string(iteration) : "final") + ".data";
}

// Reference rows use the solver's field, direction and cell order. Only the
// reconstructed cells and faces actually computed by the kernels are stored.
template<char Quantity, bool PackedFaces = false, int NDIM, int INX, class Fields>
int reference(const cell_geometry<NDIM, INX>& geo, const Fields& data, int nf, int num,
        const std::string& problem, bool write) {
    const auto filename = reference_filename(problem, Quantity, num);
    file_ptr file;
    if (write) {
        file = open_output(filename, "wb");
    } else {
        file.reset(std::fopen(filename.c_str(), "rb"));
        if (!file) {
            if (errno == ENOENT) {
                return -1;
            }
            throw std::runtime_error("Cannot open " + filename + " for reading");
        }
    }

    auto transfer = [&](const auto& field, int field_number, int direction, int first, int count) {
        const double* values = &field[first];
        if (write) {
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(values[i])) {
                    throw std::runtime_error("Nonfinite value while writing " + filename +
                        " at field " + std::to_string(field_number) + ", direction " +
                        std::to_string(direction) + ", cell " + std::to_string(first + i));
                }
            }
            if (std::fwrite(values, sizeof(double), count, file.get()) != static_cast<std::size_t>(count)) {
                throw std::runtime_error("Failed to write " + filename);
            }
            return true;
        }

        double expected[256];
        for (int offset = 0; offset < count;) {
            const int n = (std::min)(256, count - offset);
            if (std::fread(expected, sizeof(double), n, file.get()) != static_cast<std::size_t>(n)) {
                std::fprintf(stderr, "Incomplete or unreadable reference %s\n", filename.c_str());
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const double a = expected[i];
                const double b = values[offset + i];
                const double scale = (std::max)(std::abs(a), std::abs(b));
                if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1e-12 * scale + 1e-24) {
                    std::fprintf(stderr, "%s differs at field %d, direction %d, cell %d: %.17g vs %.17g\n",
                        filename.c_str(), field_number, direction, first + offset + i, a, b);
                    return false;
                }
            }
            offset += n;
        }
        return true;
    };

    if constexpr (Quantity == 'U') {
        for (int f = 0; f < nf; ++f) {
            if (physics<NDIM>::is_output_field(f) && !transfer(data[f], f, -1, 0, geo.H_N3)) {
                return 0;
            }
        }
    } else if constexpr (Quantity == 'Q' && PackedFaces) {
        // Each Gauss trace holds just the active faces, contiguous in mesh order.
        for (int f = 0; f < nf; ++f) {
            if (!physics<NDIM>::is_output_field(f)) continue;
            for (std::size_t d = 0; d < data[f].size(); ++d) {
                const auto& faces = data[f][d];
                if (!transfer(faces, f, d, 0, faces.size())) return 0;
            }
        }
    } else {
        // Each active index list is ordered by flattened cell index. Its
        // innermost coordinate is contiguous and advances by one element.
        auto transfer_rows = [&](const auto& field, int f, int d, int bw, int face) {
            const auto& cells = geo.get_indexes(bw, face);
            const int width = geo.H_NX - 2 * bw + std::abs(geo.xloc()[face][NDIM - 1]);
            for (std::size_t j = 0; j < cells.size(); j += width) {
                if (!transfer(field, f, d, cells[j], width)) {
                    return false;
                }
            }
            return true;
        };
        if constexpr (Quantity == 'Q') {
            for (int f = 0; f < nf; ++f) {
                if (!physics<NDIM>::is_output_field(f)) continue;
                for (int d = 0; d < geo.NDIR; ++d) {
                    if (d != geo.NDIR / 2 &&
                            !transfer_rows(data[f][d], f, d, 2, geo.NDIR / 2)) {
                        return 0;
                    }
                }
            }
        } else {
            for (int dim = 0; dim < NDIM; ++dim) {
                for (int f = 0; f < nf; ++f) {
                    if (physics<NDIM>::is_output_field(f) &&
                            !transfer_rows(data[dim][f], f, dim, geo.H_BW, geo.face_pts()[dim][0])) {
                        return 0;
                    }
                }
            }
        }
    }
    if (write) {
        finish_output(file, filename);
    } else {
        unsigned char extra;
        if (std::fread(&extra, 1, 1, file.get()) != 0 || std::ferror(file.get())) {
            std::fprintf(stderr, "Invalid reference length or read error in %s\n", filename.c_str());
            return 0;
        }
    }
    return 1;
}
} // namespace unitiger_io

template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::outputU(const hydro::state_type& fields, int num, std::string test_type) {
    unitiger_io::reference<'U'>(*this, fields, nf_, num, test_type, true);
}

template<int NDIM, int INX, class PHYS>
int hydro_computer<NDIM, INX, PHYS>::compareU(const hydro::state_type& fields, int num, std::string test_type) {
    return unitiger_io::reference<'U'>(*this, fields, nf_, num, test_type, false);
}

template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::outputQ(const hydro::recon_type<NDIM>& fields, int num, std::string test_type) {
    unitiger_io::reference<'Q'>(*this, fields, nf_, num, test_type, true);
}

template<int NDIM, int INX, class PHYS>
int hydro_computer<NDIM, INX, PHYS>::compareQ(const hydro::recon_type<NDIM>& fields, int num, std::string test_type) {
    return unitiger_io::reference<'Q'>(*this, fields, nf_, num, test_type, false);
}

template<int NDIM, int INX, class PHYS>
template<class Flux>
void hydro_computer<NDIM, INX, PHYS>::outputF(const Flux& fields, int num, std::string test_type) {
    unitiger_io::reference<'F'>(*this, fields, nf_, num, test_type, true);
}

template<int NDIM, int INX, class PHYS>
template<class Flux>
int hydro_computer<NDIM, INX, PHYS>::compareF(const Flux& fields, int num, std::string test_type) {
    return unitiger_io::reference<'F'>(*this, fields, nf_, num, test_type, false);
}

namespace unitiger_io {

// Save or verify the U/Q/F reference for a completed RK step.
template<class Computer, class State, class Traces, class Flux>
void stage_reference(Computer& computer, const State& u, const Traces& q, const Flux& flux, int nf,
        int step, const std::string& name, bool packed_faces, bool write) {
    if (write) {
        computer.outputU(u, step, name);
        if (packed_faces) reference<'Q', true>(computer, q, nf, step, name, true);
        else computer.outputQ(q, step, name);
        computer.outputF(flux, step, name);
    } else {
        const bool matches_q = packed_faces
            ? reference<'Q', true>(computer, q, nf, step, name, false) == 1
            : computer.compareQ(q, step, name) == 1;
        if (!matches_q || computer.compareU(u, step, name) != 1 || computer.compareF(flux, step, name) != 1)
            throw std::runtime_error("Missing or mismatched " + name + " reference at " +
                (step < 0 ? std::string("final state") : "step " + std::to_string(step)));
    }
}

} // namespace unitiger_io
