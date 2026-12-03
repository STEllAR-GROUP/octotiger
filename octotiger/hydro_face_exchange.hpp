// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/geometry.hpp"
#include <array>
#include <cstdint>

// Rectangular packets store their extended-face mask. An irregular z face
// stores one three-bit x-sector mask per y band (minus, interior, plus).
struct hydro_packet_shape {
	static constexpr unsigned irregular = 1u << 9;
	std::uint16_t code = 0;

	static hydro_packet_shape from_sectors(unsigned sectors) {
		const unsigned lower = sectors & 7u;
		const unsigned middle = (sectors >> 3) & 7u;
		const unsigned upper = (sectors >> 6) & 7u;
		const bool rectangle = (!lower || lower == middle) && (!upper || upper == middle);
		const unsigned extensions = (middle & 1u) | ((middle & 4u) >> 1) |
			(lower ? 4u : 0u) | (upper ? 8u : 0u);
		return {static_cast<std::uint16_t>(rectangle ? extensions : irregular | sectors)};
	}
};

struct hydro_face_exchange_plan {
	std::array<hydro_packet_shape, NDIM> send;
	std::array<hydro_packet_shape, NFACE> receive;
	std::uint32_t direct_sends = 0;
	std::uint32_t direct_receives = 0;
	std::array<std::uint32_t, 2> ready_after_axis{};

	// All intermediate points of an adjacent x -> y -> z route lie in
	// each endpoint's 3x3x3 stencil. No remote topology queries are needed.
	static hydro_face_exchange_plan make(std::uint32_t neighbors) {
		using point = std::array<int, NDIM>;
		const point center{};
		const auto present = [&](const point& p) {
			if (p == center) return true;
			geo::direction d;
			d.set(p[0], p[1], p[2]);
			return (neighbors & (1u << d.flat_index())) != 0;
		};
		const auto reachable = [&](point from, const point& to) {
			if (!present(from)) return false;
			for (int axis = 0; axis < NDIM; ++axis) {
				from[axis] = to[axis];
				if (!present(from)) return false;
			}
			return true;
		};
		const auto layout = [&](const point& relay, int axis) {
			unsigned sectors = 0;
			const int x_extent = axis > XDIM;
			const int y_extent = axis > YDIM;
			for (int y = -y_extent; y <= y_extent; ++y) {
				for (int x = -x_extent; x <= x_extent; ++x) {
					const point source{relay[0] + x, relay[1] + y, relay[2]};
					if (reachable(source, relay)) sectors |= 1u << (3 * (y + 1) + x + 1);
				}
			}
			return hydro_packet_shape::from_sectors(sectors);
		};
		hydro_face_exchange_plan plan;
		for (const auto dim : geo::dimension::full_set()) plan.send[dim] = layout(center, dim);
		for (const auto dir : geo::direction::full_set()) {
			const auto bit = 1u << dir.flat_index();
			if (!(neighbors & bit)) continue;
			const point other{int(dir[0]), int(dir[1]), int(dir[2])};
			if (dir.is_face()) {
				const auto face = dir.to_face();
				plan.receive[face] = layout(other, face.get_dimension());
			} else {
				if (!reachable(center, other)) plan.direct_sends |= bit;
				if (!reachable(other, center)) plan.direct_receives |= bit;
			}
			if (other[ZDIM] == 0 && !(plan.direct_receives & bit)) {
				plan.ready_after_axis[YDIM] |= bit;
				if (other[YDIM] == 0) plan.ready_after_axis[XDIM] |= bit;
			}
		}
		return plan;
	}
};
