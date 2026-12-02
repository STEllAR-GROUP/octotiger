// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/node_location.hpp"

class grid;
namespace unitiger_reconstruction { struct halo_direction; }

namespace weno_amr {
// Called after form_tree has rebuilt connections on every locality.
void rebuild();
unsigned trace_faces(const node_location&);
const unitiger_reconstruction::halo_direction& hydro_packet(const geo::direction&, unsigned receiver_faces);
void register_counters();
std::pair<real,real> amr_error(const node_location&,grid&);
void publish_restriction(const node_location&, std::size_t cycle, const std::vector<real>& restricted);
void publish_coarse(const node_location&, std::size_t cycle, const grid&);
void complete_dual_energy(const node_location&, std::size_t cycle, grid&, double time);
void fill_fine(const node_location&, std::size_t cycle, grid&);
} // namespace weno_amr
