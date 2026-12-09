// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/config/export_definitions.hpp"
#include <mpi.h>

namespace octotiger::multigrid {

// Construct on the ordinary main thread before HPX starts. Scope its lifetime
// around hpx::init so MPI outlives every locality action and parcel operation.
class OCTOTIGER_EXPORT node_mpi_environment {
public:
    node_mpi_environment(int& argc, char**& argv);
    ~node_mpi_environment();
    node_mpi_environment(const node_mpi_environment&) = delete;
    node_mpi_environment& operator=(const node_mpi_environment&) = delete;

private:
    bool owns_mpi_ = false;
};

// Return the borrowed process communicator after validating the HPX deployment.
// Each locality participates once. The solver duplicates it for its own traffic.
OCTOTIGER_EXPORT MPI_Comm node_multigrid_communicator(unsigned localities);

} // namespace octotiger::multigrid
