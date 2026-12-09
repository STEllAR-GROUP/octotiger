// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/node_multigrid_mpi.hpp"

#include <stdexcept>

namespace octotiger::multigrid {
namespace {
// Written by main before HPX starts, then read by the locality action. A
// worker must know the thread support *before* making its first MPI call.
int world_size = 0;
int thread_support = MPI_THREAD_SINGLE;
}

node_mpi_environment::node_mpi_environment(int& argc, char**& argv) {
    if (world_size != 0)
        throw std::logic_error("The Octo-Tiger node MPI environment is already active");
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (finalized) throw std::logic_error("MPI has already been finalized");
        MPI_Query_thread(&thread_support);
    } else {
        // HPX may use its MPI parcelport concurrently with the Poisson cycle.
        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &thread_support) != MPI_SUCCESS)
            throw std::runtime_error("MPI initialization failed for Octo-Tiger");
        owns_mpi_ = true;
    }
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    // MPI can provide different levels on different ranks. Cache the common
    // guarantee while all main threads can legally participate.
    if (world_size > 1)
        MPI_Allreduce(MPI_IN_PLACE, &thread_support, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
}

node_mpi_environment::~node_mpi_environment() {
    world_size = 0;
    if (owns_mpi_) MPI_Finalize();
}

MPI_Comm node_multigrid_communicator(unsigned localities) {
    if (world_size == 0)
        throw std::logic_error("The node multigrid MPI environment must be initialized before HPX");
    if (static_cast<unsigned>(world_size) != localities)
        throw std::runtime_error("Node multigrid requires one MPI rank per HPX locality");
    if (thread_support != MPI_THREAD_MULTIPLE)
        throw std::runtime_error("Node multigrid requires MPI_THREAD_MULTIPLE for concurrent HPX and solver calls");

    return MPI_COMM_WORLD;
}

} // namespace octotiger::multigrid
