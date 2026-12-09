#include "comm.h"
#include <stdexcept>

namespace octotiger::multigrid::detail {
namespace {
MPI_Comm active = MPI_COMM_NULL;
int rank, size, max_tag;
}
Communicator::Communicator(MPI_Comm source) {
    if (active != MPI_COMM_NULL)
        throw std::logic_error("A multigrid communicator is already active");
    if (MPI_Comm_dup(source, &active) != MPI_SUCCESS)
        throw std::runtime_error("Cannot duplicate multigrid communicator");
    MPI_Comm_rank(active, &rank);
    MPI_Comm_size(active, &size);
    int* value;
    int found;
    MPI_Comm_get_attr(active, MPI_TAG_UB, &value, &found);
    // MPI only requires the predefined attributes to be present on COMM_WORLD.
    if (!found) MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &value, &found);
    max_tag = found ? *value : 32767;
}
Communicator::~Communicator() { MPI_Comm_free(&active); }
MPI_Comm mpi_comm() { return active; }
int MPI_rank() { return rank; }
int MPI_size() { return size; }
int mpi_tag_upper_bound() { return max_tag; }
}
