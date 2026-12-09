#pragma once
#include <mpi.h>

namespace octotiger::multigrid::detail {
// The historical tree keeps one active hierarchy per process. The duplicate
// communicator gives its neighbor and parent-child messages a private context.
class Communicator {
public:
    explicit Communicator(MPI_Comm source);
    ~Communicator();
    Communicator(Communicator const&) = delete;
    Communicator& operator=(Communicator const&) = delete;
};
MPI_Comm mpi_comm();
int MPI_rank();
int MPI_size();
int mpi_tag_upper_bound();
}
