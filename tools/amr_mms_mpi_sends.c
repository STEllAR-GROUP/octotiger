/* Distributed under the Boost Software License, Version 1.0.
 * Open MPI profiling interface for the HPX MPI parcelport benchmark.
 * HPX submits all header, payload and acknowledgement sends through MPI_Isend.
 */
#include <mpi.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

static _Atomic uint64_t messages, bytes;

int MPI_Isend(const void *buf, int count, MPI_Datatype type, int dest, int tag,
              MPI_Comm comm, MPI_Request *req)
{
    int rc = PMPI_Isend(buf, count, type, dest, tag, comm, req);
    if (rc == MPI_SUCCESS && dest != MPI_PROC_NULL) {
        int rank;
        PMPI_Comm_rank(comm, &rank);
        if (dest != rank) {
            MPI_Count element_bytes = 1;
            if (type != MPI_BYTE)
                PMPI_Type_size_x(type, &element_bytes);
            atomic_fetch_add_explicit(&messages, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&bytes, (uint64_t) count * element_bytes, memory_order_relaxed);
        }
    }
    return rc;
}

int MPI_Finalize(void)
{
    int rank;
    char path[96];
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    snprintf(path, sizeof(path), "mpi-transport-rank-%d.json", rank);
    FILE *out = fopen(path, "w");
    if (out) {
        fprintf(out, "{\"rank\":%d,\"messages\":%" PRIu64 ",\"bytes\":%" PRIu64 "}\n",
                rank, atomic_load(&messages), atomic_load(&bytes));
        fclose(out);
    } else {
        perror(path);
    }
    return PMPI_Finalize();
}
