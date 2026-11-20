// Toolchain check 4: MPI starts every rank, the ranks see each other, and a reduction across them is correct.
// Run with at least two ranks, ideally spread over two nodes. Exits non-zero on a wrong result.
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "mpi_hello: MPI_Init failed\n");
        return 1;
    }
    int rank = 0;
    int rank_count = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &rank_count);

    char host_name[256];
    gethostname(host_name, sizeof host_name);
    host_name[sizeof host_name - 1] = '\0';

    int library_version_length = 0;
    char library_version[MPI_MAX_LIBRARY_VERSION_STRING];
    MPI_Get_library_version(library_version, &library_version_length);

    // every rank contributes rank + 1, so the sum over all ranks is n * (n + 1) / 2
    int local_value = rank + 1;
    int value_sum = 0;
    MPI_Allreduce(&local_value, &value_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int expected_sum = rank_count * (rank_count + 1) / 2;

    printf("mpi_hello: rank %d of %d on %s, allreduce sum %d (expected %d)\n", rank, rank_count, host_name, value_sum,
           expected_sum);
    if (rank == 0) printf("mpi_hello: %.60s\n", library_version);

    MPI_Finalize();
    return value_sum == expected_sum && rank_count >= 2 ? 0 : 1;
}
