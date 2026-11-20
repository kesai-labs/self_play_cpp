# comm: reductions between the ranks of a multi-GPU run. The single-rank backend is always available as
# spc_comm_single (tests use it); spc_comm is the backend the trainer links.
if(NOT SPC_ENABLE_CUDA)
    return()
endif()
spc_add_library(spc_comm_single SOURCES comm_single.cpp LIBS spc_gpu)
if(SPC_ENABLE_MPI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/comm_mpi_nccl.cpp")
    include("${CMAKE_CURRENT_SOURCE_DIR}/mpi_nccl.cmake")
else()
    add_library(spc_comm ALIAS spc_comm_single)
endif()
