# The MPI + NCCL backend of comm.hpp (included from CMakeLists.txt when SPC_ENABLE_MPI is on).
#
# MPI is used through its C API only (the system OpenMPI is built with GCC 15; no C++ type crosses that boundary).
# NCCL: SPC_NCCL_INCLUDE_DIR / SPC_NCCL_LIBRARY when both are set, else the system's (NVIDIA's packages libnccl2 and
# libnccl-dev, 2.32.6 on the cluster and the dev PC: tools/setup_toolchain.sh versions). Until 2026-11-25 the dev PC
# took the copy in the reference checkout's Python venv; a build folder configured then still names it in its cache
# (SPC_NCCL_*): such a cached path into a PufferDrive checkout is searched again.
find_package(MPI COMPONENTS C)
set(SPC_NCCL_INCLUDE_DIR "" CACHE PATH "Directory that contains nccl.h")
set(SPC_NCCL_LIBRARY "" CACHE FILEPATH "Path of libnccl.so")
if(SPC_NCCL_INCLUDE_DIR MATCHES "/PufferDrive/" OR SPC_NCCL_LIBRARY MATCHES "/PufferDrive/")
    unset(SPC_NCCL_INCLUDE_DIR CACHE)
    unset(SPC_NCCL_LIBRARY CACHE)
    unset(spc_nccl_include CACHE)
    unset(spc_nccl_library CACHE)
endif()
if(NOT SPC_NCCL_INCLUDE_DIR OR NOT SPC_NCCL_LIBRARY)
    find_path(spc_nccl_include nccl.h)
    find_library(spc_nccl_library NAMES nccl)
    set(SPC_NCCL_INCLUDE_DIR "${spc_nccl_include}" CACHE PATH "Directory that contains nccl.h" FORCE)
    set(SPC_NCCL_LIBRARY "${spc_nccl_library}" CACHE FILEPATH "Path of libnccl.so" FORCE)
endif()

if(MPI_C_FOUND AND SPC_NCCL_INCLUDE_DIR AND SPC_NCCL_LIBRARY)
    message(STATUS "comm: MPI ${MPI_C_VERSION} and NCCL (${SPC_NCCL_LIBRARY}) found, building the multi-GPU backend")
    spc_add_library(spc_comm SOURCES comm_mpi_nccl.cpp LIBS spc_gpu)
    target_include_directories(spc_comm SYSTEM PRIVATE ${MPI_C_INCLUDE_DIRS} "${SPC_NCCL_INCLUDE_DIR}")
    # Libraries by full path: an imported MPI target would add the C compiler's library directories (GCC 15) to the
    # g++ 16 link line (PLAN.md section 6, boundary rule).
    get_filename_component(spc_nccl_library_dir "${SPC_NCCL_LIBRARY}" DIRECTORY)
    target_link_libraries(spc_comm PUBLIC ${MPI_C_LIBRARIES} "${SPC_NCCL_LIBRARY}")
    target_link_options(spc_comm PUBLIC "LINKER:-rpath,${spc_nccl_library_dir}")
else()
    message(STATUS "comm: MPI or NCCL not found (MPI_C_FOUND=${MPI_C_FOUND}, nccl.h in '${SPC_NCCL_INCLUDE_DIR}', "
                   "library '${SPC_NCCL_LIBRARY}'), building the single-rank backend only")
    add_library(spc_comm ALIAS spc_comm_single)
endif()
