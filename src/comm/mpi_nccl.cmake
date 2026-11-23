# The MPI + NCCL backend of comm.hpp (included from CMakeLists.txt when SPC_ENABLE_MPI is on).
#
# MPI is used through its C API only (the system OpenMPI is built with GCC 15; no C++ type crosses that boundary).
# NCCL is searched in this order: SPC_NCCL_INCLUDE_DIR / SPC_NCCL_LIBRARY when both are set, the system paths (the
# cluster has /usr/include/nccl.h and libnccl.so), then the copy inside the reference checkout's Python venv (the
# dev PC).
find_package(MPI COMPONENTS C)
set(SPC_NCCL_INCLUDE_DIR "" CACHE PATH "Directory that contains nccl.h")
set(SPC_NCCL_LIBRARY "" CACHE FILEPATH "Path of libnccl.so")
if(NOT SPC_NCCL_INCLUDE_DIR OR NOT SPC_NCCL_LIBRARY)
    # the system installation first; the reference venv's copy only when the system has none
    find_path(spc_nccl_include nccl.h)
    find_library(spc_nccl_library NAMES nccl)
    if(NOT spc_nccl_include OR NOT spc_nccl_library)
        file(GLOB spc_reference_nccl_dirs "${SPC_REFERENCE_ROOT}/.venv/lib/python*/site-packages/nvidia/nccl")
        find_path(spc_nccl_include nccl.h HINTS ${spc_reference_nccl_dirs} PATH_SUFFIXES include NO_DEFAULT_PATH)
        find_library(spc_nccl_library NAMES nccl libnccl.so.2 HINTS ${spc_reference_nccl_dirs} PATH_SUFFIXES lib
                     NO_DEFAULT_PATH)
    endif()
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
