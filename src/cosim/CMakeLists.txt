# cosim: the co-simulations in C++: the CARLA agents' policy server (spc_cosim_server), the nuPlan planner's server
# (spc_nuplan_server), the replay pages of both (spc_cosim_pages) and AlpaSim's driver (alpasim_driver.hpp). See
# README.md for the map to the reference's Python (its opengigaflow/ocean/cosim). Runs the policy on the CPU; the
# GPU libraries come in through the parameter layout of src/policy only.
if(NOT TARGET spc_ppo OR NOT TARGET spc_eval_replay OR NOT TARGET spc_eval_config)
    return()
endif()
find_package(ZLIB REQUIRED)
spc_add_library(spc_cosim
    SOURCES
        alpasim_bridge.cpp
        alpasim_driver.cpp
        alpasim_eval.cpp
        alpasim_pages.cpp
        alpasim_service.cpp
        cosim_bridge.cpp
        cosim_env.cpp
        cosim_goals.cpp
        cosim_ground_truth.cpp
        cosim_npz.cpp
        cosim_obs_replay.cpp
        cosim_pages.cpp
        cosim_pedals.cpp
        cosim_plant_hold.cpp
        cosim_policy.cpp
        cosim_route_lanes.cpp
        cosim_segment_grid.cpp
        cosim_server.cpp
        cosim_shadow.cpp
        cosim_town.cpp
        nuplan_bicycle.cpp
        nuplan_bridge.cpp
        nuplan_pages.cpp
        nuplan_planner.cpp
        nuplan_server.cpp
    LIBS spc_ppo spc_env spc_eval_replay spc_eval_config spc_io ZLIB::ZLIB)

# AlpaSim's gRPC side (alpasim_grpc.hpp, spc_alpasim): only with the toolchain's gRPC (tools/setup_toolchain.sh grpc).
# AlpaSim's protocol (third_party/alpasim_grpc, vendored .proto files) is compiled into spc_alpasim_proto.
set(SPC_GRPC_ROOT "${PROJECT_SOURCE_DIR}/toolchain/grpc-1.84.4" CACHE PATH "gRPC install prefix (spc_alpasim)")
if(EXISTS "${SPC_GRPC_ROOT}/lib/cmake/grpc/gRPCConfig.cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${SPC_GRPC_ROOT}")
    # protobuf first: gRPC was built with its own copy of it, so gRPC's package refers to protobuf's targets without
    # finding the package itself ("imported targets are referenced, but are missing: protobuf::libprotobuf")
    find_package(protobuf CONFIG REQUIRED)
    find_package(gRPC CONFIG REQUIRED)
    set(alpasim_proto_root "${PROJECT_SOURCE_DIR}/third_party/alpasim_grpc")
    set(alpasim_generated "${CMAKE_CURRENT_BINARY_DIR}/alpasim_grpc_generated")
    set(alpasim_generated_sources "")
    foreach(name IN ITEMS common controller sensorsim egodriver runtime)
        set(proto "${alpasim_proto_root}/alpasim_grpc/v0/${name}.proto")
        set(stem "${alpasim_generated}/alpasim_grpc/v0/${name}")
        add_custom_command(
            OUTPUT "${stem}.pb.cc" "${stem}.pb.h" "${stem}.grpc.pb.cc" "${stem}.grpc.pb.h"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${alpasim_generated}"
            COMMAND $<TARGET_FILE:protobuf::protoc> --cpp_out=${alpasim_generated} --grpc_out=${alpasim_generated}
                    --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin> -I "${alpasim_proto_root}" "${proto}"
            DEPENDS "${proto}" protobuf::protoc gRPC::grpc_cpp_plugin
            COMMENT "protoc: alpasim_grpc/v0/${name}.proto"
            VERBATIM)
        list(APPEND alpasim_generated_sources "${stem}.pb.cc" "${stem}.grpc.pb.cc")
    endforeach()
    # generated code: not this repository's, so none of spc_options' warning flags (and no -Werror)
    add_library(spc_alpasim_proto STATIC ${alpasim_generated_sources})
    target_include_directories(spc_alpasim_proto SYSTEM PUBLIC "${alpasim_generated}")
    target_link_libraries(spc_alpasim_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)
    target_compile_options(spc_alpasim_proto PRIVATE -w)
    spc_add_library(spc_alpasim_grpc SOURCES alpasim_grpc.cpp LIBS spc_cosim spc_alpasim_proto)
else()
    message(STATUS "spc_alpasim: no gRPC under ${SPC_GRPC_ROOT} (tools/setup_toolchain.sh grpc): not built")
endif()
