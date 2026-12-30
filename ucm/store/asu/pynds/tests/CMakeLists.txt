# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

# Standalone CTest only needs the wrapper header. No SDK, RDMA or device.
cmake_minimum_required(VERSION 3.18)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ucm_pynds_test LANGUAGES CXX)
    enable_testing()
    find_package(Threads REQUIRED)
    find_path(PYNDS_INCLUDE_DIR nds_interface.h
        HINTS "${PYNDS_ROOT}/vllm/NDS_include" "$ENV{PYNDS_ROOT}/vllm/NDS_include" REQUIRED)
    set(PYNDS_HEADERS "${PYNDS_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../kv_semantics/include")
endif()

add_executable(pynds_client.test ../pynds_kv_client.cc client_test.cc)
target_compile_features(pynds_client.test PRIVATE cxx_std_17)
target_include_directories(pynds_client.test PRIVATE ${PYNDS_HEADERS})
target_link_libraries(pynds_client.test PRIVATE Threads::Threads)
add_test(NAME PyNdsKvClient.RoundTrip COMMAND pynds_client.test)
