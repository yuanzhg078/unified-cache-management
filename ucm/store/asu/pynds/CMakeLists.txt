# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

set(PYNDS_ROOT "$ENV{PYNDS_ROOT}" CACHE PATH "Root of the built pynds_kv checkout")
find_path(PYNDS_INCLUDE_DIR nds_interface.h HINTS "${PYNDS_ROOT}/vllm/NDS_include" REQUIRED)
find_library(PYNDS_LIBRARY ndskv HINTS "${PYNDS_ROOT}/vllm/NDS_bin" REQUIRED)
find_package(Threads REQUIRED)

# The upstream Makefile builds libndskv without a SONAME. Link by name so
# DT_NEEDED never embeds the build machine's checkout path.
add_library(pynds_wrapper SHARED IMPORTED)
set_target_properties(pynds_wrapper PROPERTIES
    IMPORTED_LOCATION "${PYNDS_LIBRARY}" IMPORTED_NO_SONAME TRUE)
set(PYNDS_HEADERS "${PYNDS_INCLUDE_DIR}" "${UCM_ROOT_DIR}/kv_semantics/include")
add_library(ucm_pynds SHARED pynds_kv_client.cc)
target_include_directories(ucm_pynds PRIVATE ${PYNDS_HEADERS})
target_link_libraries(ucm_pynds PRIVATE pynds_wrapper Threads::Threads)
target_link_options(ucm_pynds PRIVATE "LINKER:-z,nodelete" "LINKER:-z,defs")
set_target_properties(ucm_pynds PROPERTIES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../../_pynds_kv_native")
install(TARGETS ucm_pynds LIBRARY DESTINATION ucm/store/asu COMPONENT ucm)

if(BUILD_UNIT_TESTS)
    add_subdirectory(tests)
endif()
