# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(triton_nve_aoti_hook LANGUAGES CXX CUDA)

set(PYTORCH_BACKEND_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../pytorch_backend" CACHE PATH
    "Triton PyTorch backend source containing the AOTI loader hook ABI header")
find_path(AOTI_HOOK_INCLUDE triton_pytorch_aoti_loader_hooks.h
          PATHS "${PYTORCH_BACKEND_ROOT}/include" NO_DEFAULT_PATH REQUIRED)

set(NVE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../nve" CACHE PATH "NVE v26.11 source, including submodules")
set(NVE_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../python/pynve" CACHE PATH "NVE v26.11 shared libraries")
file(STRINGS "${NVE_ROOT}/version.txt" NVE_VERSION LIMIT_COUNT 1)
if(NOT NVE_VERSION MATCHES "^26\\.11(\\.|$)")
  message(FATAL_ERROR "Expected NVE 26.11 headers at ${NVE_ROOT}, found ${NVE_VERSION}")
endif()

set(requested_architectures "${CMAKE_CUDA_ARCHITECTURES}")
set(requested_cuda_flags "${CMAKE_CUDA_FLAGS}")
find_package(Torch REQUIRED)
# Torch's find_package can append its own -gencode and reset the arch list.
set(CMAKE_CUDA_ARCHITECTURES "${requested_architectures}")
set(CMAKE_CUDA_FLAGS "${requested_cuda_flags}")
find_package(CUDAToolkit REQUIRED)
find_library(NVE_TORCH_OPS nve-torch-ops PATHS "${NVE_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(NVE_COMMON nve-common PATHS "${NVE_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_path(NVE_JSON_INCLUDE nlohmann/json.hpp HINTS "${NVE_ROOT}/third_party/json/include" REQUIRED)
if(NOT DEFINED NVE_CACHE_LINE_SIZE)
  execute_process(COMMAND getconf LEVEL1_DCACHE_LINESIZE OUTPUT_VARIABLE NVE_CACHE_LINE_SIZE
                  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()

add_library(nve_init_hook SHARED nve_init_hook.cu)
set_target_properties(nve_init_hook PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES
  BUILD_RPATH "${NVE_LIB_DIR}" INSTALL_RPATH "${NVE_LIB_DIR}")
target_include_directories(nve_init_hook PRIVATE "${AOTI_HOOK_INCLUDE}" "${NVE_ROOT}" "${NVE_ROOT}/include"
  "${NVE_JSON_INCLUDE}" "${NVE_ROOT}/third_party/dlpack/include" ${TORCH_INCLUDE_DIRS})
separate_arguments(TORCH_HOST_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(nve_init_hook PRIVATE ${TORCH_HOST_FLAGS}
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>")
target_compile_definitions(nve_init_hook PRIVATE
  NVE_CACHE_LINE_SIZE=${NVE_CACHE_LINE_SIZE}
  NVE_FEATURE_HT_PART_FNV1A=1 NVE_FEATURE_HT_KEY_64=1)
# Loading the hook also registers nve_ops before the backend opens model.pt2.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hook.exports" CONTENT
  "{ global: triton_pytorch_get_aoti_loader_hooks; local: *; };\n")
target_link_options(nve_init_hook PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_BINARY_DIR}/hook.exports")
target_link_libraries(nve_init_hook PRIVATE ${NVE_TORCH_OPS} ${NVE_COMMON} ${TORCH_LIBRARIES}
  CUDA::cudart CUDA::cuda_driver)
install(TARGETS nve_init_hook LIBRARY DESTINATION lib)
