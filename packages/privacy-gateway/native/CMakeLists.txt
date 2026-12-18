cmake_minimum_required(VERSION 3.20)

if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND NOT DEFINED CMAKE_OSX_ARCHITECTURES)
  set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Target architectures")
endif()
project(spark17_privacy_runtime LANGUAGES C CXX)

set(SPARK_LLAMA_SOURCE "" CACHE PATH "Path to the Spark llama.cpp source with the feature-only graph patch")
set(SPARK_LLAMA_STATIC_BUILD "" CACHE PATH "Optional path to an existing MSVC build of that source")
if(NOT EXISTS "${SPARK_LLAMA_SOURCE}/include/llama.h")
  message(FATAL_ERROR "Set SPARK_LLAMA_SOURCE to the compatible Spark llama.cpp source directory.")
endif()

add_library(spark17_head SHARED head.cpp)
add_library(spark17_backbone SHARED bridge.cpp)
foreach(target spark17_head spark17_backbone)
  target_compile_features(${target} PRIVATE cxx_std_17)
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/runtime"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/runtime")
endforeach()
target_include_directories(spark17_backbone PRIVATE "${SPARK_LLAMA_SOURCE}/src")
if(MSVC)
  target_compile_options(spark17_head PRIVATE /O2 /fp:precise /W4)
  target_compile_options(spark17_backbone PRIVATE /utf-8)
  set_property(TARGET spark17_head PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if(APPLE)
  set_target_properties(spark17_head spark17_backbone PROPERTIES
    MACOSX_RPATH ON BUILD_RPATH "@loader_path" INSTALL_RPATH "@loader_path")
  option(GGML_METAL "Use the Metal GPU backend" ON)
  option(GGML_METAL_EMBED_LIBRARY "Embed the Metal shader resource in the runtime" ON)
  option(GGML_OPENMP "Use OpenMP for CPU inference" OFF)
elseif(WIN32)
  option(GGML_VULKAN "Use the Vulkan GPU backend" OFF)
endif()

if(SPARK_LLAMA_STATIC_BUILD)
  if(NOT MSVC OR GGML_VULKAN)
    message(FATAL_ERROR "SPARK_LLAMA_STATIC_BUILD is for the existing MSVC CPU libraries.")
  endif()
  target_include_directories(spark17_backbone PRIVATE
    "${SPARK_LLAMA_SOURCE}/include" "${SPARK_LLAMA_SOURCE}/ggml/include")
  target_link_libraries(spark17_backbone PRIVATE
    "${SPARK_LLAMA_STATIC_BUILD}/src/Release/llama.lib"
    "${SPARK_LLAMA_STATIC_BUILD}/ggml/src/Release/ggml.lib"
    "${SPARK_LLAMA_STATIC_BUILD}/ggml/src/Release/ggml-cpu.lib"
    "${SPARK_LLAMA_STATIC_BUILD}/ggml/src/Release/ggml-base.lib")
else()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  if(APPLE AND GGML_METAL AND NOT GGML_METAL_EMBED_LIBRARY)
    message(FATAL_ERROR "The self-contained Metal runtime requires GGML_METAL_EMBED_LIBRARY=ON.")
  endif()
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  add_subdirectory("${SPARK_LLAMA_SOURCE}" llama EXCLUDE_FROM_ALL)
  target_link_libraries(spark17_backbone PRIVATE llama)
endif()
