cmake_minimum_required(VERSION 3.21)

project(opencl_sort LANGUAGES CXX)

find_package(OpenCL 1.2 REQUIRED)

add_subdirectory(../../flags flags)

add_executable(opencl_sort)

target_sources(opencl_sort
    PRIVATE
        src/main.cpp
        src/bitonic.cpp
)

target_include_directories(opencl_sort PRIVATE include/)

target_compile_definitions(opencl_sort
    PRIVATE
        CL_TARGET_OPENCL_VERSION=120
        OPENCL_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)

target_link_libraries(opencl_sort
    PRIVATE
        par-common-flags
        OpenCL::OpenCL
)
