cmake_minimum_required(VERSION 3.21)

project(opencl_info LANGUAGES CXX)

find_package(OpenCL 1.2 REQUIRED)

add_subdirectory(../../flags flags)

add_executable(opencl_info src/main.cpp)

target_compile_definitions(opencl_info PRIVATE CL_TARGET_OPENCL_VERSION=120)

target_link_libraries(opencl_info
    PRIVATE
        par-common-flags
        OpenCL::OpenCL
)
