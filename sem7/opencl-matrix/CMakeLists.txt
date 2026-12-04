cmake_minimum_required(VERSION 3.21)

project(opencl_matrix LANGUAGES CXX)

find_package(OpenCL 1.2 REQUIRED)

add_subdirectory(../../flags flags)
add_subdirectory(../lab1/matrix_core matrix_core)

add_executable(opencl_matrix)
target_sources(opencl_matrix
    PRIVATE
        src/main.cpp
        src/opencl_matrix.cpp
)
target_include_directories(opencl_matrix PRIVATE include/)
target_compile_definitions(opencl_matrix
    PRIVATE
        CL_TARGET_OPENCL_VERSION=120
        OPENCL_KERNEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/kernels/multiply.cl"
)
target_link_libraries(opencl_matrix
    PRIVATE
        matrix_core
        OpenCL::OpenCL
)
