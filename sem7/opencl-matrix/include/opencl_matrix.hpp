#ifndef OPENCL_MATRIX_HPP
#define OPENCL_MATRIX_HPP

#include "matrix.hpp"

#include <CL/cl.h>

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>

namespace clmatrix {

template <auto Release> struct ReleaseObject {
    template <typename T> void operator()(T* handle) const noexcept { Release(handle); }
};

template <typename Handle, auto Release>
using Object = std::unique_ptr<std::remove_pointer_t<Handle>, ReleaseObject<Release>>;

struct Timing {
    double kernel_ms;
    double total_ms;
};

class Multiplier {
public:
    explicit Multiplier(bool use_cpu);

    std::string device_name() const;
    void prepare(std::size_t n);
    Timing run(const matmul::Matrix& a, const matmul::Matrix& b, matmul::Matrix& c);

private:
    struct KernelVariant {
        std::size_t group_rows;
        std::size_t rows_per_item;
        std::size_t columns_per_item;
        std::size_t tile_depth;
        Object<cl_kernel, clReleaseKernel> kernel;

        std::string build_options() const;
    };

    KernelVariant& variant_for(std::size_t n);

    cl_device_id device_;
    Object<cl_context, clReleaseContext> context_;
    Object<cl_command_queue, clReleaseCommandQueue> queue_;
    KernelVariant small_{4, 4, 4, 16, {}};
    KernelVariant large_{8, 8, 4, 16, {}};
    Object<cl_mem, clReleaseMemObject> a_;
    Object<cl_mem, clReleaseMemObject> b_;
    Object<cl_mem, clReleaseMemObject> c_;
    std::size_t n_ = 0;
};

}

#endif
