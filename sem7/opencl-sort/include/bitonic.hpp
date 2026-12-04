#ifndef BITONIC_HPP
#define BITONIC_HPP

#include <CL/cl.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>

namespace bitonic {

template <auto Release> struct ReleaseObject {
    template <typename T> void operator()(T* handle) const noexcept { Release(handle); }
};

template <typename Handle, auto Release>
using Object = std::unique_ptr<std::remove_pointer_t<Handle>, ReleaseObject<Release>>;

struct Timing {
    double kernel_ms{};
    double total_ms{};
};

inline constexpr std::size_t max_values = std::size_t{1} << 31;

class Sort {
public:
    explicit Sort(bool use_cpu);

    std::string device_name() const;
    std::size_t tile_limit() const;
    void prepare(std::size_t size);
    Timing run(std::span<const std::uint32_t> input, std::span<std::uint32_t> output);

private:
    cl_device_id device_;
    Object<cl_context, clReleaseContext> context_;
    Object<cl_command_queue, clReleaseCommandQueue> queue_;
    Object<cl_program, clReleaseProgram> program_;
    Object<cl_kernel, clReleaseKernel> tiles_;
    Object<cl_kernel, clReleaseKernel> pairs_;
    Object<cl_kernel, clReleaseKernel> quads_;
    Object<cl_kernel, clReleaseKernel> octets_;
    std::size_t tile_limit_;
    std::size_t lane_limit_;
    Object<cl_mem, clReleaseMemObject> buffer_;
    std::size_t padded_size_{};
};

}

#endif
