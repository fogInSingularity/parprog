#include "opencl_matrix.hpp"

#include <CL/cl_ext.h>

#include <array>
#include <chrono>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace clmatrix {
namespace {

constexpr std::size_t group_columns = 8;
constexpr std::size_t vector_width = 4;

using Context = Object<cl_context, clReleaseContext>;
using Queue = Object<cl_command_queue, clReleaseCommandQueue>;
using Program = Object<cl_program, clReleaseProgram>;
using Kernel = Object<cl_kernel, clReleaseKernel>;
using Buffer = Object<cl_mem, clReleaseMemObject>;
using Event = Object<cl_event, clReleaseEvent>;

void check(cl_int status, std::string_view call) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(call) + " returned " + std::to_string(status));
    }
}

template <typename T> T device_value(cl_device_id device, cl_device_info property) {
    T value{};
    check(clGetDeviceInfo(device, property, sizeof(value), &value, nullptr), "clGetDeviceInfo");
    return value;
}

cl_device_id select_device(bool use_cpu) {
    cl_uint count = 0;
    const auto status = clGetPlatformIDs(0, nullptr, &count);
    if (status == CL_PLATFORM_NOT_FOUND_KHR || (status == CL_SUCCESS && count == 0)) {
        throw std::runtime_error("No OpenCL platforms found");
    }
    check(status, "clGetPlatformIDs");
    std::vector<cl_platform_id> platforms(count);
    check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
    const auto type = use_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
    for (const auto platform : platforms) {
        cl_uint device_count = 0;
        const auto result = clGetDeviceIDs(platform, type, 0, nullptr, &device_count);
        if (result == CL_DEVICE_NOT_FOUND) {
            continue;
        }
        check(result, "clGetDeviceIDs");
        std::vector<cl_device_id> devices(device_count);
        check(clGetDeviceIDs(platform, type, device_count, devices.data(), nullptr),
              "clGetDeviceIDs");
        for (const auto device : devices) {
            if (device_value<cl_bool>(device, CL_DEVICE_AVAILABLE) &&
                device_value<cl_bool>(device, CL_DEVICE_COMPILER_AVAILABLE)) {
                return device;
            }
        }
    }
    throw std::runtime_error(use_cpu ? "No OpenCL CPU with a compiler"
                                     : "No OpenCL GPU with a compiler");
}

Context make_context(cl_device_id device) {
    cl_int status = CL_SUCCESS;
    Context context(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status));
    check(status, "clCreateContext");
    return context;
}

Queue make_queue(cl_context context, cl_device_id device) {
    cl_int status = CL_SUCCESS;
    Queue queue(clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &status));
    check(status, "clCreateCommandQueue");
    return queue;
}

Kernel make_kernel(cl_context context, cl_device_id device, const std::string& options) {
    std::ifstream input(OPENCL_KERNEL_PATH);
    if (!input) {
        throw std::runtime_error("Cannot open " OPENCL_KERNEL_PATH);
    }
    const std::string source{std::istreambuf_iterator<char>(input), {}};
    const auto* code = source.c_str();
    const auto length = source.size();
    cl_int status = CL_SUCCESS;
    Program program(clCreateProgramWithSource(context, 1, &code, &length, &status));
    check(status, "clCreateProgramWithSource");
    status = clBuildProgram(program.get(), 1, &device, options.c_str(), nullptr, nullptr);
    if (status != CL_SUCCESS) {
        std::size_t bytes = 0;
        clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &bytes);
        std::vector<char> log(bytes + 1, '\0');
        if (bytes != 0) {
            clGetProgramBuildInfo(
                program.get(), device, CL_PROGRAM_BUILD_LOG, bytes, log.data(), nullptr);
        }
        throw std::runtime_error("clBuildProgram returned " + std::to_string(status) + "\n" +
                                 log.data());
    }
    Kernel kernel(clCreateKernel(program.get(), "multiply", &status));
    check(status, "clCreateKernel");
    return kernel;
}

Buffer make_buffer(cl_context context, cl_mem_flags flags, std::size_t bytes) {
    cl_int status = CL_SUCCESS;
    Buffer buffer(clCreateBuffer(context, flags, bytes, nullptr, &status));
    check(status, "clCreateBuffer");
    return buffer;
}

template <typename T> void set_arg(cl_kernel kernel, cl_uint index, const T& value) {
    check(clSetKernelArg(kernel, index, sizeof(value), &value), "clSetKernelArg");
}

void upload(cl_command_queue queue, cl_mem buffer, const float* data, std::size_t bytes) {
    check(clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes, data, 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");
}

double kernel_ms(cl_event event) {
    cl_ulong start = 0;
    cl_ulong end = 0;
    check(
        clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr),
        "clGetEventProfilingInfo");
    check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
          "clGetEventProfilingInfo");
    return static_cast<double>(end - start) / 1e6;
}

}

Multiplier::Multiplier(bool use_cpu)
    : device_(select_device(use_cpu)), context_(make_context(device_)),
      queue_(make_queue(context_.get(), device_)) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr cl_uint nvidia = 0x10de;
    if (device_value<cl_uint>(device_, CL_DEVICE_VENDOR_ID) == nvidia) {
        large_ = {16, 8, 2, 32, true, {}};
    }
}

Multiplier::KernelVariant& Multiplier::variant_for(std::size_t n) {
    return n <= 256 ? small_ : large_;
}

std::string Multiplier::device_name() const {
    std::size_t length = 0;
    check(clGetDeviceInfo(device_, CL_DEVICE_NAME, 0, nullptr, &length), "clGetDeviceInfo");
    std::string name(length, '\0');
    check(clGetDeviceInfo(device_, CL_DEVICE_NAME, length, name.data(), nullptr),
          "clGetDeviceInfo");
    name.resize(length - 1);
    return name;
}

void Multiplier::prepare(std::size_t n) {
    if (n == 0 || n > std::numeric_limits<cl_uint>::max() / n ||
        n > std::numeric_limits<std::size_t>::max() / sizeof(float) / n) {
        throw std::invalid_argument("Matrix size does not fit the index range");
    }
    if (n == n_) {
        return;
    }
    const auto bytes = n * n * sizeof(float);
    if (bytes > device_value<cl_ulong>(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE) ||
        bytes > device_value<cl_ulong>(device_, CL_DEVICE_GLOBAL_MEM_SIZE) / 3) {
        throw std::invalid_argument("Three matrices do not fit in OpenCL device memory");
    }

    auto& variant = variant_for(n);
    if (!variant.kernel) {
        auto options = "-cl-std=CL1.2 -DGROUP_COLUMNS=" + std::to_string(group_columns) +
                       " -DGROUP_ROWS=" + std::to_string(variant.group_rows) +
                       " -DVECTOR_WIDTH=" + std::to_string(vector_width) +
                       " -DROWS_PER_ITEM=" + std::to_string(variant.rows_per_item) +
                       " -DVECTORS_PER_ITEM=" + std::to_string(variant.vectors_per_item) +
                       " -DTILE_DEPTH=" + std::to_string(variant.tile_depth);
        if (variant.transpose_a) {
            options += " -DTRANSPOSE_A";
        }
        variant.kernel = make_kernel(context_.get(), device_, options);
    }
    const auto kernel = variant.kernel.get();
    n_ = 0;
    a_.reset();
    b_.reset();
    c_.reset();
    auto a = make_buffer(context_.get(), CL_MEM_READ_ONLY, bytes);
    auto b = make_buffer(context_.get(), CL_MEM_READ_ONLY, bytes);
    auto c = make_buffer(context_.get(), CL_MEM_WRITE_ONLY, bytes);
    set_arg(kernel, 0, a.get());
    set_arg(kernel, 1, b.get());
    set_arg(kernel, 2, c.get());
    set_arg(kernel, 3, static_cast<cl_uint>(n));
    a_ = std::move(a);
    b_ = std::move(b);
    c_ = std::move(c);
    n_ = n;
}

Timing Multiplier::run(const matmul::Matrix& a, const matmul::Matrix& b, matmul::Matrix& c) {
    if (a.size() != n_ || b.size() != n_ || c.size() != n_) {
        throw std::invalid_argument("Matrix sizes must match the prepared buffers");
    }
    const auto bytes = n_ * n_ * sizeof(float);
    const auto& variant = variant_for(n_);
    const auto tile_columns = group_columns * variant.vectors_per_item * vector_width;
    const auto tile_rows = variant.group_rows * variant.rows_per_item;
    const std::array local{group_columns, variant.group_rows};
    const std::array global{
        ((n_ + tile_columns - 1) / tile_columns) * group_columns,
        ((n_ + tile_rows - 1) / tile_rows) * variant.group_rows,
    };
    const auto start = std::chrono::steady_clock::now();
    upload(queue_.get(), a_.get(), a.view().data, bytes);
    upload(queue_.get(), b_.get(), b.view().data, bytes);
    cl_event event = nullptr;
    const auto status = clEnqueueNDRangeKernel(queue_.get(),
                                               variant.kernel.get(),
                                               global.size(),
                                               nullptr,
                                               global.data(),
                                               local.data(),
                                               0,
                                               nullptr,
                                               &event);
    Event completed(event);
    check(status, "clEnqueueNDRangeKernel");
    check(clEnqueueReadBuffer(
              queue_.get(), c_.get(), CL_TRUE, 0, bytes, c.view().data, 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return {kernel_ms(completed.get()), std::chrono::duration<double, std::milli>(elapsed).count()};
}

}
