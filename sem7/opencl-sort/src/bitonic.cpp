#include "bitonic.hpp"

#include <CL/cl_ext.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace bitonic {
namespace {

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
    T result{};
    check(clGetDeviceInfo(device, property, sizeof(result), &result, nullptr), "clGetDeviceInfo");
    return result;
}

cl_device_id select_device(bool use_cpu) {
    const auto type = use_cpu ? CL_DEVICE_TYPE_CPU : CL_DEVICE_TYPE_GPU;
    cl_uint count = 0;
    const auto result = clGetPlatformIDs(0, nullptr, &count);
    if (result == CL_PLATFORM_NOT_FOUND_KHR || (result == CL_SUCCESS && count == 0)) {
        throw std::runtime_error("No OpenCL platforms found");
    }
    check(result, "clGetPlatformIDs");
    std::vector<cl_platform_id> platforms(count);
    check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
    for (const auto platform : platforms) {
        cl_uint device_count = 0;
        const auto status = clGetDeviceIDs(platform, type, 0, nullptr, &device_count);
        if (status == CL_DEVICE_NOT_FOUND) {
            continue;
        }
        check(status, "clGetDeviceIDs");
        if (device_count == 0) {
            continue;
        }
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
    throw std::runtime_error(
        use_cpu ? "No available OpenCL CPU with a compiler"
                : "No available OpenCL GPU with a compiler. Use --cpu to test on CPU.");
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

std::string read_kernel(std::string_view filename) {
    const auto path = OPENCL_KERNEL_DIR "/" + std::string(filename);
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open OpenCL source: " + path);
    }

    std::string source = "#line 1 \"" + std::string(filename) + "\"\n";
    source.append(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    source.push_back('\n');
    return source;
}

Program make_program(cl_context context, cl_device_id device) {
    const std::array sources{
        read_kernel("bitonic_common.h"), read_kernel("compare.cl"), read_kernel("tiles.cl")};
    std::array<const char*, 3> code{sources[0].data(), sources[1].data(), sources[2].data()};
    const std::array sizes{sources[0].size(), sources[1].size(), sources[2].size()};
    cl_int status = CL_SUCCESS;
    Program program(
        clCreateProgramWithSource(context, code.size(), code.data(), sizes.data(), &status));
    check(status, "clCreateProgramWithSource");
    status = clBuildProgram(program.get(), 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (status != CL_SUCCESS) {
        std::size_t length = 0;
        if (clGetProgramBuildInfo(
                program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length) == CL_SUCCESS &&
            length > 0) {
            std::string log(length, '\0');
            if (clGetProgramBuildInfo(
                    program.get(), device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr) ==
                CL_SUCCESS) {
                log.pop_back();
                throw std::runtime_error("clBuildProgram returned " + std::to_string(status) +
                                         "\n" + log);
            }
        }
        check(status, "clBuildProgram");
    }
    return program;
}

Kernel make_kernel(cl_program program, const char* name) {
    cl_int status = CL_SUCCESS;
    Kernel kernel(clCreateKernel(program, name, &status));
    check(status, "clCreateKernel");
    return kernel;
}

std::pair<std::size_t, std::size_t> choose_tile(cl_device_id device, cl_kernel tiles) {
    constexpr std::size_t preferred_tile = 4096;
    constexpr std::size_t preferred_lanes = 256;
    const auto dimensions = device_value<cl_uint>(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS);
    std::vector<std::size_t> axes(dimensions);
    check(clGetDeviceInfo(device,
                          CL_DEVICE_MAX_WORK_ITEM_SIZES,
                          axes.size() * sizeof(axes.front()),
                          axes.data(),
                          nullptr),
          "clGetDeviceInfo");
    std::size_t kernel_limit = 0;
    cl_ulong kernel_local_memory = 0;
    check(
        clGetKernelWorkGroupInfo(
            tiles, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernel_limit), &kernel_limit, nullptr),
        "clGetKernelWorkGroupInfo");
    check(clGetKernelWorkGroupInfo(tiles,
                                   device,
                                   CL_KERNEL_LOCAL_MEM_SIZE,
                                   sizeof(kernel_local_memory),
                                   &kernel_local_memory,
                                   nullptr),
          "clGetKernelWorkGroupInfo");
    const auto local_memory = device_value<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE);
    const auto capacity =
        (local_memory - std::min(local_memory, kernel_local_memory)) / sizeof(cl_uint);
    const auto tile =
        std::bit_floor(static_cast<std::size_t>(std::min<cl_ulong>(preferred_tile, capacity)));
    const auto lanes = std::bit_floor(std::min({preferred_lanes, axes.front(), kernel_limit}));
    if (tile < 2 || lanes == 0) {
        throw std::runtime_error("OpenCL device cannot run a two-element local tile");
    }
    return {tile, lanes};
}

template <typename T> void set_arg(cl_kernel kernel, cl_uint index, const T& value) {
    check(clSetKernelArg(kernel, index, sizeof(value), &value), "clSetKernelArg");
}

Event enqueue(cl_command_queue queue,
              cl_kernel kernel,
              std::size_t count,
              const std::size_t* local) {
    cl_event event = nullptr;
    const auto status =
        clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &count, local, 0, nullptr, &event);
    Event result(event);
    check(status, "clEnqueueNDRangeKernel");
    return result;
}

cl_ulong duration(cl_event event) {
    cl_ulong begin = 0;
    cl_ulong end = 0;
    check(
        clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(begin), &begin, nullptr),
        "clGetEventProfilingInfo");
    check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
          "clGetEventProfilingInfo");
    return end - begin;
}

}

Sort::Sort(bool use_cpu)
    : device_(select_device(use_cpu)), context_(make_context(device_)),
      queue_(make_queue(context_.get(), device_)), program_(make_program(context_.get(), device_)),
      tiles_(make_kernel(program_.get(), "bitonic_tiles")),
      pairs_(make_kernel(program_.get(), "compare_pairs")),
      quads_(make_kernel(program_.get(), "compare_quads")),
      octets_(make_kernel(program_.get(), "compare_octets")) {
    static_assert(sizeof(cl_uint) == sizeof(std::uint32_t));
    const auto [tile, lanes] = choose_tile(device_, tiles_.get());
    tile_limit_ = tile;
    lane_limit_ = lanes;
}

std::string Sort::device_name() const {
    std::size_t length = 0;
    check(clGetDeviceInfo(device_, CL_DEVICE_NAME, 0, nullptr, &length), "clGetDeviceInfo");
    std::string name(length, '\0');
    check(clGetDeviceInfo(device_, CL_DEVICE_NAME, length, name.data(), nullptr),
          "clGetDeviceInfo");
    name.pop_back();
    return name;
}

std::size_t Sort::tile_limit() const {
    return tile_limit_;
}

void Sort::prepare(std::size_t size) {
    if (size < 2) {
        return;
    }
    if (size > max_values) {
        throw std::invalid_argument("Array exceeds the bitonic index limit");
    }
    const auto padded = std::bit_ceil(size);
    if (padded == padded_size_) {
        return;
    }
    if (padded > std::numeric_limits<std::size_t>::max() / sizeof(cl_uint) ||
        padded > device_value<cl_ulong>(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE) / sizeof(cl_uint)) {
        throw std::invalid_argument("Padded array exceeds the OpenCL allocation limit");
    }
    cl_int status = CL_SUCCESS;
    Buffer buffer(clCreateBuffer(
        context_.get(), CL_MEM_READ_WRITE, padded * sizeof(cl_uint), nullptr, &status));
    check(status, "clCreateBuffer");
    buffer_ = std::move(buffer);
    padded_size_ = padded;
}

Timing Sort::run(std::span<const std::uint32_t> input, std::span<std::uint32_t> output) {
    if (input.size() != output.size() || input.size() > max_values ||
        (input.size() >= 2 && std::bit_ceil(input.size()) != padded_size_)) {
        throw std::invalid_argument("Input and output must match the prepared OpenCL buffer");
    }
    if (input.size() < 2) {
        std::ranges::copy(input, output.begin());
        return {};
    }
    constexpr std::size_t small_tile = 256;
    constexpr std::size_t target_groups = 32;
    const auto size = padded_size_;
    const auto tile = std::min({size, tile_limit_, std::max(small_tile, size / target_groups)});
    const auto lanes = std::min(tile / 2, lane_limit_);
    const auto tile_work_items = size / tile * lanes;
    const auto rounds = std::bit_width(size / tile) - 1;
    std::vector<Event> events;
    events.reserve(1 + rounds * (rounds + 3) / 2);
    const auto start = std::chrono::steady_clock::now();
    check(clEnqueueWriteBuffer(queue_.get(),
                               buffer_.get(),
                               CL_TRUE,
                               0,
                               input.size_bytes(),
                               input.data(),
                               0,
                               nullptr,
                               nullptr),
          "clEnqueueWriteBuffer");
    if (input.size() < size) {
        constexpr auto padding_key = std::numeric_limits<cl_uint>::max();
        check(clEnqueueFillBuffer(queue_.get(),
                                  buffer_.get(),
                                  &padding_key,
                                  sizeof(padding_key),
                                  input.size_bytes(),
                                  (size - input.size()) * sizeof(cl_uint),
                                  0,
                                  nullptr,
                                  nullptr),
              "clEnqueueFillBuffer");
    }

    set_arg(tiles_.get(), 0, buffer_.get());
    set_arg(tiles_.get(), 1, cl_uint{0});
    check(clSetKernelArg(tiles_.get(), 2, tile * sizeof(cl_uint), nullptr), "clSetKernelArg");
    set_arg(tiles_.get(), 3, static_cast<cl_uint>(tile));
    events.push_back(enqueue(queue_.get(), tiles_.get(), tile_work_items, &lanes));

    set_arg(pairs_.get(), 0, buffer_.get());
    set_arg(quads_.get(), 0, buffer_.get());
    set_arg(octets_.get(), 0, buffer_.get());
    for (auto width = tile; width < size;) {
        width *= 2;
        set_arg(octets_.get(), 1, static_cast<cl_uint>(width));
        auto stride = width / 2;
        for (; stride / 4 >= tile; stride /= 8) {
            set_arg(octets_.get(), 2, static_cast<cl_uint>(stride));
            events.push_back(enqueue(queue_.get(), octets_.get(), size / 8, nullptr));
        }
        set_arg(quads_.get(), 1, static_cast<cl_uint>(width));
        for (; stride / 2 >= tile; stride /= 4) {
            set_arg(quads_.get(), 2, static_cast<cl_uint>(stride));
            events.push_back(enqueue(queue_.get(), quads_.get(), size / 4, nullptr));
        }
        if (stride >= tile) {
            set_arg(pairs_.get(), 1, static_cast<cl_uint>(width));
            set_arg(pairs_.get(), 2, static_cast<cl_uint>(stride));
            events.push_back(enqueue(queue_.get(), pairs_.get(), size / 2, nullptr));
        }
        set_arg(tiles_.get(), 1, static_cast<cl_uint>(width));
        events.push_back(enqueue(queue_.get(), tiles_.get(), tile_work_items, &lanes));
    }

    check(clEnqueueReadBuffer(queue_.get(),
                              buffer_.get(),
                              CL_TRUE,
                              0,
                              output.size_bytes(),
                              output.data(),
                              0,
                              nullptr,
                              nullptr),
          "clEnqueueReadBuffer");
    const auto elapsed = std::chrono::steady_clock::now() - start;
    cl_ulong kernel_ns = 0;
    for (const auto& event : events) {
        kernel_ns += duration(event.get());
    }
    return {static_cast<double>(kernel_ns) / 1e6,
            std::chrono::duration<double, std::milli>(elapsed).count()};
}

}
