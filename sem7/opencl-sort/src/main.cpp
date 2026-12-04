#include "bitonic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

struct Options {
    std::string_view command;
    std::string_view input_case = "all";
    std::vector<std::size_t> sizes{1024, 8192, 65536, 524288, 1048576, 4194304};
    std::size_t repeats = 5;
    std::size_t warmups = 1;
    bool use_cpu = false;
    bool csv = false;
};

std::size_t parse_number(std::string_view text, std::size_t minimum, std::size_t maximum) {
    std::size_t value = 0;
    const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (status != std::errc{} || end != text.data() + text.size() || value < minimum ||
        value > maximum) {
        throw std::invalid_argument("Invalid numeric option: " + std::string(text));
    }
    return value;
}

std::vector<std::size_t> parse_sizes(std::string_view text) {
    std::vector<std::size_t> sizes;
    while (true) {
        const auto separator = text.find(',');
        sizes.push_back(parse_number(text.substr(0, separator), 2, bitonic::max_values));
        if (separator == std::string_view::npos) {
            return sizes;
        }
        text.remove_prefix(separator + 1);
    }
}

Options parse(int argc, char** argv) {
    constexpr auto max_count = std::numeric_limits<std::size_t>::max();
    Options options;
    options.command = argc < 2 ? "help" : argv[1];
    if (options.command == "--help" || options.command == "help") {
        options.command = "help";
        return options;
    }
    if (options.command != "check" && options.command != "bench") {
        throw std::invalid_argument("Expected check or bench");
    }
    for (int i = 2; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--cpu") {
            options.use_cpu = true;
            continue;
        }
        if (options.command != "bench") {
            throw std::invalid_argument("Unknown check option: " + std::string(key));
        }
        if (key == "--csv") {
            options.csv = true;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument("Missing value for " + std::string(key));
        }
        const std::string_view value = argv[i];
        if (key == "--sizes") {
            options.sizes = parse_sizes(value);
        } else if (key == "--input") {
            if (value != "all" && value != "sorted" && value != "random" && value != "reverse") {
                throw std::invalid_argument("Expected --input all, sorted, random or reverse");
            }
            options.input_case = value;
        } else if (key == "--repeats") {
            options.repeats = parse_number(value, 1, max_count);
        } else if (key == "--warmups") {
            options.warmups = parse_number(value, 0, max_count);
        } else {
            throw std::invalid_argument("Unknown bench option: " + std::string(key));
        }
    }
    return options;
}

void verify(std::span<const std::uint32_t> actual,
            std::span<const std::uint32_t> expected,
            std::string_view input_case) {
    const auto [found, reference] = std::ranges::mismatch(actual, expected);
    if (found != actual.end()) {
        throw std::runtime_error(std::string(input_case) + " n=" + std::to_string(actual.size()) +
                                 " index=" + std::to_string(found - actual.begin()) + " expected=" +
                                 std::to_string(*reference) + " actual=" + std::to_string(*found));
    }
}

void check(bitonic::Sort& sort) {
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    constexpr std::array sizes{0,   1,   2,   3,   7,   31,  32,  33,   127,  128,
                               129, 255, 256, 257, 511, 512, 513, 1000, 4097, 65537};
    std::mt19937 random(42);
    for (const auto size : sizes) {
        std::vector<std::uint32_t> input(size);
        for (auto& key : input) {
            key = random() % 17;
        }
        if (size > 0) {
            input.front() = max;
        }
        if (size > 1) {
            input.back() = max;
        }
        auto expected = input;
        std::ranges::sort(expected);
        std::vector<std::uint32_t> actual(size);
        sort.prepare(input.size());
        sort.run(input, actual);
        verify(actual, expected, "mixed keys");
    }

    const std::vector<std::uint32_t> equal(1003, max);
    std::vector<std::uint32_t> actual(equal.size());
    sort.prepare(equal.size());
    sort.run(equal, actual);
    verify(actual, equal, "equal keys");
    std::cout << "PASS (" << sizes.size() + 1 << " arrays)\n";
}

double median(std::vector<double>& values) {
    std::ranges::sort(values);
    const auto middle = values.size() / 2;
    return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle];
}

double time_cpu_sort(std::span<const std::uint32_t> input, std::span<std::uint32_t> output) {
    std::ranges::copy(input, output.begin());
    const auto start = std::chrono::steady_clock::now();
    std::ranges::sort(output);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

void benchmark_case(bitonic::Sort& sort,
                    const Options& options,
                    std::string_view input_case,
                    std::span<const std::uint32_t> input,
                    std::span<const std::uint32_t> expected,
                    std::span<std::uint32_t> output) {
    for (std::size_t i = 0; i < options.warmups; ++i) {
        sort.run(input, output);
        verify(output, expected, input_case);
    }
    std::vector<double> kernel_times;
    std::vector<double> total_times;
    kernel_times.reserve(options.repeats);
    total_times.reserve(options.repeats);
    for (std::size_t i = 0; i < options.repeats; ++i) {
        const auto timing = sort.run(input, output);
        verify(output, expected, input_case);
        kernel_times.push_back(timing.kernel_ms);
        total_times.push_back(timing.total_ms);
    }
    for (std::size_t i = 0; i < options.warmups; ++i) {
        time_cpu_sort(input, output);
    }
    std::vector<double> cpu_times;
    cpu_times.reserve(options.repeats);
    for (std::size_t i = 0; i < options.repeats; ++i) {
        cpu_times.push_back(time_cpu_sort(input, output));
    }
    verify(output, expected, "CPU baseline");

    const auto padded = std::bit_ceil(input.size());
    const auto levels = std::bit_width(padded) - 1;
    const auto stages = levels * (levels + 1) / 2;
    const auto pairs = static_cast<std::uint64_t>(padded / 2) * stages;
    const auto kernel = median(kernel_times);
    const auto total = median(total_times);
    const auto cpu = median(cpu_times);
    if (options.csv) {
        std::cout << input.size() << ',' << padded << ',' << input_case << ',' << pairs << ','
                  << kernel << ',' << total << ',' << cpu << '\n';
    } else {
        std::cout << "n=" << input.size() << " padded=" << padded << " input=" << input_case
                  << " pairs=" << pairs << " kernel_ms=" << kernel << " total_ms=" << total
                  << " cpu_ms=" << cpu << '\n';
    }
}

void benchmark(bitonic::Sort& sort, const Options& options) {
    std::mt19937 random(42);
    std::cout << std::fixed << std::setprecision(6);
    if (options.csv) {
        std::cout << "n,padded,input,pairs,kernel_ms,total_ms,cpu_ms\n";
    }
    for (const auto size : options.sizes) {
        sort.prepare(size);
        std::vector<std::uint32_t> input(size);
        std::vector<std::uint32_t> output(size);
        for (auto& key : input) {
            key = random();
        }
        auto expected = input;
        std::ranges::sort(expected);
        if (options.input_case == "all" || options.input_case == "sorted") {
            benchmark_case(sort, options, "sorted", expected, expected, output);
        }
        if (options.input_case == "all" || options.input_case == "random") {
            benchmark_case(sort, options, "random", input, expected, output);
        }
        if (options.input_case == "all" || options.input_case == "reverse") {
            std::ranges::reverse_copy(expected, input.begin());
            benchmark_case(sort, options, "reverse", input, expected, output);
        }
    }
}

}

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (options.command == "help") {
            std::cout << "opencl_sort check [--cpu]\n"
                      << "opencl_sort bench [--sizes N,N,...] [--input all|sorted|random|reverse]"
                         " [--repeats N] [--warmups N] [--csv] [--cpu]\n";
            return 0;
        }
        bitonic::Sort sort(options.use_cpu);
        auto& report = options.csv ? std::cerr : std::cout;
        report << "OpenCL " << (options.use_cpu ? "CPU" : "GPU") << ' ' << sort.device_name()
               << " tile=" << sort.tile_limit() << '\n';
        if (options.command == "check") {
            check(sort);
        } else {
            benchmark(sort, options);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
