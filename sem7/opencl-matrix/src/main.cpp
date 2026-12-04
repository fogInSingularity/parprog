#include "algorithms.hpp"
#include "matrix.hpp"
#include "opencl_matrix.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t repeats = 3;

struct Options {
    bool benchmark;
    bool use_cpu = false;
    std::vector<std::size_t> sizes;
    std::vector<std::size_t> thread_counts;
};

std::size_t positive_number(std::string_view text) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
        throw std::invalid_argument("Expected a positive integer: " + std::string(text));
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "check";
    if (command != "check" && command != "bench") {
        throw std::invalid_argument("Expected check or bench. See --help.");
    }
    Options options{command == "bench", false, {}, {}};
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--cpu") {
            options.use_cpu = true;
        } else if (options.benchmark && arg == "--threads" && i + 1 < argc) {
            options.thread_counts.push_back(positive_number(argv[++i]));
        } else if (options.benchmark && !arg.starts_with('-')) {
            options.sizes.push_back(positive_number(arg));
        } else {
            throw std::invalid_argument("Unexpected argument: " + std::string(arg));
        }
    }
    if (options.sizes.empty()) {
        options.sizes = {256, 512, 1024};
    }
    if (options.thread_counts.empty()) {
        options.thread_counts.push_back(std::max(1u, std::thread::hardware_concurrency()));
    }
    return options;
}

void validate(const matmul::Matrix& result, const std::vector<double>& expected) {
    const auto error = matmul::compare(result, expected);
    if (!error.passed) {
        std::cerr << "n=" << result.size() << " C[" << error.row << ',' << error.col
                  << "] expected=" << error.expected << " actual=" << error.actual
                  << " abs_error=" << error.absolute << " tolerance=" << error.allowed << '\n';
        throw std::runtime_error("Matrix validation failed");
    }
}

void check(clmatrix::Multiplier& multiplier) {
    constexpr std::array sizes{1u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 128u, 256u, 257u};
    for (const auto n : sizes) {
        multiplier.prepare(n);
        matmul::Matrix a(n);
        matmul::Matrix b(n);
        matmul::Matrix result(n);
        a.randomize(42, matmul::InputRange::signed_unit);
        b.randomize(43, matmul::InputRange::signed_unit);
        multiplier.run(a, b, result);
        validate(result, matmul::reference_product(a, b));
    }
    std::cout << "PASS (" << sizes.size() << " matrix sizes)\n";
}

double median(std::array<double, repeats> samples) {
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

double benchmark_cpu(const matmul::Matrix& a,
                     const matmul::Matrix& b,
                     matmul::Matrix& result,
                     std::size_t threads) {
    matmul::ThreadPool pool(threads);
    constexpr auto algorithm = matmul::Algorithm::combined_no_strassen;
    const matmul::Config config;
    matmul::multiply(algorithm, a, b, result, config, pool);
    std::array<double, repeats> samples{};
    for (auto& sample : samples) {
        const auto start = std::chrono::steady_clock::now();
        matmul::multiply(algorithm, a, b, result, config, pool);
        sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count();
    }
    return median(samples);
}

void benchmark(clmatrix::Multiplier& multiplier, const Options& options) {
    std::cout << "n,cpu_threads,cpu_ms,opencl_kernel_ms,opencl_total_ms,speedup\n"
              << std::fixed << std::setprecision(6);
    for (const auto n : options.sizes) {
        multiplier.prepare(n);
        matmul::Matrix a(n);
        matmul::Matrix b(n);
        matmul::Matrix result(n);
        a.randomize(42);
        b.randomize(43);

        auto best_cpu_ms = std::numeric_limits<double>::infinity();
        std::size_t best_threads = 0;
        for (const auto threads : options.thread_counts) {
            const auto time = benchmark_cpu(a, b, result, threads);
            if (time < best_cpu_ms) {
                best_cpu_ms = time;
                best_threads = threads;
            }
        }
        const float* cpu_data = result.view().data;
        const std::vector<double> expected(cpu_data, cpu_data + n * n);
        multiplier.run(a, b, result);
        validate(result, expected);
        std::array<double, repeats> kernels{};
        std::array<double, repeats> totals{};
        for (std::size_t i = 0; i < repeats; ++i) {
            const auto timing = multiplier.run(a, b, result);
            validate(result, expected);
            kernels[i] = timing.kernel_ms;
            totals[i] = timing.total_ms;
        }
        const auto total_ms = median(totals);
        std::cout << n << ',' << best_threads << ',' << best_cpu_ms << ',' << median(kernels) << ','
                  << total_ms << ',' << best_cpu_ms / total_ms << std::endl;
    }
}

}

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "--help") {
            std::cout << "opencl_matrix check [--cpu]\n"
                      << "opencl_matrix bench [N ...] [--threads N ...] [--cpu]\n"
                      << "The benchmark uses lab 1 combined-no-strassen as the CPU baseline.\n"
                      << "Repeat --threads to compare counts and use the fastest for each size.\n";
            return 0;
        }

        const auto options = parse_options(argc, argv);
        clmatrix::Multiplier multiplier(options.use_cpu);
        std::cerr << "OpenCL " << (options.use_cpu ? "CPU " : "GPU ") << multiplier.device_name()
                  << '\n';
        if (options.benchmark) {
            benchmark(multiplier, options);
        } else {
            check(multiplier);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
