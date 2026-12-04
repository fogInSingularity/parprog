#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void check(cl_int status, std::string_view call) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(call) + " returned " + std::to_string(status));
    }
}

template <typename T> T value(cl_device_id device, cl_device_info property) {
    T result{};
    check(clGetDeviceInfo(device, property, sizeof(result), &result, nullptr), "clGetDeviceInfo");
    return result;
}

std::string string_value(cl_device_id device, cl_device_info property) {
    std::size_t size = 0;
    check(clGetDeviceInfo(device, property, 0, nullptr, &size), "clGetDeviceInfo");
    std::string result(size, '\0');
    check(clGetDeviceInfo(device, property, size, result.data(), nullptr), "clGetDeviceInfo");
    result.pop_back();
    return result;
}

template <typename T>
void print(std::string_view name, const T& result, std::string_view explanation) {
    std::cout << name << " = " << result << '\n' << "  " << explanation << '\n';
}

void print_device(cl_device_id device) {
    print("CL_DEVICE_NAME", string_value(device, CL_DEVICE_NAME), "Название устройства.");
    print("CL_DEVICE_VENDOR", string_value(device, CL_DEVICE_VENDOR), "Производитель устройства.");

    std::string_view type = "unknown";
    switch (value<cl_device_type>(device, CL_DEVICE_TYPE)) {
    case CL_DEVICE_TYPE_CPU:
        type = "CPU";
        break;
    case CL_DEVICE_TYPE_GPU:
        type = "GPU";
        break;
    case CL_DEVICE_TYPE_ACCELERATOR:
        type = "accelerator";
        break;
    case CL_DEVICE_TYPE_CUSTOM:
        type = "custom";
        break;
    }
    print("CL_DEVICE_TYPE", type, "Тип устройства: CPU, GPU или другой ускоритель.");

    print("CL_DEVICE_VERSION",
          string_value(device, CL_DEVICE_VERSION),
          "Версия OpenCL, которую поддерживает устройство.");
    print("CL_DRIVER_VERSION",
          string_value(device, CL_DRIVER_VERSION),
          "Версия установленного драйвера OpenCL.");
    print("CL_DEVICE_OPENCL_C_VERSION",
          string_value(device, CL_DEVICE_OPENCL_C_VERSION),
          "Версия OpenCL C, которую сообщает компилятор устройства.");
    print("CL_DEVICE_MAX_COMPUTE_UNITS",
          value<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS),
          "Количество вычислительных блоков. Каждая рабочая группа выполняется на одном блоке.");
    print("CL_DEVICE_MAX_CLOCK_FREQUENCY",
          value<cl_uint>(device, CL_DEVICE_MAX_CLOCK_FREQUENCY),
          "Максимальная частота, которую сообщает драйвер, в МГц.");
    print("CL_DEVICE_GLOBAL_MEM_SIZE",
          value<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE),
          "Объём глобальной памяти устройства в байтах, доступной всем рабочим группам.");
    print(
        "CL_DEVICE_LOCAL_MEM_SIZE",
        value<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE),
        "Объём локальной памяти в байтах, которую могут совместно использовать work-items группы.");
    print("CL_DEVICE_MAX_MEM_ALLOC_SIZE",
          value<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE),
          "Максимальный размер одного объекта памяти в байтах.");
    print("CL_DEVICE_MAX_WORK_GROUP_SIZE",
          value<std::size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE),
          "Максимальное число work-items в одной группе. Для отдельного ядра предел может быть "
          "ниже.");
    const auto dimensions = value<cl_uint>(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS);
    print("CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS",
          dimensions,
          "Максимальная размерность индексов work-items.");

    std::vector<std::size_t> sizes(dimensions);
    check(clGetDeviceInfo(device,
                          CL_DEVICE_MAX_WORK_ITEM_SIZES,
                          sizes.size() * sizeof(std::size_t),
                          sizes.data(),
                          nullptr),
          "clGetDeviceInfo");
    std::cout << "CL_DEVICE_MAX_WORK_ITEM_SIZES = ";
    std::string_view separator;
    for (const auto size : sizes) {
        std::cout << separator << size;
        separator = " x ";
    }
    std::cout << "\n  Предел локального размера группы отдельно по каждой оси.\n";

    print("CL_DEVICE_ADDRESS_BITS",
          value<cl_uint>(device, CL_DEVICE_ADDRESS_BITS),
          "Разрядность адресов на устройстве.");
    print("CL_DEVICE_HOST_UNIFIED_MEMORY",
          value<cl_bool>(device, CL_DEVICE_HOST_UNIFIED_MEMORY) != 0,
          "Единая память у хоста и устройства.");
    print("CL_DEVICE_PROFILING_TIMER_RESOLUTION",
          value<std::size_t>(device, CL_DEVICE_PROFILING_TIMER_RESOLUTION),
          "Шаг таймера профилирования OpenCL-событий в наносекундах.");
}

}

int main() {
    try {
        cl_uint platform_count = 0;
        const auto status = clGetPlatformIDs(0, nullptr, &platform_count);
        if (status == CL_PLATFORM_NOT_FOUND_KHR || (status == CL_SUCCESS && platform_count == 0)) {
            throw std::runtime_error("Платформы OpenCL не найдены.");
        }
        check(status, "clGetPlatformIDs");
        std::vector<cl_platform_id> platforms(platform_count);
        check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

        std::cout << std::boolalpha;
        std::size_t printed = 0;
        for (const auto platform : platforms) {
            cl_uint count = 0;
            const auto result = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &count);
            if (result == CL_DEVICE_NOT_FOUND) {
                continue;
            }
            check(result, "clGetDeviceIDs");
            if (count == 0) {
                continue;
            }
            std::vector<cl_device_id> devices(count);
            check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, devices.data(), nullptr),
                  "clGetDeviceIDs");
            for (const auto device : devices) {
                if (value<cl_bool>(device, CL_DEVICE_AVAILABLE) == CL_TRUE) {
                    std::cout << "\nУстройство " << ++printed << '\n';
                    print_device(device);
                }
            }
        }
        if (printed == 0) {
            throw std::runtime_error("Доступные OpenCL-устройства не найдены.");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
