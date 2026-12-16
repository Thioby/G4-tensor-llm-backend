cmake_minimum_required(VERSION 3.22)
project(p10a_llm_engine LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(P10A_ENABLE_SVE2 "Enable ARMv9.2 SVE2 instructions (verify /proc/cpuinfo on Pixel 10a)" OFF)
option(P10A_ENABLE_VULKAN "Build Vulkan 1.3 compute backend for Mali-G715" OFF)

# Common bare-metal flags
add_compile_options(
    -O3
    -fno-exceptions
    -fno-rtti
    -fvisibility=hidden
    -Wall
    -Wextra
    -Wno-unused-parameter
)

if(ANDROID)
    # Tensor G4: ARMv9.2-A with dotprod, i8mm, fp16. NEVER enable +sme (causes SIGILL on G4).
    if(P10A_ENABLE_SVE2)
        add_compile_options(-march=armv9.2-a+dotprod+i8mm+fp16+sve+sve2)
        add_compile_definitions(P10A_HAS_SVE2=1)
    else()
        add_compile_options(-march=armv8.2-a+dotprod+fp16+i8mm)
    endif()
    add_compile_definitions(P10A_ANDROID=1)

    # Mandatory 16 KB page alignment for Android 15+ Pixel devices
    add_link_options(-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
else()
    # Host build (macOS Apple Silicon / Linux) for quick unit testing
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        add_compile_options(-mcpu=native)
    endif()
endif()

add_library(p10a_core STATIC
    src/topology.cpp
    src/memory.cpp
    src/kernels_cpu.cpp
    src/model.cpp
)

target_include_directories(p10a_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(ANDROID)
    target_link_libraries(p10a_core PUBLIC log)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(p10a_core PUBLIC Threads::Threads)
endif()

# Stage 1: Hardware Calibration & Speed-of-Light Benchmark
add_executable(p10a_calib src/bench_calibration.cpp)
target_link_libraries(p10a_calib PRIVATE p10a_core)

# Parity & Correctness Unit Tests
add_executable(p10a_test src/test_parity.cpp)
target_link_libraries(p10a_test PRIVATE p10a_core)
