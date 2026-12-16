cmake_minimum_required(VERSION 3.22)
project(g4_tensor_llm_backend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -fno-exceptions -fno-rtti -Wall -Wextra)
if(ANDROID)
    add_compile_options(-march=armv8.2-a+dotprod+fp16+i8mm)
    add_link_options(-static-libstdc++)
endif()

add_executable(g4_run src/g4_run.cpp src/gemma4.cpp src/gguf_file.cpp src/kernels.cpp
               src/output_shortlist.cpp)
if(NOT ANDROID)
    find_package(Threads REQUIRED)
    target_link_libraries(g4_run PRIVATE Threads::Threads)
endif()

add_executable(kernel_speed bench/kernel_speed.cpp src/kernels.cpp)

if(ANDROID)
    add_executable(memory_bandwidth bench/memory_bandwidth.cpp)
endif()

set(LITERT_LM_LIBRARY "" CACHE FILEPATH "libLiteRtLm.so pulled from the device")
if(LITERT_LM_LIBRARY)
    add_executable(litertlm_baseline bench/litertlm_baseline.cpp)
    target_include_directories(litertlm_baseline PRIVATE third_party/litert_lm)
    target_link_libraries(litertlm_baseline PRIVATE ${LITERT_LM_LIBRARY})
endif()
