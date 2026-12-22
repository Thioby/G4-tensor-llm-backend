cmake_minimum_required(VERSION 3.22)
project(g4_tensor_llm_backend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT ANDROID)
    message(FATAL_ERROR "Kernels need i8mm and bf16; build with the Android toolchain")
endif()

add_compile_options(-O3 -fno-exceptions -fno-rtti -Wall -Wextra
                    -march=armv8.2-a+dotprod+fp16+fp16fml+i8mm+bf16)
add_link_options(-static-libstdc++)

add_executable(g4_run src/g4_run.cpp src/attention.cpp src/drafter.cpp src/embedding_rows.cpp src/gemma4.cpp src/gguf_file.cpp src/kernels.cpp
               src/output_shortlist.cpp)

add_executable(kernel_speed bench/kernel_speed.cpp src/kernels.cpp)

add_executable(memory_bandwidth bench/memory_bandwidth.cpp)

set(LITERT_LM_LIBRARY "" CACHE FILEPATH "libLiteRtLm.so pulled from the device")
if(LITERT_LM_LIBRARY)
    add_executable(litertlm_baseline bench/litertlm_baseline.cpp)
    target_include_directories(litertlm_baseline PRIVATE third_party/litert_lm)
    target_link_libraries(litertlm_baseline PRIVATE ${LITERT_LM_LIBRARY})
endif()
