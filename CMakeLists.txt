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

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options(-O3 -fno-exceptions -fno-rtti -Wall -Wextra
                    -march=armv8.2-a+dotprod+fp16+fp16fml+i8mm+bf16)
add_link_options(-static-libstdc++)

add_library(g4_engine STATIC src/attention.cpp src/chat_engine.cpp src/chat_format.cpp src/drafter.cpp src/embedding_rows.cpp src/gemma4.cpp
            src/gguf_file.cpp src/gpu.cpp src/gpu_layers.cpp src/kernels.cpp src/output_shortlist.cpp src/sampler.cpp
            src/stored_starts.cpp src/tokenizer.cpp)

add_executable(g4_run src/g4_run.cpp)
target_link_libraries(g4_run PRIVATE g4_engine)

add_executable(g4_chat src/g4_chat.cpp)
target_link_libraries(g4_chat PRIVATE g4_engine)

set_source_files_properties(src/gpu.cpp PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)

add_executable(g4_calls bench/g4_calls.cpp)
target_include_directories(g4_calls PRIVATE src)
target_link_libraries(g4_calls PRIVATE g4_engine)

add_library(g4_android SHARED android/g4/src/main/cpp/g4_android.cpp)
target_include_directories(g4_android PRIVATE src)
target_link_libraries(g4_android PRIVATE g4_engine)

add_executable(kernel_speed bench/kernel_speed.cpp src/kernels.cpp)

add_executable(memory_bandwidth bench/memory_bandwidth.cpp)

add_executable(gpu_kernel_speed bench/gpu_kernel_speed.cpp)
target_link_libraries(gpu_kernel_speed PRIVATE vulkan)
find_program(GLSLC glslc HINTS ${ANDROID_NDK}/shader-tools/${ANDROID_HOST_TAG} REQUIRED NO_CMAKE_FIND_ROOT_PATH)
foreach(rows 1 2 4 8)
    foreach(tokens 1 2 4 8 16)
        set(compiled ${CMAKE_BINARY_DIR}/shaders/q4_r${rows}_t${tokens}.spv)
        add_custom_command(OUTPUT ${compiled}
            COMMAND ${GLSLC} --target-env=vulkan1.3 -O -DROWS=${rows} -DTOKENS=${tokens}
                    ${CMAKE_SOURCE_DIR}/bench/multiply_q4.comp -o ${compiled}
            DEPENDS bench/multiply_q4.comp)
        list(APPEND compiled_shaders ${compiled})
    endforeach()
endforeach()
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/shaders)
add_custom_target(shaders ALL DEPENDS ${compiled_shaders})

set(shader_code ${CMAKE_BINARY_DIR}/shader_code)
file(MAKE_DIRECTORY ${shader_code})
file(GLOB shader_parts ${CMAKE_SOURCE_DIR}/shaders/*.glsl)
function(embed_shader source name)
    add_custom_command(OUTPUT ${shader_code}/${name}.inc
        COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=num ${ARGN} ${CMAKE_SOURCE_DIR}/shaders/${source}.comp
                -o ${shader_code}/${name}.inc
        DEPENDS shaders/${source}.comp ${shader_parts})
    target_sources(g4_engine PRIVATE ${shader_code}/${name}.inc)
endfunction()
foreach(tokens 2 4 6 8)
    embed_shader(multiply multiply_${tokens} -DTOKENS=${tokens})
    embed_shader(estimate_outputs estimate_outputs_${tokens} -DTOKENS=${tokens})
    foreach(parts 4 16)
        embed_shader(multiply multiply_${tokens}_in_${parts} -DTOKENS=${tokens} -DCOLUMN_PARTS=${parts})
    endforeach()
endforeach()
find_program(GLSLANG glslang REQUIRED NO_CMAKE_FIND_ROOT_PATH DOC "glslang 14 or newer, for cooperative matrices")
function(embed_matrix_shader source name)
    add_custom_command(OUTPUT ${shader_code}/${name}.inc
        COMMAND ${GLSLANG} --quiet -V --target-env vulkan1.3 -Os -x ${ARGN} ${CMAKE_SOURCE_DIR}/shaders/${source}.comp
                -o ${shader_code}/${name}.inc
        DEPENDS shaders/${source}.comp ${shader_parts})
    target_sources(g4_engine PRIVATE ${shader_code}/${name}.inc)
endfunction()
foreach(parts 2 4)
    embed_matrix_shader(multiply_prompt multiply_prompt_${parts} -DTOKEN_PARTS=${parts})
endforeach()
embed_matrix_shader(show_matrix_places show_matrix_places)
embed_shader(add_to_stream add_to_stream_prompt -DFOR_PROMPT)
embed_shader(quantize quantize_prompt -DFOR_PROMPT)
foreach(shader add_to_stream quantize prepare_heads score_positions softmax mix_values slice_hidden)
    embed_shader(${shader} ${shader})
endforeach()
target_include_directories(g4_engine PRIVATE ${shader_code})
target_link_libraries(g4_engine PUBLIC vulkan)

set(LITERT_LM_LIBRARY "" CACHE FILEPATH "libLiteRtLm.so pulled from the device")
if(LITERT_LM_LIBRARY)
    add_executable(litertlm_baseline bench/litertlm_baseline.cpp)
    target_include_directories(litertlm_baseline PRIVATE third_party/litert_lm)
    target_link_libraries(litertlm_baseline PRIVATE ${LITERT_LM_LIBRARY})
    add_executable(litertlm_calls bench/litertlm_calls.cpp)
    target_include_directories(litertlm_calls PRIVATE third_party/litert_lm)
    target_link_libraries(litertlm_calls PRIVATE ${LITERT_LM_LIBRARY})
endif()
