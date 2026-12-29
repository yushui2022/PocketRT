cmake_minimum_required(VERSION 3.22)
project(PocketRT VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(POCKETRT_SLIM "Strip unused architectures & apply per-target -Oz/-O3 size budget" ON)
option(POCKETRT_BUILD_SHARED "Build shared library (libpocketrt.so / .dylib) instead of static" OFF)
option(POCKETRT_BUILD_TESTS "Build PocketRT numerical oracle & benchmark suites" ON)
option(POCKETRT_BUILD_ANDROID_JNI "Build Android JNI bridge into libpocketrt_jni.so" OFF)

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
endif()

# ── Per-Directory Mixed Optimization (-Oz on glue/runtime, -O3 on compute kernels) ──
set(POCKETRT_CORE_SOURCES
    core/runtime/gguf_loader.cpp
    core/runtime/memory_budget.cpp
    core/runtime/tokenizer.cpp
    core/runtime/model_runtime.cpp
    core/structured/json_schema_fsm.cpp
    core/vision/image_pipeline.cpp
)

set(POCKETRT_KERNEL_SOURCES
    backends/kleidiai_cpu/cpu_ref_backend.cpp
    backends/kleidiai_cpu/kleidiai_cpu_backend.cpp
    backends/vulkan/vulkan_backend.cpp
    backends/qnn_plugin/qnn_htp_plugin.cpp
)

if(APPLE)
    list(APPEND POCKETRT_KERNEL_SOURCES
        backends/metal/metal_backend.mm
        backends/coreml_ane/coreml_ane_accel.mm
    )
endif()

if(POCKETRT_BUILD_SHARED)
    add_library(pocketrt SHARED ${POCKETRT_CORE_SOURCES} ${POCKETRT_KERNEL_SOURCES})
else()
    add_library(pocketrt STATIC ${POCKETRT_CORE_SOURCES} ${POCKETRT_KERNEL_SOURCES})
endif()

target_include_directories(pocketrt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/internal
)

if(POCKETRT_SLIM)
    target_compile_definitions(pocketrt PRIVATE POCKETRT_SLIM=1)
    set_source_files_properties(${POCKETRT_CORE_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-Oz;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
    )
    set_source_files_properties(${POCKETRT_KERNEL_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O3;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
    )
endif()

if(APPLE)
    set_source_files_properties(
        backends/metal/metal_backend.mm
        backends/coreml_ane/coreml_ane_accel.mm
        PROPERTIES COMPILE_OPTIONS "-O3;-fobjc-arc;-fvisibility=hidden"
    )
    target_link_libraries(pocketrt PUBLIC
        "-framework Foundation"
        "-framework Metal"
        "-framework CoreVideo"
        "-framework CoreML"
        "-framework Accelerate"
    )
elseif(ANDROID)
    target_link_libraries(pocketrt PUBLIC dl log android jnigraphics)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(pocketrt PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(POCKETRT_BUILD_ANDROID_JNI)
    add_library(pocketrt_jni SHARED sdk-android/src/main/cpp/pocket_rt_jni.cpp)
    target_link_libraries(pocketrt_jni PRIVATE pocketrt)
    if(ANDROID)
        target_link_libraries(pocketrt_jni PRIVATE log android jnigraphics)
    endif()
endif()

if(POCKETRT_BUILD_TESTS AND NOT IOS AND NOT ANDROID)
    enable_testing()
    add_executable(test_oracle_and_runtime tests/oracle/test_oracle_and_runtime.cpp)
    target_include_directories(test_oracle_and_runtime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    )
    target_link_libraries(test_oracle_and_runtime PRIVATE pocketrt)
    add_test(NAME PocketRTOracleAndRuntime COMMAND test_oracle_and_runtime)

    add_executable(bench_roofline tests/bench/bench_roofline.cpp)
    target_include_directories(bench_roofline PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    )
    target_link_libraries(bench_roofline PRIVATE pocketrt)
endif()
