cmake_minimum_required(VERSION 3.22)
project(PocketRT VERSION 0.3.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(POCKETRT_SLIM "Strip unused architectures & apply per-target -Oz/-O3 size budget" ON)
option(POCKETRT_BUILD_SHARED "Build shared library (libpocketrt.so / .dylib) instead of static" OFF)
option(POCKETRT_BUILD_TESTS "Build PocketRT numerical oracle & benchmark suites" ON)
option(POCKETRT_BUILD_ANDROID_JNI "Build Android JNI bridge into libpocketrt_jni.so" OFF)
option(POCKETRT_BUILD_ANDROID_CLI_TESTS "Build standalone CLI oracle & bench binaries on Android" OFF)
option(POCKETRT_BUILD_QNN_PLUGIN "Build optional 16KB-aligned Qualcomm QNN HTP dynamic operator module (libpocketrt_qnn)" OFF)

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
endif()

# ── Per-Directory Mixed Optimization (-Oz on glue/runtime, -O3 on compute kernels) ──
set(POCKETRT_CORE_SOURCES
    core/runtime/gguf_loader.cpp
    core/runtime/gguf_arch_loader.cpp
    core/runtime/memory_budget.cpp
    core/runtime/tokenizer.cpp
    core/runtime/vision_encoders.cpp
    core/runtime/model_runtime.cpp
    core/runtime/session_generate.cpp
    core/runtime/session_multimodal.cpp
    core/runtime/forward_qwen4.cpp
    core/runtime/session_kvsnap.cpp
    core/runtime/c_api.cpp
    core/structured/json_schema_fsm.cpp
    core/vision/image_pipeline.cpp
)

set(POCKETRT_KERNEL_SOURCES
    backends/kleidiai_cpu/cpu_ref_backend.cpp
    backends/kleidiai_cpu/kleidiai_cpu_backend.cpp
    backends/kleidiai_cpu/kleidiai_cpu_dotprod.cpp
    backends/kleidiai_cpu/kleidiai_cpu_bf16.cpp
    backends/vulkan/vulkan_backend.cpp
    backends/qnn_plugin/qnn_htp_plugin.cpp
)

if(APPLE)
    list(APPEND POCKETRT_KERNEL_SOURCES
        backends/metal/metal_backend.mm
        backends/coreml_ane/coreml_ane_accel.mm
    )
endif()

add_library(pocketrt_objs OBJECT ${POCKETRT_CORE_SOURCES} ${POCKETRT_KERNEL_SOURCES})

if(POCKETRT_BUILD_SHARED)
    add_library(pocketrt SHARED $<TARGET_OBJECTS:pocketrt_objs>)
else()
    add_library(pocketrt STATIC $<TARGET_OBJECTS:pocketrt_objs>)
endif()

target_include_directories(pocketrt_objs
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/internal
)

target_include_directories(pocketrt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/internal
)

if(POCKETRT_SLIM)
    target_compile_definitions(pocketrt_objs PRIVATE POCKETRT_SLIM=1)
    set_source_files_properties(${POCKETRT_CORE_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-Oz;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
    )
    set_source_files_properties(${POCKETRT_KERNEL_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-O3;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
    )
    if((ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a") OR
       (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64"))
        # Runtime-dispatched via AT_HWCAP (Android/Linux) or sysctl FEAT_DotProd (Apple) -> safe on ARMv8.0 / A11-A12!
        set_source_files_properties(backends/kleidiai_cpu/kleidiai_cpu_dotprod.cpp PROPERTIES
            COMPILE_OPTIONS "-O3;-march=armv8.2-a+dotprod;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
        )
        if(NOT APPLE)
            set_source_files_properties(backends/kleidiai_cpu/kleidiai_cpu_bf16.cpp PROPERTIES
                COMPILE_OPTIONS "-O3;-march=armv8.6-a+bf16+fp16;-ffunction-sections;-fdata-sections;-fvisibility=hidden"
            )
        endif()
    endif()
else()
    if((ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a") OR
       (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64"))
        set_source_files_properties(backends/kleidiai_cpu/kleidiai_cpu_dotprod.cpp PROPERTIES
            COMPILE_OPTIONS "-O3;-march=armv8.2-a+dotprod"
        )
        if(NOT APPLE)
            set_source_files_properties(backends/kleidiai_cpu/kleidiai_cpu_bf16.cpp PROPERTIES
                COMPILE_OPTIONS "-O3;-march=armv8.6-a+bf16+fp16"
            )
        endif()
    endif()
endif()

if(APPLE)
    set_source_files_properties(
        backends/metal/metal_backend.mm
        backends/coreml_ane/coreml_ane_accel.mm
        PROPERTIES COMPILE_OPTIONS "-O3;-fobjc-arc;-fvisibility=hidden"
    )
    target_link_libraries(pocketrt PUBLIC
        z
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
        target_link_options(pocketrt_jni PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
    endif()
endif()

if(POCKETRT_BUILD_QNN_PLUGIN)
    add_library(pocketrt_qnn SHARED tools/qnn_htp_plugin/pocketrt_qnn_htp_wrapper.cpp)
    target_include_directories(pocketrt_qnn PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/core/internal
    )
    target_compile_options(pocketrt_qnn PRIVATE -O3 -ffunction-sections -fdata-sections -fvisibility=hidden)
    if(ANDROID)
        target_link_libraries(pocketrt_qnn PRIVATE dl log)
        target_link_options(pocketrt_qnn PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
    else()
        target_link_libraries(pocketrt_qnn PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

if((POCKETRT_BUILD_TESTS AND NOT IOS AND NOT ANDROID) OR (ANDROID AND POCKETRT_BUILD_ANDROID_CLI_TESTS))
    if(NOT ANDROID)
        enable_testing()
    endif()
    set(_PRT_TEST_OBJS "")
    set(_PRT_TEST_LIBS pocketrt)
    if(POCKETRT_BUILD_SHARED)
        set(_PRT_TEST_OBJS $<TARGET_OBJECTS:pocketrt_objs>)
        get_target_property(_PRT_TEST_LIBS pocketrt INTERFACE_LINK_LIBRARIES)
    endif()

    add_executable(test_oracle_and_runtime tests/oracle/test_oracle_and_runtime.cpp ${_PRT_TEST_OBJS})
    target_include_directories(test_oracle_and_runtime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    )
    target_link_libraries(test_oracle_and_runtime PRIVATE ${_PRT_TEST_LIBS})
    if(ANDROID)
        target_link_options(test_oracle_and_runtime PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
    else()
        set_target_properties(test_oracle_and_runtime PROPERTIES ENABLE_EXPORTS ON)
        add_test(NAME PocketRTOracleAndRuntime COMMAND test_oracle_and_runtime)
    endif()

    add_executable(bench_roofline tests/bench/bench_roofline.cpp ${_PRT_TEST_OBJS})
    target_include_directories(bench_roofline PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    )
    target_link_libraries(bench_roofline PRIVATE ${_PRT_TEST_LIBS})
    if(ANDROID)
        target_link_options(bench_roofline PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
    endif()

    add_executable(bench_sustained_thermal tools/bench_sustained_thermal.cpp ${_PRT_TEST_OBJS})
    target_include_directories(bench_sustained_thermal PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
    )
    target_link_libraries(bench_sustained_thermal PRIVATE ${_PRT_TEST_LIBS})
    if(APPLE AND NOT IOS)
        target_link_libraries(bench_sustained_thermal PRIVATE "-framework IOKit")
    elseif(ANDROID)
        target_link_options(bench_sustained_thermal PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
    endif()
endif()
