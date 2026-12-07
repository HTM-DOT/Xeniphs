cmake_minimum_required(VERSION 3.24)
project(Xeniphs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive- /EHsc /utf-8)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
endif()

find_program(DXC_EXECUTABLE
    NAMES dxc
    HINTS "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
    REQUIRED
)

set(XENIPHS_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${XENIPHS_SHADER_OUT_DIR}")

set(XENIPHS_SHADERS
    preclean
    cnn_2x
    downscale_cas
    artcnn_merge
    pre_aa_mask
    detail_luma_1x
    upscale_easu
    sharpen_rcas
    flow_downsample
    optical_flow_coarse
    flow_median
    scene_cut_reduce
    temporal_stabilize
    cursor_composite
    fsrcnnx/fsrcnnx_p0
    fsrcnnx/fsrcnnx_p1
    fsrcnnx/fsrcnnx_p2
    fsrcnnx/fsrcnnx_p3
    fsrcnnx/fsrcnnx_p4
    fsrcnnx/fsrcnnx_p5
    fsrcnnx/fsrcnnx_p6
    artcnn/artcnn_real_p0
    artcnn/artcnn_real_p1
    artcnn/artcnn_real_p2
    artcnn/artcnn_real_p3
    artcnn/artcnn_real_p4
    artcnn/artcnn_real_p5
    artcnn/artcnn_real_p6
    artcnn/artcnn_styl_p0
    artcnn/artcnn_styl_p1
    artcnn/artcnn_styl_p2
    artcnn/artcnn_styl_p3
    artcnn/artcnn_styl_p4
    artcnn/artcnn_styl_p5
    artcnn/artcnn_styl_p6
)

set(XENIPHS_COMPILED_SHADERS)
foreach(SHADER_NAME ${XENIPHS_SHADERS})
    get_filename_component(SHADER_BASE "${SHADER_NAME}" NAME)
    set(HLSL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME}.hlsl")
    set(CSO_OUT "${XENIPHS_SHADER_OUT_DIR}/${SHADER_BASE}.cso")
    add_custom_command(
        OUTPUT "${CSO_OUT}"
        COMMAND "${DXC_EXECUTABLE}" -T cs_6_2 -E main -enable-16bit-types -O3 -Fo "${CSO_OUT}" "${HLSL_SRC}"
        DEPENDS "${HLSL_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hybrid_common.hlsli"
        COMMENT "Compiling SM 6.2 FP16 shader ${SHADER_NAME}.hlsl"
        VERBATIM
    )
    list(APPEND XENIPHS_COMPILED_SHADERS "${CSO_OUT}")
endforeach()
add_custom_target(xeniphs_shaders ALL DEPENDS ${XENIPHS_COMPILED_SHADERS})

add_library(xeniphs_core STATIC
    src/core/config.cpp
    src/gpu/adapter_selector.cpp
    src/gpu/d3d12_context.cpp
    src/pipeline/weight_loader.cpp
    src/pipeline/upscale_pipeline.cpp
    src/pipeline/hybrid_stages.cpp
    src/capture/wgc_capture.cpp
    src/overlay/overlay_window.cpp
    src/overlay/cursor_overlay.cpp
    src/app/hotkey_tray.cpp
    src/app/main_window.cpp
)
add_dependencies(xeniphs_core xeniphs_shaders)
target_include_directories(xeniphs_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(xeniphs_core PUBLIC d3d12 d3d11 dxgi dxguid windowsapp dwmapi shell32 user32 comctl32 gdi32 magnification)

add_executable(xeniphs WIN32
    src/main.cpp
)
target_link_libraries(xeniphs PRIVATE xeniphs_core)
add_custom_command(TARGET xeniphs POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${XENIPHS_SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:xeniphs>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/assets/weights" "$<TARGET_FILE_DIR:xeniphs>/assets/weights"
    COMMENT "Copying compiled shaders and FP16 weights next to xeniphs.exe"
)

enable_testing()

add_executable(xeniphs_tests
    tests/test_main.cpp
    tests/test_config.cpp
    tests/test_gpu_d3d12.cpp
    tests/test_weights.cpp
    tests/test_upscale_pipeline.cpp
    tests/test_wgc_capture.cpp
    tests/test_overlay.cpp
    tests/test_hotkey_tray.cpp
    tests/test_main_window.cpp
    tests/test_frame_pacer.cpp
    tests/test_hybrid_stages.cpp
    tests/test_cursor_overlay.cpp
)
target_compile_definitions(xeniphs_tests PRIVATE
    XENIPHS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    XENIPHS_SHADER_DIR="${XENIPHS_SHADER_OUT_DIR}"
)
target_link_libraries(xeniphs_tests PRIVATE xeniphs_core)
target_include_directories(xeniphs_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
add_test(NAME xeniphs_tests COMMAND xeniphs_tests)

# Headless image upscale for quality comparisons (tools/compare_upscale.py).
add_executable(xeniphs_upscale_image tools/upscale_image.cpp)
target_compile_definitions(xeniphs_upscale_image PRIVATE
    XENIPHS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    XENIPHS_SHADER_DIR="${XENIPHS_SHADER_OUT_DIR}"
)
target_link_libraries(xeniphs_upscale_image PRIVATE xeniphs_core)
target_include_directories(xeniphs_upscale_image PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
