cmake_minimum_required(VERSION 3.24)
project(Xeniphs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive- /EHsc /utf-8)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
endif()

add_library(xeniphs_core STATIC
    src/core/config.cpp
    src/gpu/adapter_selector.cpp
    src/gpu/d3d12_context.cpp
    src/pipeline/weight_loader.cpp
)
target_include_directories(xeniphs_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(xeniphs_core PUBLIC d3d12 dxgi dxguid)

enable_testing()

add_executable(xeniphs_tests
    tests/test_main.cpp
    tests/test_config.cpp
    tests/test_gpu_d3d12.cpp
    tests/test_weights.cpp
)
target_compile_definitions(xeniphs_tests PRIVATE XENIPHS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(xeniphs_tests PRIVATE xeniphs_core)
target_include_directories(xeniphs_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
add_test(NAME xeniphs_tests COMMAND xeniphs_tests)
