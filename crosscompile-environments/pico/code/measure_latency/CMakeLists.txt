# The base image has no model-specific operator resolver yet.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/resolver_ops.h")
    return()
endif()

set(LATENCY_TENSOR_ARENA_BYTES 61440 CACHE STRING "Pico latency tensor arena size in bytes")
add_executable(measure_latency main.cpp)
target_include_directories(measure_latency PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(measure_latency PRIVATE TENSOR_ARENA_BYTES=${LATENCY_TENSOR_ARENA_BYTES})
target_link_libraries(measure_latency data ml_utils pico_stdlib pico-tflmicro)

pico_enable_stdio_usb(measure_latency 1)
pico_enable_stdio_uart(measure_latency 0)
pico_add_extra_outputs(measure_latency)
