cmake_minimum_required(VERSION 3.16)
project(tiered_memory VERSION 0.1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find required packages
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)

# Find liburing
pkg_check_modules(URING REQUIRED liburing)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3 -march=native")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -fsanitize=address")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${URING_INCLUDE_DIRS}
)

# Source files
set(SOURCES
    src/pager.cpp
    src/io_uring_layer.cpp
    src/memory_manager.cpp
)

# Create static library
add_library(tiered_memory STATIC ${SOURCES})
target_link_libraries(tiered_memory
    ${URING_LIBRARIES}
    Threads::Threads
)

# Create shared library
add_library(tiered_memory_shared SHARED ${SOURCES})
target_link_libraries(tiered_memory_shared
    ${URING_LIBRARIES}
    Threads::Threads
)
set_target_properties(tiered_memory_shared PROPERTIES OUTPUT_NAME tiered_memory)

# PyTorch extension
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pytorch_extension/tiered_torch.cpp")
    # Find PyTorch
    find_package(Torch REQUIRED)
    find_package(Python3 COMPONENTS Development REQUIRED)
    
    # PyTorch extension
    add_library(tiered_torch MODULE
        pytorch_extension/tiered_torch.cpp
        ${SOURCES}
    )
    
    target_link_libraries(tiered_torch
        ${TORCH_LIBRARIES}
        Python3::Python
        ${URING_LIBRARIES}
        Threads::Threads
    )
    
    set_target_properties(tiered_torch PROPERTIES
        CXX_STANDARD 17
        PREFIX ""
        SUFFIX ".so"
    )
    
    # Include PyTorch directories
    target_include_directories(tiered_torch PRIVATE
        ${TORCH_INCLUDE_DIRS}
        ${Python3_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/pytorch_extension
    )
endif()

# Test executable
if(BUILD_TESTS)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        enable_testing()
        
        # Test source files
        set(TEST_SOURCES
            tests/test_pager.cpp
            tests/test_io_uring.cpp
            tests/test_memory_manager.cpp
            tests/main.cpp
        )
        
        # Create test executable
        add_executable(test_tiered_memory ${TEST_SOURCES})
        target_link_libraries(test_tiered_memory
            tiered_memory
            ${URING_LIBRARIES}
            Threads::Threads
        )
        
        # Add tests
        add_test(NAME test_pager COMMAND test_tiered_memory pager)
        add_test(NAME test_io_uring COMMAND test_tiered_memory io_uring)
        add_test(NAME test_memory_manager COMMAND test_tiered_memory memory_manager)
    else()
        message(WARNING "Tests requested but tests directory not found; skipping test build")
    endif()
endif()

# Example executables
if(BUILD_EXAMPLES)
    set(SIMPLE_EXAMPLE "${CMAKE_CURRENT_SOURCE_DIR}/examples/simple_example.cpp")
    if(EXISTS "${SIMPLE_EXAMPLE}")
        add_executable(simple_example ${SIMPLE_EXAMPLE})
        target_link_libraries(simple_example
            tiered_memory
            ${URING_LIBRARIES}
            Threads::Threads
        )
    else()
        message(WARNING "examples/simple_example.cpp not found; skipping simple_example target")
    endif()
    
    set(BENCHMARK_EXAMPLE "${CMAKE_CURRENT_SOURCE_DIR}/examples/benchmark_example.cpp")
    if(EXISTS "${BENCHMARK_EXAMPLE}")
        add_executable(benchmark_example ${BENCHMARK_EXAMPLE})
        target_link_libraries(benchmark_example
            tiered_memory
            ${URING_LIBRARIES}
            Threads::Threads
        )
    else()
        message(WARNING "examples/benchmark_example.cpp not found; skipping benchmark_example target")
    endif()
endif()

# Installation
install(TARGETS tiered_memory tiered_memory_shared
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY src/
    DESTINATION include/tiered_memory
    FILES_MATCHING PATTERN "*.h"
)

# Print configuration
message(STATUS "")
message(STATUS "Tiered Memory System Configuration:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  liburing found: ${URING_FOUND}")
message(STATUS "  PyTorch extension: ${TORCH_FOUND}")
message(STATUS "  Build tests: ${BUILD_TESTS}")
message(STATUS "  Build examples: ${BUILD_EXAMPLES}")
message(STATUS "")
