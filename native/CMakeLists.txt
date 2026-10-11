cmake_minimum_required(VERSION 3.20)
project(mahix_core_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/O2 /W3)
else()
    add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter)
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/mahix_core
    ${CMAKE_CURRENT_SOURCE_DIR}/include/onnxruntime
)

set(CORE_SOURCES
    mahix_core/types.h
    mahix_core/bitboard.h
    mahix_core/bitboard.cpp
    mahix_core/zobrist.h
    mahix_core/zobrist.cpp
    mahix_core/position.h
    mahix_core/position.cpp
    mahix_core/evaluator.h
    mahix_core/evaluator.cpp
    mahix_core/transposition_table.h
    mahix_core/transposition_table.cpp
    mahix_core/search.h
    mahix_core/search.cpp
    mahix_core/c_api.h
    mahix_core/c_api.cpp
)

# 1. Main native shared library
add_library(mahix_core SHARED ${CORE_SOURCES})

# 2. Perft test executable
add_executable(perft_tests
    tests/perft_test.cpp
    mahix_core/bitboard.cpp
    mahix_core/zobrist.cpp
    mahix_core/position.cpp
)

# 3. Differential test executable
add_executable(differential_tests
    tests/differential_test.cpp
    mahix_core/bitboard.cpp
    mahix_core/zobrist.cpp
    mahix_core/position.cpp
)

# 4. UCI clock test executable
add_executable(uci_clock_tests
    tests/uci_clock_test.cpp
    ${CORE_SOURCES}
)
