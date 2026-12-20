cmake_minimum_required(VERSION 3.21)
project(ArcRT_CrysisRemastered LANGUAGES CXX)

if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Build with MSVC for x64 (cmake -A x64)")
endif()

set(ARCRT_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common")

add_subdirectory(crysis1)
add_subdirectory(crysis2)
add_subdirectory(crysis3)
