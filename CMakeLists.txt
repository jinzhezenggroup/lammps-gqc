cmake_minimum_required(VERSION 3.20)

project(lammps_gqc VERSION 0.1.0 LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not supported")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LMP_GQC_BUILD_TESTING "Build standalone unit tests" ON)
set(LAMMPS_SOURCE_DIR "" CACHE PATH "Path to LAMMPS src directory")
set(LAMMPS_SIZES "smallbig" CACHE STRING "LAMMPS integer-size mode (smallbig or bigbig)")
set(GENERATIVEQC_INCLUDE_DIR "" CACHE PATH "Path to GenerativeQC include directory")
set(GENERATIVEQC_LIBRARY "" CACHE FILEPATH "Path to libgenerativeqc shared/static library")

if(NOT GENERATIVEQC_INCLUDE_DIR OR NOT EXISTS "${GENERATIVEQC_INCLUDE_DIR}/generativeqc/generativeqc.h")
  message(FATAL_ERROR "Set GENERATIVEQC_INCLUDE_DIR to the directory containing generativeqc/generativeqc.h")
endif()
if(NOT GENERATIVEQC_LIBRARY OR NOT EXISTS "${GENERATIVEQC_LIBRARY}")
  message(FATAL_ERROR "Set GENERATIVEQC_LIBRARY to libgenerativeqc.so / libgenerativeqc.a")
endif()

# Standalone C++ adapter library (does not require LAMMPS headers).
add_library(lammps_gqc_adapter STATIC
  src/bse_basis_loader.cpp
  src/gqc_adapter.cpp)
set_target_properties(lammps_gqc_adapter PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(lammps_gqc_adapter
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src"
  PRIVATE "${GENERATIVEQC_INCLUDE_DIR}")
target_link_libraries(lammps_gqc_adapter PUBLIC "${GENERATIVEQC_LIBRARY}")

if(LMP_GQC_BUILD_TESTING)
  enable_testing()
  add_executable(test_gqc_adapter tests/test_gqc_adapter.cpp)
  target_link_libraries(test_gqc_adapter PRIVATE lammps_gqc_adapter)
  add_test(NAME gqc_adapter COMMAND test_gqc_adapter)
endif()

# Build the LAMMPS dynamic plugin when LAMMPS_SOURCE_DIR is supplied.
if(LAMMPS_SOURCE_DIR AND EXISTS "${LAMMPS_SOURCE_DIR}/lammps.h")
  find_package(MPI REQUIRED COMPONENTS CXX)
  add_library(gqcplugin MODULE
    src/plugin.cpp
    src/command_gqc_info.cpp
    src/qmmm_gqc_ewald.cpp
    src/qmmm_gqc_pppm.cpp
    src/fix_qmmm_gqc.cpp)
  set_target_properties(gqcplugin PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  target_include_directories(gqcplugin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LAMMPS_SOURCE_DIR}"
    "${LAMMPS_SOURCE_DIR}/KSPACE"
    "${GENERATIVEQC_INCLUDE_DIR}")
  target_compile_definitions(gqcplugin PRIVATE
    LAMMPS_LIB_MPI
    FFT_KISS)
  if(LAMMPS_SIZES STREQUAL "bigbig")
    target_compile_definitions(gqcplugin PRIVATE LAMMPS_BIGBIG)
  else()
    target_compile_definitions(gqcplugin PRIVATE LAMMPS_SMALLBIG)
  endif()
  target_link_libraries(gqcplugin PRIVATE
    lammps_gqc_adapter
    MPI::MPI_CXX)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(gqcplugin PRIVATE
      "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/gqcplugin.map")
  endif()
  get_filename_component(_gqc_lib_dir "${GENERATIVEQC_LIBRARY}" DIRECTORY)
  set_target_properties(gqcplugin PROPERTIES
    BUILD_RPATH "${_gqc_lib_dir}")
endif()
