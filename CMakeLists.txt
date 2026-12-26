cmake_minimum_required(VERSION 3.20)

project(lammps_gqc VERSION 0.3.0 LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not supported")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LMP_GQC_BUILD_TESTING "Build standalone unit tests" ON)
option(LMP_GQC_ENABLE_QMMM "Build GenerativeQC QM/MM styles (fix qmmm/gqc, pppm/gqc)" ON)
option(LMP_GQC_ENABLE_MLIP "Build model-agnostic GenerativeQC MLIP pair styles (pair_style gqc/mlip)" ON)
option(LMP_GQC_ENABLE_KOKKOS "Build Kokkos GPU-resident pair_style gqc/mlip/kk" OFF)
set(LAMMPS_SOURCE_DIR "" CACHE PATH "Path to LAMMPS src directory")
set(LAMMPS_SIZES "smallbig" CACHE STRING "LAMMPS integer-size mode (smallbig or bigbig)")
set(GENERATIVEQC_INCLUDE_DIR "" CACHE PATH "Path to GenerativeQC include directory")
set(GENERATIVEQC_LIBRARY "" CACHE FILEPATH "Path to libgenerativeqc shared/static library")
set(CUDAToolkit_ROOT "" CACHE PATH "Optional CUDA Toolkit root for Kokkos CUDA runtime headers")

if(LMP_GQC_ENABLE_QMMM)
  if(NOT GENERATIVEQC_INCLUDE_DIR OR NOT EXISTS "${GENERATIVEQC_INCLUDE_DIR}/generativeqc/generativeqc.h")
    message(FATAL_ERROR "Set GENERATIVEQC_INCLUDE_DIR to the directory containing generativeqc/generativeqc.h (or pass -DLMP_GQC_ENABLE_QMMM=OFF)")
  endif()
  if(NOT GENERATIVEQC_LIBRARY OR NOT EXISTS "${GENERATIVEQC_LIBRARY}")
    message(FATAL_ERROR "Set GENERATIVEQC_LIBRARY to libgenerativeqc.so / libgenerativeqc.a (or pass -DLMP_GQC_ENABLE_QMMM=OFF)")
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
endif()

if(LMP_GQC_ENABLE_MLIP)
  if(NOT GENERATIVEQC_INCLUDE_DIR OR NOT EXISTS "${GENERATIVEQC_INCLUDE_DIR}/generativeqc/c_api/mlip_cuda.h")
    message(FATAL_ERROR "Set GENERATIVEQC_INCLUDE_DIR to the directory containing generativeqc/c_api/mlip_cuda.h (or pass -DLMP_GQC_ENABLE_MLIP=OFF)")
  endif()
endif()

# Build the LAMMPS dynamic plugin when LAMMPS_SOURCE_DIR is supplied.
if(LAMMPS_SOURCE_DIR AND EXISTS "${LAMMPS_SOURCE_DIR}/lammps.h")
  find_package(MPI REQUIRED COMPONENTS CXX)
  set(_plugin_sources src/plugin.cpp)
  if(LMP_GQC_ENABLE_QMMM)
    list(APPEND _plugin_sources
      src/command_gqc_info.cpp
      src/qmmm_gqc_ewald.cpp
      src/qmmm_gqc_pppm.cpp
      src/fix_qmmm_gqc.cpp)
  endif()
  if(LMP_GQC_ENABLE_MLIP)
    list(APPEND _plugin_sources src/pair_gqc_mlip.cpp)
    if(LMP_GQC_ENABLE_KOKKOS)
      set(_user_cuda_arch_set FALSE)
      if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(_user_cuda_arch_set TRUE)
      endif()
      enable_language(CUDA)
      if(NOT _user_cuda_arch_set)
        # Minimum sm_70 required for native FP64 atomicAdd in reverse_comm kernels.
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
          set(CMAKE_CUDA_ARCHITECTURES "70;80;86;89;90;120")
        else()
          set(CMAKE_CUDA_ARCHITECTURES "70;80;86;89;90")
        endif()
      endif()
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
      add_library(lammps_gqc_kk_kernels STATIC src/pair_gqc_mlip_kokkos_kernels.cu)
      set_target_properties(lammps_gqc_kk_kernels PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CUDA_VISIBILITY_PRESET hidden)
      target_include_directories(lammps_gqc_kk_kernels PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
      target_compile_options(lammps_gqc_kk_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
      list(APPEND _plugin_sources src/pair_gqc_mlip_kokkos.cpp)
    endif()
  endif()

  add_library(gqcplugin MODULE ${_plugin_sources})
  set_target_properties(gqcplugin PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  target_include_directories(gqcplugin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LAMMPS_SOURCE_DIR}"
    "${LAMMPS_SOURCE_DIR}/PLUGIN"
    "${LAMMPS_SOURCE_DIR}/KSPACE")
  target_compile_definitions(gqcplugin PRIVATE
    LAMMPS_LIB_MPI
    FFT_KISS)
  if(LMP_GQC_ENABLE_QMMM)
    target_compile_definitions(gqcplugin PRIVATE LMP_GQC_ENABLE_QMMM)
    target_include_directories(gqcplugin PRIVATE "${GENERATIVEQC_INCLUDE_DIR}")
    target_link_libraries(gqcplugin PRIVATE lammps_gqc_adapter)
    get_filename_component(_gqc_lib_dir "${GENERATIVEQC_LIBRARY}" DIRECTORY)
    set_target_properties(gqcplugin PROPERTIES BUILD_RPATH "${_gqc_lib_dir}")
  endif()
  if(LMP_GQC_ENABLE_MLIP)
    target_compile_definitions(gqcplugin PRIVATE LMP_GQC_ENABLE_MLIP)
    target_include_directories(gqcplugin PRIVATE "${GENERATIVEQC_INCLUDE_DIR}")
    target_link_libraries(gqcplugin PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(LAMMPS_SIZES STREQUAL "bigbig")
    target_compile_definitions(gqcplugin PRIVATE LAMMPS_BIGBIG)
  else()
    target_compile_definitions(gqcplugin PRIVATE LAMMPS_SMALLBIG)
  endif()

  if(LMP_GQC_ENABLE_MLIP AND LMP_GQC_ENABLE_KOKKOS)
    find_package(Kokkos CONFIG REQUIRED)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(gqcplugin PRIVATE LMP_KOKKOS)
    target_include_directories(gqcplugin PRIVATE "${LAMMPS_SOURCE_DIR}/KOKKOS")
    # Import Kokkos header/compile/define/option interface ONLY (never link static Kokkos
    # libraries into a LAMMPS plugin, or a duplicate CUDA runtime corrupts teardown).
    set(_kokkos_targets Kokkos::kokkos Kokkos::kokkoscore Kokkos::kokkoscontainers
                        Kokkos::kokkosalgorithms Kokkos::kokkossimd)
    foreach(_kt IN LISTS _kokkos_targets)
      if(TARGET ${_kt})
        foreach(_prop IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_OPTIONS COMPILE_FEATURES)
          get_target_property(_val ${_kt} INTERFACE_${_prop})
          if(_val)
            list(APPEND _kk_${_prop} ${_val})
          endif()
        endforeach()
      endif()
    endforeach()
    if(_kk_INCLUDE_DIRECTORIES)
      target_include_directories(gqcplugin SYSTEM PRIVATE ${_kk_INCLUDE_DIRECTORIES})
    endif()
    if(_kk_COMPILE_DEFINITIONS)
      target_compile_definitions(gqcplugin PRIVATE ${_kk_COMPILE_DEFINITIONS})
    endif()
    if(_kk_COMPILE_OPTIONS)
      target_compile_options(gqcplugin PRIVATE ${_kk_COMPILE_OPTIONS})
    endif()
    target_link_libraries(gqcplugin PRIVATE lammps_gqc_kk_kernels)
    if(_kk_LINK_OPTIONS)
      target_link_options(gqcplugin PRIVATE ${_kk_LINK_OPTIONS})
    endif()
    if(_kk_COMPILE_FEATURES)
      target_compile_features(gqcplugin PRIVATE ${_kk_COMPILE_FEATURES})
    endif()
    target_link_libraries(gqcplugin PRIVATE CUDA::cudart)
    target_include_directories(gqcplugin PRIVATE ${MPI_CXX_INCLUDE_DIRS})
  else()
    target_link_libraries(gqcplugin PRIVATE MPI::MPI_CXX)
  endif()

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(gqcplugin PRIVATE
      "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/gqcplugin.map")
  endif()
endif()
