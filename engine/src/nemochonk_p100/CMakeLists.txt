# engine/src/nemochonk_p100/CMakeLists.txt - strata-nemochonk-p100 (see README.md here). Included from engine/CMakeLists.txt
# with STRATA_BUILD_NEMOCHONK_P100=ON; target names differ from src/nemochonk's, so both can be in one build.
get_filename_component(_ncp_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  message(FATAL_ERROR "strata-nemochonk-p100: x86-64 hosts only")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)60([-;]|$)")
  message(FATAL_ERROR "strata-nemochonk-p100: CMAKE_CUDA_ARCHITECTURES must contain 60 (now: ${CMAKE_CUDA_ARCHITECTURES})")
endif()

add_library(nemochonk_p100_core STATIC
  nc_cpu_mxfp4.cpp nc_cpu_mxfp4_avx2.cpp nc_sk_dispatch.cpp
  nc_kernels.cu nc_kquant_kernels.cu nc_dflash2.cu nc_engine.cu
  ${_ncp_root}/src/quant/sk_codecs_base.cpp
  ${_ncp_root}/src/quant/x86/sk_codecs_avx2.cpp
  ${_ncp_root}/src/spec/suffix_drafter.cpp)
# include/ first: it holds the bundle's dp4a.hpp (XMAD int8 dot on sm_60), used by this target alone
target_include_directories(nemochonk_p100_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR} ${_ncp_root}/include ${_ncp_root}
  PRIVATE ${_ncp_root}/src/quant)
target_link_libraries(nemochonk_p100_core PUBLIC CUDA::cudart CUDA::cublas Threads::Threads)
target_compile_features(nemochonk_p100_core PUBLIC cxx_std_20)
target_compile_definitions(nemochonk_p100_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
set_source_files_properties(${_ncp_root}/src/quant/sk_codecs_base.cpp PROPERTIES
  COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties(${_ncp_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
target_compile_options(nemochonk_p100_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>)
set_target_properties(nemochonk_p100_core PROPERTIES CUDA_ARCHITECTURES "60")

add_executable(strata-nemochonk-p100 nc_main.cpp)
target_compile_definitions(strata-nemochonk-p100 PRIVATE NEMOCHONK_VERSION="${PROJECT_VERSION}-p100")
target_link_libraries(strata-nemochonk-p100 PRIVATE nemochonk_p100_core)

add_executable(nc_p100_unit_test nc_unit_test.cpp)
target_link_libraries(nc_p100_unit_test PRIVATE nemochonk_p100_core)
if(STRATA_BUILD_TESTS)
  add_test(NAME nc_p100_unit_test COMMAND nc_p100_unit_test)
  set_tests_properties(nc_p100_unit_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
