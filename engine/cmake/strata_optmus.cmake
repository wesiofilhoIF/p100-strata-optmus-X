# engine/cmake/strata_optmus.cmake
# P100 Strata Optmus X native CLI (strata-optmus) and Arch/Linux install rules.
# Strictly avoids linking CUDA runtime or libcuda into strata-optmus itself.

option(STRATA_BUILD_OPTMUS_CLI "Build the P100 Strata Optmus X native CLI (strata-optmus)" ON)

if(STRATA_BUILD_OPTMUS_CLI)
  include(GNUInstallDirs)
  find_package(Threads REQUIRED)

  set(_optmus_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/..")

  set(STRATA_OPTMUS_GIT_COMMIT "unknown")
  if(EXISTS "${_optmus_repo_root}/.git")
    execute_process(
      COMMAND git -C "${_optmus_repo_root}" rev-parse --short=9 HEAD
      OUTPUT_VARIABLE _optmus_git_out
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _optmus_git_rc
    )
    if(_optmus_git_rc EQUAL 0 AND NOT _optmus_git_out STREQUAL "")
      set(STRATA_OPTMUS_GIT_COMMIT "${_optmus_git_out}")
    endif()
  endif()

  if(STRATA_ENABLE_CUDA)
    if(STRATA_EXPERIMENTAL_SM60)
      set(_optmus_backend "cuda-sm60")
    else()
      set(_optmus_backend "cuda")
    endif()
  elseif(STRATA_ENABLE_HIP)
    set(_optmus_backend "hip")
  elseif(STRATA_ENABLE_SYCL)
    set(_optmus_backend "sycl")
  else()
    set(_optmus_backend "cpu-only")
  endif()

  set(_optmus_geom "flash_next")
  if(DEFINED STRATA_GEOMETRY AND NOT STRATA_GEOMETRY STREQUAL "")
    set(_optmus_geom "${STRATA_GEOMETRY}")
  endif()

  set(STRATA_OPTMUS_CUDA_LIBDIR "")
  if(STRATA_ENABLE_CUDA AND DEFINED CUDAToolkit_LIBRARY_DIR AND NOT CUDAToolkit_LIBRARY_DIR STREQUAL "")
    set(STRATA_OPTMUS_CUDA_LIBDIR "${CUDAToolkit_LIBRARY_DIR}")
  elseif(EXISTS "/opt/cuda-12.8/lib64")
    set(STRATA_OPTMUS_CUDA_LIBDIR "/opt/cuda-12.8/lib64")
  endif()

  set(_optmus_src_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/optmus_cli")

  add_library(strata_optmus_cli_lib STATIC
    ${_optmus_src_dir}/json_util.cpp
    ${_optmus_src_dir}/xdg_paths.cpp
    ${_optmus_src_dir}/bench.cpp
    ${_optmus_src_dir}/config.cpp
    ${_optmus_src_dir}/hardware.cpp
    ${_optmus_src_dir}/engine_resolver.cpp
    ${_optmus_src_dir}/process_mgr.cpp
    ${_optmus_src_dir}/commands.cpp
  )
  target_include_directories(strata_optmus_cli_lib PUBLIC ${_optmus_src_dir})
  target_compile_features(strata_optmus_cli_lib PUBLIC cxx_std_17)
  target_compile_definitions(strata_optmus_cli_lib PUBLIC
    STRATA_OPTMUS_GIT_COMMIT="${STRATA_OPTMUS_GIT_COMMIT}"
    STRATA_OPTMUS_BACKEND="${_optmus_backend}"
    STRATA_OPTMUS_COMPILED_GEOMETRY="${_optmus_geom}"
    STRATA_OPTMUS_STRATA_VERSION="${PROJECT_VERSION}"
  )
  if(UNIX)
    target_compile_options(strata_optmus_cli_lib PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  target_link_libraries(strata_optmus_cli_lib PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

  add_executable(strata-optmus ${_optmus_src_dir}/main.cpp)
  target_link_libraries(strata-optmus PRIVATE strata_optmus_cli_lib)
  if(UNIX)
    target_compile_options(strata-optmus PRIVATE -Wall -Wextra -Wpedantic)
  endif()

  # Configure strata-optmus-engine wrapper script (never collides with upstream /usr/bin/strata)
  set(_optmus_engine_wrapper_in "${_optmus_repo_root}/packaging/bin/strata-optmus-engine.in")
  set(_optmus_engine_wrapper_out "${CMAKE_CURRENT_BINARY_DIR}/strata-optmus-engine")
  if(EXISTS "${_optmus_engine_wrapper_in}")
    configure_file("${_optmus_engine_wrapper_in}" "${_optmus_engine_wrapper_out}" @ONLY)
    install(PROGRAMS "${_optmus_engine_wrapper_out}"
      DESTINATION "${CMAKE_INSTALL_BINDIR}"
      RENAME strata-optmus-engine
      COMPONENT optmus)
  endif()

  install(TARGETS strata-optmus
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT optmus)

  # Install engine binary under lib/strata-optmus/strata-optmus-engine (never overwrites /usr/bin/strata)
  if(TARGET strata)
    install(PROGRAMS "$<TARGET_FILE:strata>"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/strata-optmus"
      RENAME strata-optmus-engine
      COMPONENT optmus)
  endif()
  if(TARGET strata-gguf)
    install(TARGETS strata-gguf
      RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/strata-optmus"
      COMPONENT optmus)
  endif()
  if(TARGET strata-nemochonk-p100)
    install(TARGETS strata-nemochonk-p100
      RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/strata-optmus"
      COMPONENT optmus)
  endif()

  # Completions & example config
  if(EXISTS "${_optmus_repo_root}/packaging/completions/strata-optmus.bash")
    install(FILES "${_optmus_repo_root}/packaging/completions/strata-optmus.bash"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/bash-completion/completions"
      RENAME strata-optmus
      COMPONENT optmus)
  endif()
  if(EXISTS "${_optmus_repo_root}/packaging/completions/strata-optmus.fish")
    install(FILES "${_optmus_repo_root}/packaging/completions/strata-optmus.fish"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/fish/vendor_completions.d"
      RENAME strata-optmus.fish
      COMPONENT optmus)
  endif()
  if(EXISTS "${_optmus_repo_root}/packaging/config/config.example.toml")
    install(FILES "${_optmus_repo_root}/packaging/config/config.example.toml"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/strata-optmus"
      COMPONENT optmus)
  endif()

  # Reuse existing OpenAI-compatible Python server modules (slim install: skip tests & pycache)
  foreach(_srv_sub serve strata_control strata_cli)
    if(IS_DIRECTORY "${_optmus_repo_root}/terminal/${_srv_sub}")
      install(DIRECTORY "${_optmus_repo_root}/terminal/${_srv_sub}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/strata-optmus/terminal"
        COMPONENT optmus
        PATTERN "__pycache__" EXCLUDE
        PATTERN "*.pyc" EXCLUDE
        PATTERN "test_*.py" EXCLUDE
        PATTERN "fixtures" EXCLUDE
        PATTERN "*_fake_*.py" EXCLUDE)
    endif()
  endforeach()

  # License & notices: every third-party notice the repository carries ships with the package, plus the licence of the bundled zstd
  # decoder (BSD-3-Clause, built into libstrata_zstd_dec.a).  Redistribution of such code requires its notice to travel with it, so none
  # of them is optional.  The original texts are installed unchanged.
  set(_optmus_lic_dir "${CMAKE_INSTALL_DATADIR}/licenses/strata-optmus")
  foreach(_lic LICENSE
               notices/P100-STRATA-SPECIAL-KERNELS.txt
               notices/QR0N-P100-STRATA.txt
               notices/DFLASH2-TJM8874-MIT.txt
               notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt
               notices/QWEN4-35B-A3B-APACHE-2.0.txt)
    if(EXISTS "${_optmus_repo_root}/${_lic}")
      install(FILES "${_optmus_repo_root}/${_lic}" DESTINATION "${_optmus_lic_dir}" COMPONENT optmus)
    else()
      message(WARNING "strata-optmus: licence/notice file ${_lic} is missing from the source tree; the package would not carry it")
    endif()
  endforeach()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec/LICENSE")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec/LICENSE"
      DESTINATION "${_optmus_lic_dir}" RENAME "ZSTD-DEC-BSD-3-CLAUSE.txt" COMPONENT optmus)
  else()
    message(WARNING "strata-optmus: engine/third_party/zstd-dec/LICENSE is missing; the bundled zstd decoder would ship without its licence")
  endif()

  # The engine links the vendored ggml static libraries (libggml-cpu.a / libggml-base.a): its MIT notice travels too.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata-ggml/LICENSE")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata-ggml/LICENSE"
      DESTINATION "${_optmus_lic_dir}" RENAME "GGML-MIT.txt" COMPONENT optmus)
  else()
    message(WARNING "strata-optmus: engine/third_party/strata-ggml/LICENSE is missing; the linked ggml code would ship without its licence")
  endif()

  # Tests (100% offline & deterministic)
  if(STRATA_BUILD_TESTS)
    add_executable(strata_optmus_cli_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/optmus_cli_test.cpp)
    target_link_libraries(strata_optmus_cli_test PRIVATE strata_optmus_cli_lib)
    if(UNIX)
      target_compile_options(strata_optmus_cli_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME strata_optmus_cli_test COMMAND strata_optmus_cli_test)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_cli_e2e.py")
        add_test(NAME strata_optmus_e2e_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_cli_e2e.py"
                  "$<TARGET_FILE:strata-optmus>"
                  "${_optmus_repo_root}")
      endif()
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_benchmark.py")
        add_test(NAME strata_optmus_benchmark_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_benchmark.py"
                  "$<TARGET_FILE:strata-optmus>")
      endif()
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_security.py")
        add_test(NAME strata_optmus_security_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_security.py"
                  "$<TARGET_FILE:strata-optmus>")
      endif()
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_process.py")
        add_test(NAME strata_optmus_process_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_optmus_process.py"
                  "$<TARGET_FILE:strata-optmus>")
      endif()
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_pkgbuild.py")
        add_test(NAME strata_optmus_pkgbuild_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_pkgbuild.py"
                  "${_optmus_repo_root}")
      endif()
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_p100_parity_matrix.py")
        add_test(NAME strata_optmus_parity_matrix_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_p100_parity_matrix.py"
                  "${_optmus_repo_root}")
        add_test(NAME strata_optmus_parity_matrix_nonumpy_test
          COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/optmus_cli/test_p100_parity_matrix.py"
                  "${_optmus_repo_root}")
        set_tests_properties(strata_optmus_parity_matrix_nonumpy_test PROPERTIES ENVIRONMENT "P100_PARITY_NO_NUMPY=1")
      endif()
    endif()
  endif()

  if(NOT STRATA_PORTABLE AND NOT STRATA_ISA_FLOOR)
    message(STATUS "strata-optmus: ggml-cpu is built with -march=native (this host's CPU); do not distribute or copy this build to another CPU - "
                   "configure with -DSTRATA_PORTABLE=ON (preset p100-sm60-portable, Arch package default) for an AVX2-baseline binary")
  endif()
  message(STATUS "strata-optmus CLI: ON (backend=${_optmus_backend}, geometry=${_optmus_geom}, commit=${STRATA_OPTMUS_GIT_COMMIT})")
endif()
