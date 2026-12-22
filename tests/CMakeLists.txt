cmake_minimum_required(VERSION 3.14.0)
project(lloyal_tests)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_VERBOSE_MAKEFILE ON)

# Fetch doctest using CMake's FetchContent
include(FetchContent)

# Suppress CMake compatibility warnings from doctest
set(CMAKE_POLICY_DEFAULT_CMP0169 OLD CACHE STRING "Allow doctest compatibility" FORCE)

# Suppress doctest's minimum CMake version requirements
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Minimum CMake version policy" FORCE)

FetchContent_Declare(
  doctest
  GIT_REPOSITORY https://github.com/doctest/doctest
  GIT_TAG        v2.4.11
)

FetchContent_MakeAvailable(doctest)

# Test executable (unit tests with stubs)
add_executable(TestRunner
  main.cpp
  model_registry_test.cpp
  kv_test.cpp
  decoder_test.cpp
  decoder_seq_test.cpp
  tokenizer_test.cpp
  sampler_test.cpp
  chat_in_test.cpp
  chat_out_test.cpp
  embedding_test.cpp
  metrics_test.cpp
  branch_test.cpp
  kv_book_parity_test.cpp
  stubs/llama_stubs.cpp
)

# Find nlohmann/json.hpp from llama.cpp vendor (needed by liblloyal headers)
# Can be overridden via -DNLOHMANN_JSON_DIR=/path/to/nlohmann
if(NOT DEFINED NLOHMANN_JSON_DIR)
  # Default: lloyal.node structure
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp/vendor")
    set(NLOHMANN_JSON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp/vendor")
  endif()
endif()

# Validate nlohmann/json.hpp is available
if(NOT NLOHMANN_JSON_DIR OR NOT EXISTS "${NLOHMANN_JSON_DIR}/nlohmann/json.hpp")
  message(FATAL_ERROR
    "nlohmann/json.hpp not found. Either:\n"
    "  1. Set -DNLOHMANN_JSON_DIR=/path/to/dir containing nlohmann/\n"
    "  2. Install system package: apt install nlohmann-json3-dev\n"
    "  3. Ensure llama.cpp vendor directory exists at ../../llama.cpp/vendor")
endif()

# Include directories
# IMPORTANT: stubs/ must come BEFORE llama headers so our mock llama/llama.h is found first
target_include_directories(TestRunner PRIVATE
  ./stubs                       # Mock llama.cpp (must be first!)
  ../include                    # liblloyal headers (<lloyal/*.hpp>)
  ${NLOHMANN_JSON_DIR}          # nlohmann/json.hpp from llama.cpp vendor
)

# Link doctest
target_link_libraries(TestRunner PRIVATE doctest::doctest)

# Compiler warnings
target_compile_options(TestRunner PRIVATE -Wall -Wextra)

# Optional: Enable sanitizers (pass -DLLOYAL_ENABLE_SANITIZERS=ON to cmake)
option(LLOYAL_ENABLE_SANITIZERS "Enable AddressSanitizer and UBSan" OFF)
if(LLOYAL_ENABLE_SANITIZERS)
  # Detect compiler for sanitizer flag compatibility
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(STATUS "Enabling sanitizers (Clang: ASan + UBSan + Integer + Float)")
    target_compile_options(TestRunner PRIVATE
      -fsanitize=address
      -fsanitize=undefined
      -fsanitize=integer              # Clang-only: catches unsigned overflow & implicit truncation
      -fsanitize=float-divide-by-zero # Clang-only: catches float division by zero
      -fno-sanitize=unsigned-shift-base  # Clang-only: allow shifting into sign bit
      -fno-omit-frame-pointer
      -g
    )
    target_link_options(TestRunner PRIVATE
      -fsanitize=address
      -fsanitize=undefined
      -fsanitize=integer
      -fsanitize=float-divide-by-zero
    )
  else()
    # GCC: only supports address and undefined sanitizers
    message(STATUS "Enabling sanitizers (GCC: ASan + UBSan)")
    target_compile_options(TestRunner PRIVATE
      -fsanitize=address
      -fsanitize=undefined
      -fno-omit-frame-pointer
      -g
    )
    target_link_options(TestRunner PRIVATE
      -fsanitize=address
      -fsanitize=undefined
    )
  endif()
endif()

# Optional: Custom target for running tests
add_custom_target(run_tests
  COMMAND TestRunner
  DEPENDS TestRunner
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Running liblloyal tests..."
)

# ===== LLAMA.CPP DISCOVERY =====
# Shared by the integration tests and the benchmark: both link the real
# llama.cpp. Either a lloyal.node build (shared libraries beside each other in
# one directory) or a plain llama.cpp build tree (one static archive per
# target) is accepted.
option(LLOYAL_BUILD_INTEGRATION_TESTS "Build integration tests with real llama.cpp" OFF)
option(LLOYAL_BUILD_BENCH "Build the engine benchmark with real llama.cpp" OFF)

if(LLOYAL_BUILD_INTEGRATION_TESTS OR LLOYAL_BUILD_BENCH)
  # Configure llama.cpp paths
  # Can be overridden via -DLLAMA_CPP_DIR=/path/to/llama.cpp
  if(NOT DEFINED LLAMA_CPP_DIR)
    # Default: lloyal.node structure (../../llama.cpp)
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp")
  endif()

  # Determine build directory
  # Can be overridden via -DLLAMA_CPP_BUILD_DIR=/path/to/build
  # (useful when lloyal.node build outputs to build/Release/ instead of llama.cpp/build/)
  if(NOT DEFINED LLAMA_CPP_BUILD_DIR)
    # Auto-detect based on platform (for backwards compat with lloyal.node)
    if(EXISTS "${LLAMA_CPP_DIR}/build-apple")
      set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-apple")
    elseif(EXISTS "${LLAMA_CPP_DIR}/build-linux")
      set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-linux")
    elseif(EXISTS "${LLAMA_CPP_DIR}/build-windows")
      set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-windows")
    else()
      # Default to build/ (CI uses this)
      set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build")
    endif()
  endif()

  set(LLAMA_CPP_DYLIB_DIR "${LLAMA_CPP_BUILD_DIR}")
  set(LLAMA_CPP_INCLUDE_DIR "${LLAMA_CPP_DIR}/include")
  set(GGML_INCLUDE_DIR "${LLAMA_CPP_DIR}/ggml/include")

  # Convert to absolute paths (symlinks need absolute paths to resolve correctly)
  get_filename_component(LLAMA_CPP_INCLUDE_DIR "${LLAMA_CPP_INCLUDE_DIR}" REALPATH)
  get_filename_component(GGML_INCLUDE_DIR "${GGML_INCLUDE_DIR}" REALPATH)
  get_filename_component(LLAMA_CPP_DYLIB_DIR "${LLAMA_CPP_DYLIB_DIR}" REALPATH)

  message(STATUS "Using llama.cpp from: ${LLAMA_CPP_DIR}")
  message(STATUS "Using llama.cpp libraries from: ${LLAMA_CPP_DYLIB_DIR}")

  # Create llama/ subdirectory and symlink headers so #include <llama/llama.h> works
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/llama)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E create_symlink
      ${LLAMA_CPP_INCLUDE_DIR}/llama.h
      ${CMAKE_CURRENT_BINARY_DIR}/include/llama/llama.h
  )
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E create_symlink
      ${GGML_INCLUDE_DIR}/ggml.h
      ${CMAKE_CURRENT_BINARY_DIR}/include/llama/ggml.h
  )

  # Common library paths
  set(LLAMA_CPP_COMMON_DIR "${LLAMA_CPP_DIR}/common")
  set(LLAMA_CPP_VENDOR_DIR "${LLAMA_CPP_DIR}/vendor")

  set(LLOYAL_LLAMA_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/../include   # liblloyal headers
    ${CMAKE_CURRENT_BINARY_DIR}/include      # For llama/llama.h
    ${LLAMA_CPP_INCLUDE_DIR}                 # llama.cpp headers
    ${GGML_INCLUDE_DIR}                      # ggml headers
    ${LLAMA_CPP_COMMON_DIR}                  # common library headers (common.h, chat.h, etc.)
    ${LLAMA_CPP_VENDOR_DIR}                  # vendor headers (nlohmann/json.hpp)
    ${LLAMA_CPP_DIR}/tools/mtmd              # mtmd.h, mtmd-helper.h
  )

  # Find common library (static)
  # lloyal-node builds to: build/llama.cpp/common/libcommon.a (parent of Release/)
  # Standalone llama.cpp builds to: build/common/libcommon.a
  get_filename_component(LLAMA_BUILD_PARENT "${LLAMA_CPP_DYLIB_DIR}" DIRECTORY)

  # llama.cpp renamed common library: libcommon.a (≤b9000-ish) → libllama-common.a (b9100+)
  find_library(LLAMA_COMMON_LIB
    NAMES llama-common common libllama-common libcommon
    PATHS
      ${LLAMA_BUILD_PARENT}/llama.cpp/common   # lloyal-node: build/llama.cpp/common
      ${LLAMA_CPP_DYLIB_DIR}/llama.cpp/common  # alternative
      ${LLAMA_CPP_DYLIB_DIR}/common            # standalone llama.cpp
      ${LLAMA_CPP_DYLIB_DIR}
    NO_DEFAULT_PATH
  )

  if(NOT LLAMA_COMMON_LIB)
    # Fallback to expected paths (cross-platform static lib names, new + legacy)
    set(_COMMON_PATHS
      "${LLAMA_BUILD_PARENT}/llama.cpp/common"
      "${LLAMA_CPP_DYLIB_DIR}/llama.cpp/common"
      "${LLAMA_CPP_DYLIB_DIR}/common"
      "${LLAMA_CPP_DYLIB_DIR}"
    )
    foreach(_path ${_COMMON_PATHS})
      if(EXISTS "${_path}/libllama-common.a")
        set(LLAMA_COMMON_LIB "${_path}/libllama-common.a")
        break()
      elseif(EXISTS "${_path}/libcommon.a")
        set(LLAMA_COMMON_LIB "${_path}/libcommon.a")
        break()
      elseif(EXISTS "${_path}/llama-common.lib")
        set(LLAMA_COMMON_LIB "${_path}/llama-common.lib")
        break()
      elseif(EXISTS "${_path}/common.lib")
        set(LLAMA_COMMON_LIB "${_path}/common.lib")
        break()
      endif()
    endforeach()
  endif()

  # Validate common library was found
  if(NOT LLAMA_COMMON_LIB)
    message(FATAL_ERROR
      "libcommon not found. Ensure llama.cpp was built with LLAMA_BUILD_COMMON=ON.\n"
      "Searched paths:\n"
      "  - ${LLAMA_BUILD_PARENT}/llama.cpp/common\n"
      "  - ${LLAMA_CPP_DYLIB_DIR}/common\n"
      "  - ${LLAMA_CPP_DYLIB_DIR}")
  endif()

  message(STATUS "Common library: ${LLAMA_COMMON_LIB}")

  # llama.cpp b9100+ split build-info symbols (llama_commit, llama_compiler,
  # llama_build_number, llama_build_target) out of libllama.a into a new
  # libllama-common-base.a. libllama-common.a calls these, so we must link
  # the -base lib after libllama-common. Optional for legacy llama.cpp.
  find_library(LLAMA_COMMON_BASE_LIB
    NAMES llama-common-base libllama-common-base
    PATHS
      ${LLAMA_BUILD_PARENT}/llama.cpp/common
      ${LLAMA_CPP_DYLIB_DIR}/llama.cpp/common
      ${LLAMA_CPP_DYLIB_DIR}/common
      ${LLAMA_CPP_DYLIB_DIR}
    NO_DEFAULT_PATH
  )
  if(LLAMA_COMMON_BASE_LIB)
    message(STATUS "Common-base library: ${LLAMA_COMMON_BASE_LIB}")
  endif()

  # Find llama library: a shared library beside the others (lloyal.node) or the
  # static archive in its own target directory (plain llama.cpp build tree)
  find_library(LLAMA_LIB
    NAMES llama
    PATHS
      ${LLAMA_CPP_DYLIB_DIR}
      ${LLAMA_CPP_DYLIB_DIR}/src
    NO_DEFAULT_PATH
  )
  if(NOT LLAMA_LIB)
    # Fallback: construct expected path
    set(LLAMA_LIB "${LLAMA_CPP_DYLIB_DIR}/libllama${CMAKE_SHARED_LIBRARY_SUFFIX}")
  endif()
  get_filename_component(_LLAMA_LIB_EXT "${LLAMA_LIB}" LAST_EXT)
  if(_LLAMA_LIB_EXT STREQUAL ".a" OR _LLAMA_LIB_EXT STREQUAL ".lib")
    set(LLOYAL_LLAMA_STATIC ON)
  else()
    set(LLOYAL_LLAMA_STATIC OFF)
  endif()

  # ggml libraries: separate shared libraries beside libllama (lloyal.node), or
  # one static archive per ggml target under ggml/src (plain build tree)
  set(_GGML_PATHS ${LLAMA_CPP_DYLIB_DIR} ${LLAMA_CPP_DYLIB_DIR}/ggml/src)
  find_library(GGML_LIB NAMES ggml PATHS ${_GGML_PATHS} NO_DEFAULT_PATH)
  find_library(GGML_BASE_LIB NAMES ggml-base PATHS ${_GGML_PATHS} NO_DEFAULT_PATH)
  set(GGML_BACKEND_LIBS)
  foreach(_backend cpu metal blas cuda vulkan)
    find_library(GGML_${_backend}_LIB
      NAMES ggml-${_backend}
      PATHS ${_GGML_PATHS} ${LLAMA_CPP_DYLIB_DIR}/ggml/src/ggml-${_backend}
      NO_DEFAULT_PATH
    )
    if(GGML_${_backend}_LIB)
      list(APPEND GGML_BACKEND_LIBS ${GGML_${_backend}_LIB})
    endif()
  endforeach()

  # mtmd — multimodal codec, required by <lloyal/mtmd.hpp>. Not built by
  # default: llama.cpp leaves LLAMA_BUILD_TOOLS off, so tools/mtmd declares no
  # targets. Must come from the SAME build tree as libllama above.
  find_library(MTMD_LIB
    NAMES mtmd
    PATHS
      ${LLAMA_CPP_DYLIB_DIR}/tools/mtmd
      ${LLAMA_CPP_DYLIB_DIR}
    NO_DEFAULT_PATH
  )
  if(NOT MTMD_LIB)
    message(FATAL_ERROR
      "libmtmd not found — the multimodal integration tests need it.\n"
      "Build it in the same tree as libllama:\n"
      "  cmake ${LLAMA_CPP_BUILD_DIR} -DLLAMA_BUILD_TOOLS=ON -DMTMD_VIDEO=OFF\n"
      "  cmake --build ${LLAMA_CPP_BUILD_DIR} --target mtmd\n"
      "Searched:\n"
      "  - ${LLAMA_CPP_DYLIB_DIR}/tools/mtmd\n"
      "  - ${LLAMA_CPP_DYLIB_DIR}")
  endif()
  message(STATUS "mtmd library: ${MTMD_LIB}")

  # Link order follows the dependency chain: mtmd and common call into llama,
  # common calls into common-base and the vendored libraries, llama calls into
  # ggml, the ggml backends call into ggml-base.
  set(LLOYAL_LLAMA_LINK_LIBS ${LLAMA_COMMON_LIB})
  if(LLAMA_COMMON_BASE_LIB)
    list(APPEND LLOYAL_LLAMA_LINK_LIBS ${LLAMA_COMMON_BASE_LIB})
  endif()
  list(APPEND LLOYAL_LLAMA_LINK_LIBS ${MTMD_LIB} ${LLAMA_LIB})
  if(GGML_LIB)
    list(APPEND LLOYAL_LLAMA_LINK_LIBS ${GGML_LIB})
  endif()
  list(APPEND LLOYAL_LLAMA_LINK_LIBS ${GGML_BACKEND_LIBS})
  if(GGML_BASE_LIB)
    list(APPEND LLOYAL_LLAMA_LINK_LIBS ${GGML_BASE_LIB})
  endif()
  # Libraries llama.cpp vendors as separate archives (hashing, HTTP). common
  # references them, and since b11559 so does mtmd, and both are archives in
  # every tree this runner links against: the CI's combined shared libllama
  # carries llama and ggml only. So the vendor archives close the link line
  # whether libllama itself is an archive or not.
  file(GLOB LLAMA_VENDOR_LIBS
    ${LLAMA_CPP_DYLIB_DIR}/vendor/*/*.a
    ${LLAMA_CPP_DYLIB_DIR}/vendor/*/*.lib)
  list(APPEND LLOYAL_LLAMA_LINK_LIBS ${LLAMA_VENDOR_LIBS})
  if(LLOYAL_LLAMA_STATIC)
    if(APPLE)
      list(APPEND LLOYAL_LLAMA_LINK_LIBS
        "-framework Metal" "-framework MetalKit" "-framework Foundation"
        "-framework Accelerate" "-framework CoreGraphics")
    endif()
    if(NOT APPLE AND NOT MSVC)
      # GNU ld resolves archives in one pass; group them so order never bites.
      list(PREPEND LLOYAL_LLAMA_LINK_LIBS "-Wl,--start-group")
      list(APPEND LLOYAL_LLAMA_LINK_LIBS "-Wl,--end-group")
    endif()
  endif()

  # Everything a target needs to compile and link against this llama.cpp.
  function(lloyal_link_llama target)
    target_include_directories(${target} PRIVATE ${LLOYAL_LLAMA_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE ${LLOYAL_LLAMA_LINK_LIBS})
    # Set RPATH so a shared libllama can be found at runtime
    set_target_properties(${target} PROPERTIES
      BUILD_RPATH "${LLAMA_CPP_DYLIB_DIR}"
      INSTALL_RPATH "${LLAMA_CPP_DYLIB_DIR}"
    )
  endfunction()
endif()

# ===== INTEGRATION TESTS =====
# Optional: Build integration tests that link against real llama.cpp
# These tests verify llama.cpp behavior hasn't changed in breaking ways
if(LLOYAL_BUILD_INTEGRATION_TESTS)
  message(STATUS "Building integration tests with real llama.cpp")

  # Integration test executable
  add_executable(IntegrationRunner
    integration/main.cpp
    integration/behavioral_contract_test.cpp
    integration/init_context_test.cpp
    integration/e2e_parameter_flow_test.cpp
    integration/sampler_integration_test.cpp
    integration/clear_and_reseed_test.cpp
    integration/chat_in_integration_test.cpp
    integration/chat_out_integration_test.cpp
    integration/kv_file_persistence_test.cpp
    integration/embedding_integration_test.cpp
    integration/embedding_multimodal_integration_test.cpp
    integration/multi_sequence_integration_test.cpp
    integration/logits_integration_test.cpp
    integration/branch_integration_test.cpp
    integration/kv_pressure_integration_test.cpp
    integration/decode_failure_integration_test.cpp
    integration/contrastive_logits_test.cpp
    integration/multimodal_integration_test.cpp
    integration/kv_book_parity_integration_test.cpp
  )
  lloyal_link_llama(IntegrationRunner)
  target_link_libraries(IntegrationRunner PRIVATE doctest::doctest)

  # Fixture path (test images), so the runner works from any directory
  target_compile_definitions(IntegrationRunner PRIVATE
    LLOYAL_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
  )
  # Optional: UBSan for integration tests (pass -DLLOYAL_ENABLE_UBSAN_INTEGRATION=ON)
  # NOTE: ASan is deliberately excluded — libllama.dylib is not ASan-instrumented,
  # and mixing instrumented/uninstrumented code causes false positives or crashes.
  # UBSan checks are local to our compiled code and work fine across the boundary.
  option(LLOYAL_ENABLE_UBSAN_INTEGRATION "Enable UBSan for IntegrationRunner (no ASan)" OFF)
  if(LLOYAL_ENABLE_UBSAN_INTEGRATION)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(STATUS "Enabling UBSan for IntegrationRunner (Clang: UBSan + Integer + Float)")
      target_compile_options(IntegrationRunner PRIVATE
        -fsanitize=undefined
        -fsanitize=integer              # Clang-only: unsigned overflow & implicit truncation
        -fsanitize=float-divide-by-zero # Clang-only: float division by zero
        -fno-sanitize=unsigned-shift-base  # Allow shifting into sign bit
        -fno-omit-frame-pointer
        -g
      )
      target_link_options(IntegrationRunner PRIVATE
        -fsanitize=undefined
        -fsanitize=integer
        -fsanitize=float-divide-by-zero
      )
    else()
      message(STATUS "Enabling UBSan for IntegrationRunner (GCC: UBSan)")
      target_compile_options(IntegrationRunner PRIVATE
        -fsanitize=undefined
        -fno-omit-frame-pointer
        -g
      )
      target_link_options(IntegrationRunner PRIVATE
        -fsanitize=undefined
      )
    endif()
  endif()

  # Optional: Add test to CTest
  add_test(NAME integration_tests COMMAND IntegrationRunner)
  set_tests_properties(integration_tests PROPERTIES
    LABELS "integration;llama"
    # Real inference, not stubs: the suite decodes on an actual model for every
    # case, and the multimodal cases add image encodes on top. ~5 min on Metal,
    # several times that on a CPU-only runner. 180s killed runs that pass when
    # IntegrationRunner is invoked directly.
    TIMEOUT 1800
  )
endif()

# ===== BENCHMARK =====
# The engine-level benchmark: one binary, compiled against whichever llama.cpp
# the build directory holds, so a pin and its successor report the same items
# in the same units. See bench/README.md for the run and the stop rule.
if(LLOYAL_BUILD_BENCH)
  message(STATUS "Building the engine benchmark with real llama.cpp")
  add_executable(Bench bench/bench_main.cpp)
  lloyal_link_llama(Bench)
  target_compile_options(Bench PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/O2,-O2>)
endif()
