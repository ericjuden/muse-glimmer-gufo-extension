# muse_glimmer: Muse-Glimmer-30B text generation on the GPU (HIP, gfx1151).
# No CPU provider exists in this extension; CPU code is test-only.

# ---- P1: scaffold ----------------------------------------------------------
gufo_extension_target(
  NAME gufo_muse_glimmer
  SOURCES src/muse_glimmer/provider.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_muse_glimmer_hip
  SOURCES
    src/muse_glimmer/provider.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
    # P4/P5 sources are added in their own blocks below.
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas roc::hipblaslt
)
# The Gufo SDK's HIP build finds these ROCm CMake packages (find_package
# hip/hipblas/hipblaslt); the manifest's packages field names only pkg-config
# modules, so the imported targets are checked here at configure. A missing one
# would otherwise fail only at generate time, with a generic CMake error.
if(TARGET gufo_muse_glimmer_hip)
  foreach(_muse_glimmer_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
    if(NOT TARGET ${_muse_glimmer_rocm})
      message(FATAL_ERROR "muse_glimmer: gufo_muse_glimmer_hip links ${_muse_glimmer_rocm}, "
        "which this Gufo SDK did not provide. Install ROCm HIP, hipBLAS and "
        "hipBLASLt and use a Gufo SDK whose HIP build found them.")
    endif()
  endforeach()
  target_compile_definitions(gufo_muse_glimmer_hip PRIVATE MUSE_GLIMMER_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_muse_glimmer_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_muse_glimmer_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
endif()

gufo_extension_target(
  NAME muse_glimmer_config_test
  SOURCES tests/config_test.cpp src/muse_glimmer/config.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_config_test)
  target_include_directories(muse_glimmer_config_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.config COMMAND muse_glimmer_config_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/config.json"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/generation_config.json")
  set_tests_properties(muse_glimmer.config PROPERTIES LABELS "muse_glimmer;cpu;metadata")
endif()

gufo_extension_target(
  NAME muse_glimmer_weight_map_test
  SOURCES
    tests/weight_map_test.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_weight_map_test)
  target_include_directories(muse_glimmer_weight_map_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.weight_map COMMAND muse_glimmer_weight_map_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.weight_map PROPERTIES
    LABELS "muse_glimmer;cpu;metadata")
  # The same binary checks the real shard headers when the model directory is
  # given (tests read GUFO_MUSE_GLIMMER_MODEL); without it, exit 77 = skipped.
  add_test(NAME muse_glimmer.weight_map_real COMMAND muse_glimmer_weight_map_test --real)
  set_tests_properties(muse_glimmer.weight_map_real PROPERTIES
    LABELS "muse_glimmer;cpu;metadata;real" SKIP_RETURN_CODE 77)
endif()
# ---- end P1 ----------------------------------------------------------------

# ---- P2: reference tooling and tokenizer (targets added by P2) -------------
# ---- end P2 ----------------------------------------------------------------

# ---- P3: CPU reference graph (test-only targets added by P3) ---------------
# ---- end P3 ----------------------------------------------------------------

# ---- P4: HIP text engine (sources, probe and GPU tests added by P4) --------
# ---- end P4 ----------------------------------------------------------------

# ---- P5: provider, runner and session (added by P5) ------------------------
# The shipped target gains the runner, session, generation, the engine factory
# (fails clearly without the HIP engine; there is no CPU engine), the image
# hook seam and, until packages P2 and P6 land, link stand-ins for the
# tokenizer and the image hook. P8 drops tokenizer_unavailable.cpp and
# image_hook_none.cpp and defines MUSE_GLIMMER_HAVE_HIP_ENGINE (P4's block).
if(TARGET gufo_muse_glimmer_hip)
  target_sources(gufo_muse_glimmer_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/runner.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/engine_factory.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/image_hook_none.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/tokenizer_unavailable.cpp"
  )
endif()

gufo_extension_target(
  NAME muse_glimmer_session_test
  SOURCES
    tests/session_test.cpp
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    src/muse_glimmer/config.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_session_test)
  target_include_directories(muse_glimmer_session_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.session COMMAND muse_glimmer_session_test)
  set_tests_properties(muse_glimmer.session PROPERTIES LABELS "muse_glimmer;cpu;session")
endif()
# ---- end P5 ----------------------------------------------------------------

# ---- P6: vision (added by P6) ----------------------------------------------
# ---- end P6 ----------------------------------------------------------------

# ---- P7: Jacobian lens, branch `lens` only (added by P7) -------------------
# ---- end P7 ----------------------------------------------------------------

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/hymemory-granite-LICENSE-Apache-2.0"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  DESTINATION share/licenses/gufo/extensions/muse_glimmer)
