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
# ---- end P5 ----------------------------------------------------------------

# ---- P6: vision (added by P6) ----------------------------------------------
# Image input for the HIP provider: CPU preprocessing (vision/image.cpp), the
# BF16 vision tower on the device (vision/vision.hip) and the session hook
# (vision/session_hook.cpp, P5's ImageHook seam). Switch it off with
# -DMUSE_GLIMMER_IMAGE_INPUT=OFF (or by changing the default below for an SDK
# install): the provider then links none of these sources, reports
# supports_vision = false and refuses image parts; text is unchanged
# (docs/RECIPES.md, "Text-only build"). The vision tests below are built either
# way: every target extension.json declares must be defined.
option(MUSE_GLIMMER_IMAGE_INPUT "Muse-Glimmer image input (vision tower on the GPU)" ON)
set(_muse_glimmer_root "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer")
set(_muse_glimmer_vision_cpu
  "${_muse_glimmer_root}/vision/geometry.cpp"
  "${_muse_glimmer_root}/vision/plan.cpp"
  "${_muse_glimmer_root}/vision/image.cpp"
  "${_muse_glimmer_root}/vision/image_prompt.cpp"
  "${_muse_glimmer_root}/vision/weights.cpp")
set(_muse_glimmer_vision_device
  "${_muse_glimmer_root}/vision/vision_ops.hip"
  "${_muse_glimmer_root}/vision/vision.hip")
set(_muse_glimmer_model_cpu
  "${_muse_glimmer_root}/config.cpp"
  "${_muse_glimmer_root}/safetensors.cpp"
  "${_muse_glimmer_root}/model_files.cpp")

if(TARGET gufo_muse_glimmer_hip AND MUSE_GLIMMER_IMAGE_INPUT)
  target_sources(gufo_muse_glimmer_hip PRIVATE
    ${_muse_glimmer_vision_cpu} ${_muse_glimmer_vision_device})
  target_compile_definitions(gufo_muse_glimmer_hip PRIVATE MUSE_GLIMMER_IMAGE_INPUT=1)
  # With P5's seam present (after integration) the vision hook replaces P5's
  # link stand-in image_hook_none.cpp; before it, nothing calls the hook.
  if(EXISTS "${_muse_glimmer_root}/image_hook.hpp")
    get_target_property(_muse_glimmer_hip_sources gufo_muse_glimmer_hip SOURCES)
    list(REMOVE_ITEM _muse_glimmer_hip_sources "${_muse_glimmer_root}/image_hook_none.cpp")
    set_property(TARGET gufo_muse_glimmer_hip PROPERTY SOURCES ${_muse_glimmer_hip_sources})
    target_sources(gufo_muse_glimmer_hip PRIVATE "${_muse_glimmer_root}/vision/session_hook.cpp")
  endif()
endif()

gufo_extension_target(
  NAME muse_glimmer_image_test
  SOURCES
    tests/vision/image_test.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_image_test)
  target_include_directories(muse_glimmer_image_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.image COMMAND muse_glimmer_image_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.image PROPERTIES LABELS "muse_glimmer;cpu;vision")
endif()

# Test-only FP32 CPU reference of the tower (tests/vision/vision_reference.cpp):
# never part of a shipped target.
gufo_extension_target(
  NAME muse_glimmer_vision_reference_tiny_test
  SOURCES
    tests/vision/vision_reference_tiny_test.cpp
    tests/vision/vision_reference.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_vision_reference_tiny_test)
  target_include_directories(muse_glimmer_vision_reference_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.vision_reference_tiny COMMAND muse_glimmer_vision_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.vision_reference_tiny PROPERTIES
    LABELS "muse_glimmer;cpu;vision")
endif()

# Device tower tests (docs/RECIPES.md, "Vision tests"). V3 needs the text engine; the
# integration (P8) turns MUSE_GLIMMER_GPU_VISION_ENGINE on and links it.
option(MUSE_GLIMMER_GPU_VISION_ENGINE "Link the text engine into muse_glimmer.gpu.vision_v3" OFF)
gufo_extension_target(
  NAME muse_glimmer_gpu_vision_test
  SOURCES
    tests/vision/gpu_vision_test.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_vision_device}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
)
if(TARGET muse_glimmer_gpu_vision_test)
  target_include_directories(muse_glimmer_gpu_vision_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(muse_glimmer_gpu_vision_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  if(MUSE_GLIMMER_GPU_VISION_ENGINE)
    target_compile_definitions(muse_glimmer_gpu_vision_test PRIVATE MUSE_GLIMMER_GPU_VISION_ENGINE=1)
  endif()
  add_test(NAME muse_glimmer.gpu.vision_tiny COMMAND muse_glimmer_gpu_vision_test tiny
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  add_test(NAME muse_glimmer.gpu.vision COMMAND muse_glimmer_gpu_vision_test v2)
  add_test(NAME muse_glimmer.gpu.vision_v3 COMMAND muse_glimmer_gpu_vision_test v3)
  set_tests_properties(muse_glimmer.gpu.vision_tiny muse_glimmer.gpu.vision
    muse_glimmer.gpu.vision_v3 PROPERTIES
    LABELS "muse_glimmer;gpu;vision;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end P6 ----------------------------------------------------------------

# ---- P7: Jacobian lens, branch `lens` only (added by P7) -------------------
# ---- end P7 ----------------------------------------------------------------

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/hymemory-granite-LICENSE-Apache-2.0"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  DESTINATION share/licenses/gufo/extensions/muse_glimmer)
