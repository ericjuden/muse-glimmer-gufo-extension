# Parent: add_subdirectory(src/muse_glimmer/tokenizer-rs), then link
# muse_glimmer_hf_tokenizer together with tokenizer.cpp and gufo_ext_runtime.
# Prepare Cargo.lock dependencies explicitly before configure (or set
# CARGO_HOME to Nix's vendored dependency tree). Build never downloads.
# extension.json has no field for build tools, so configure checks the Rust
# toolchain and the locked sources offline and names what is missing.
find_program(MUSE_GLIMMER_CARGO cargo)
find_program(MUSE_GLIMMER_RUSTC rustc)
foreach(_muse_glimmer_tool IN ITEMS MUSE_GLIMMER_CARGO MUSE_GLIMMER_RUSTC)
  if(NOT ${_muse_glimmer_tool} OR NOT EXISTS "${${_muse_glimmer_tool}}")
    message(FATAL_ERROR "muse_glimmer builds its tokenizer from Rust sources and "
      "needs cargo and rustc (Rust 1.88 or newer); ${_muse_glimmer_tool} is "
      "'${${_muse_glimmer_tool}}'. Use Gufo's development shell (nix develop) or "
      "put a Rust toolchain on PATH, then rerun.")
  endif()
endforeach()
set(_muse_glimmer_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(_muse_glimmer_tokenizer_archive "${_muse_glimmer_cargo_dir}/release/libmuse_glimmer_tokenizer.a")
set(_muse_glimmer_cargo_flags --frozen)
# Cargo --frozen never downloads, so check before any compile that the locked
# crates.io packages were prepared. This only reads files and launches no
# process (the same check as the granite extension). A configured source
# replacement (Nix's vendored CARGO_HOME config, `cargo vendor`, a mirror) is
# trusted as is; cargo itself then reports anything it lacks.
if(NOT "$ENV{CARGO_HOME}" STREQUAL "")
  set(_muse_glimmer_cargo_home "$ENV{CARGO_HOME}")
else()
  set(_muse_glimmer_cargo_home "$ENV{HOME}/.cargo")
endif()
set(_muse_glimmer_cargo_replaced FALSE)
if(NOT "$ENV{CARGO_SOURCE_CRATES_IO_REPLACE_WITH}" STREQUAL "")
  set(_muse_glimmer_cargo_replaced TRUE)
endif()
# The configuration files cargo reads when run from this directory.
set(_muse_glimmer_cargo_configs
  "${_muse_glimmer_cargo_home}/config.toml" "${_muse_glimmer_cargo_home}/config")
set(_muse_glimmer_directory "${CMAKE_CURRENT_SOURCE_DIR}")
while(TRUE)
  list(APPEND _muse_glimmer_cargo_configs
    "${_muse_glimmer_directory}/.cargo/config.toml" "${_muse_glimmer_directory}/.cargo/config")
  get_filename_component(_muse_glimmer_parent "${_muse_glimmer_directory}" DIRECTORY)
  if("${_muse_glimmer_parent}" STREQUAL "" OR
     "${_muse_glimmer_parent}" STREQUAL "${_muse_glimmer_directory}")
    break()
  endif()
  set(_muse_glimmer_directory "${_muse_glimmer_parent}")
endwhile()
foreach(_muse_glimmer_config IN LISTS _muse_glimmer_cargo_configs)
  if(EXISTS "${_muse_glimmer_config}" AND NOT IS_DIRECTORY "${_muse_glimmer_config}")
    file(STRINGS "${_muse_glimmer_config}" _muse_glimmer_replace
      REGEX "^[ \t]*replace-with[ \t]*=")
    if(_muse_glimmer_replace)
      set(_muse_glimmer_cargo_replaced TRUE)
      break()
    endif()
  endif()
endforeach()
if(NOT _muse_glimmer_cargo_replaced)
  # Each [[package]] lists name, version and, for crates.io, its source.
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock" _muse_glimmer_lock
    REGEX "^(name|version|source) = ")
  set(_muse_glimmer_name "")
  set(_muse_glimmer_version "")
  set(_muse_glimmer_missing "")
  foreach(_muse_glimmer_line IN LISTS _muse_glimmer_lock)
    if(_muse_glimmer_line MATCHES "^name = \"([^\"]+)\"$")
      set(_muse_glimmer_name "${CMAKE_MATCH_1}")
      set(_muse_glimmer_version "")
    elseif(_muse_glimmer_line MATCHES "^version = \"([^\"]+)\"$")
      set(_muse_glimmer_version "${CMAKE_MATCH_1}")
    elseif(_muse_glimmer_line STREQUAL
             "source = \"registry+https://github.com/rust-lang/crates.io-index\""
           AND NOT "${_muse_glimmer_name}" STREQUAL ""
           AND NOT "${_muse_glimmer_version}" STREQUAL "")
      set(_muse_glimmer_crate "${_muse_glimmer_name}-${_muse_glimmer_version}")
      file(GLOB _muse_glimmer_found
        "${_muse_glimmer_cargo_home}/registry/cache/*/${_muse_glimmer_crate}.crate")
      if(NOT _muse_glimmer_found)
        file(GLOB _muse_glimmer_found
          "${_muse_glimmer_cargo_home}/registry/src/*/${_muse_glimmer_crate}/.cargo-ok")
      endif()
      if(NOT _muse_glimmer_found)
        list(APPEND _muse_glimmer_missing "${_muse_glimmer_crate}")
      endif()
    endif()
  endforeach()
  list(LENGTH _muse_glimmer_missing _muse_glimmer_missing_count)
  if(_muse_glimmer_missing_count GREATER 0)
    list(SUBLIST _muse_glimmer_missing 0 10 _muse_glimmer_shown)
    list(JOIN _muse_glimmer_shown ", " _muse_glimmer_shown)
    if(_muse_glimmer_missing_count GREATER 10)
      string(APPEND _muse_glimmer_shown ", ...")
    endif()
    message(FATAL_ERROR
      "muse_glimmer: ${_muse_glimmer_missing_count} crates.io packages locked in Cargo.lock "
      "are not prepared in ${_muse_glimmer_cargo_home}/registry: ${_muse_glimmer_shown}.\n"
      "The tokenizer builds offline by design (cargo --frozen). Prepare them "
      "once, from the extension's source directory (Cargo 1.78 or newer reads "
      "this version 4 lockfile):\n"
      "  RUSTC=${MUSE_GLIMMER_RUSTC} ${MUSE_GLIMMER_CARGO} fetch --locked "
      "--manifest-path src/muse_glimmer/tokenizer-rs/Cargo.toml\n"
      "(this configure read ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock), or "
      "configure a Cargo source replacement such as a vendored directory.")
  endif()
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
add_custom_command(
  OUTPUT "${_muse_glimmer_tokenizer_archive}"
  COMMAND "${CMAKE_COMMAND}" -E env CARGO_TARGET_DIR=${_muse_glimmer_cargo_dir}
          RUSTC=${MUSE_GLIMMER_RUSTC}
          CC=${CMAKE_C_COMPILER}
          CXX=${CMAKE_CXX_COMPILER}
          AR=${CMAKE_AR}
          CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=${CMAKE_C_COMPILER}
          RUSTFLAGS=-Crelocation-model=pic
          "${MUSE_GLIMMER_CARGO}" build --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --release ${_muse_glimmer_cargo_flags}
  DEPENDS Cargo.toml Cargo.lock src/lib.rs
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building the Muse-Glimmer tokenizer with cargo --frozen (offline; uses crates prepared by cargo fetch --locked or a vendored source)"
  VERBATIM)
add_custom_target(muse_glimmer_hf_tokenizer_build DEPENDS "${_muse_glimmer_tokenizer_archive}")
add_library(muse_glimmer_hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(muse_glimmer_hf_tokenizer PROPERTIES IMPORTED_LOCATION "${_muse_glimmer_tokenizer_archive}")
add_dependencies(muse_glimmer_hf_tokenizer muse_glimmer_hf_tokenizer_build)
find_package(Threads REQUIRED)
target_link_libraries(muse_glimmer_hf_tokenizer INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(muse_glimmer_hf_tokenizer INTERFACE m)
endif()
