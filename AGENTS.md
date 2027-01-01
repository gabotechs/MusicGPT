# Contributing to MusicGPT: Guide for LLM Agents

This document provides instructions for LLM agents contributing to MusicGPT and
its native binding crates.

## Architecture

This repository is organized as a Cargo workspace:

- `audiocpp-sys`: thin Rust FFI wrapper on top of https://github.com/0xShug0/audio.cpp
  (`include/audiocpp.h`). It uses `cxx` to bind to the upstream C ABI and aims to
  be an exact 1:1 mechanical mirror of the upstream header. Keep this crate simple
  and very thin — strictly plumbing, zero API design.
- Higher-level safe Rust wrapper crates and the MusicGPT CLI sit on top of
  `audiocpp-sys` in separate workspace members.

## Contributing code

- Keep the code simple and concise. Less code is better. If you produce a large
  amount of boilerplate, iterate to simplify it.
- Do not add comments that merely restate what is obvious in the code. Comment
  only non-obvious invariants, lifetimes, or `cxx` limitations.
- Do not reinvent the wheel. `audiocpp-sys` is strictly a plumbing layer on top of
  `audio.cpp` so its C ABI is callable from Rust.
- Document every public entity briefly and concisely. Quality beats quantity.
- During build, `audiocpp-sys/build.rs` downloads the pinned prebuilt `audio.cpp`
  C API archive into `OUT_DIR` (under `target/`). You can inspect the exact
  upstream header used by the current build with:
  `find target/ -path "*/audiocpp-sys-*/out/audiocpp/include/audiocpp.h" | head -1`

### `audiocpp-sys`: The Thin Wrapper Layer

**CRITICAL: This crate must be a 1:1 mapping to `audio.cpp`'s C API (`audiocpp.h`) with ZERO opinions.**

Rules for `audiocpp-sys`:

- **NO type conversions** — if `audiocpp.h` returns an `int`, `audiocpp_status`,
  or borrowed slice, expose that exact type/shape.
- **NO switch statements or policy logic** — do not interpret task names, options,
  or status codes; pass them straight through to the caller.
- **NO API design** — expose exactly what `audiocpp.h` provides, nothing more.
- **NO helper/convenience functions** — do not invent builders, presets, defaults,
  or merged workflows.
- **NO value judgments** — do not decide what is "better" for the caller.
- **Preserve upstream naming and shape** — keep function names, parameter order,
  nullable parameters, enum variants/discriminants, and return/error behavior
  aligned with `audiocpp.h`.

Mandatory parity gate for every `audiocpp-sys` change:

1. Start from the exact `include/audiocpp.h` header used by this build:
   `find target/ -path "*/audiocpp-sys-*/out/audiocpp/include/audiocpp.h" | head -1`.
   Do not rely on memory, docs, or other releases.
2. Identify the upstream C declaration before writing Rust or bridge code. The
   sys API must preserve the upstream shape: function name, parameter order,
   required vs nullable parameters, enum values, return type, ownership, borrowed
   lifetimes, and `audiocpp_status` error behavior.
3. Do not drop upstream parameters in sys. If `audiocpp.h` accepts an option map,
   backend config, impl string, flags, or out-parameters, sys must expose them.
   Default-only convenience belongs in a higher-level crate, never in `audiocpp-sys`.
4. Do not collapse upstream return shapes. Preserve `audiocpp_status` codes
   directly rather than flattening them into opaque string errors.
5. If `cxx` cannot expose an upstream C type directly (such as opaque handles,
   `audiocpp_result**` batch arrays, nullable `const char*`, or C function-pointer
   callbacks), add the smallest mechanical wrapper or bridge container needed. It
   must map directly to the upstream type's fields, ownership, and lifetime, and
   add zero convenience behavior.
6. Every enum exposed by sys must be numerically aligned with `audiocpp.h` and
   locked with compile-time `static_assert` checks in C++.
7. Tests should lock binding parity where drift is likely: ABI/version checks,
   enum discriminants, NULL vs empty string handling, error status propagation,
   callback plumbing, and handle ownership/lifetimes. Do not add fluff tests that
   only restate local helpers.
8. If a perfect upstream-shaped binding is impossible, document the `cxx`
   limitation in code and keep the deviation minimal and mechanical.

The thin wrapper should only:

1. Handle the Rust ↔ C/C++ FFI boundary (using `cxx`)
2. Wrap/unwrap opaque C handles via RAII (`UniquePtr`)
3. Convert between Rust slices/strings and C pointers/lengths
4. Forward calls and return `audiocpp_status` / outputs verbatim

ALL ergonomic wrappers, builders, error conversions, and higher-level API design
belong outside `audiocpp-sys`.

### Contributing tests

- Add focused, single-scenario integration tests under `tests/` wired through a
  single `tests/main.rs` entrypoint (`autotests = false`) so Cargo compiles one
  test binary. Keep test helpers minimal and call the `ffi::*` functions under
  test directly.
- Do not cheat to make a failing test pass; if an upstream issue or missing model
  fixture prevents execution, `#[ignore]` it with a clear reason.
- Running `cargo test -p audiocpp-sys` must work without manually setting
  `LD_LIBRARY_PATH` or `DYLD_LIBRARY_PATH`. If those are needed, fix
  `audiocpp-sys/build.rs`.
