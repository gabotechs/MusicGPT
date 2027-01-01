---
name: tests
description: >-
  Guidelines and workflow for writing, updating, or auditing unit and
  integration tests in MusicGPT (`musicgpt`, `audiocpp`, `audiocpp-sys`). Use
  whenever adding tests, modifying behavior, or checking test coverage in this
  repository.
metadata:
  internal: true
---

# Writing Tests in MusicGPT

## 1. Encapsulation First

- Keep production visibility as narrow as possible (`private`, `pub(super)`,
  `pub(crate)`). **Never mark internals `pub` just to reach them from
  integration tests.**
- Match the test layer to the boundary being tested:
  - **Encapsulated internal module** → unit test at the bottom of that file.
  - **Public crate contract** → integration test under `tests/`.

## 2. Unit Tests (Encapsulated Modules)

Place unit tests at the bottom of the module in `#[cfg(test)] mod tests { ... }`.

- Exercise the module through the interface it exposes to its callers
  (`pub(crate)` / `pub(super)`), not private helpers or internal state.
- Use real collaborators by default. Only introduce a fake/stub at the lowest
  external boundary (for example, a local loopback HTTP server for Hugging Face
  downloads in `musicgpt/src/model_manager.rs`), never for your own modules.
- Keep each test focused on one behavior. **Never write tautological tests that
  just verify Rust or framework mechanics work** (trivial `match` arms,
  `Option::or` fallbacks, getters/constructors, or derived boilerplate) — test
  real invariants, parsing/encoding logic, I/O behavior, or end-to-end
  contracts.

## 3. Integration Tests (`tests/main.rs`)

All crates use `autotests = false` with a single `tests/main.rs` entrypoint so
Cargo links one integration test binary. Split integration tests by domain
(for example `models.rs`, `daemon.rs`, `generate.rs`, `ask.rs`, `extract.rs`
with shared helpers in `common.rs`), and wrap each test file in
`#[cfg(test)] mod tests { ... }`.

### `musicgpt`: CLI-Only Black-Box Integration Tests

`musicgpt/src/lib.rs` publicly exposes only `Args`,
`run(&Args) -> Result<RunReport, Box<dyn std::error::Error>>`, and the
structured runtime report types (`RunReport`, `StageMetric`, `RunOutcome`,
`LoadedModelMetric`).

- Drive `musicgpt` **exclusively** like a user running commands in a terminal:
  parse arguments with `Args::try_parse_from(...)` and execute
  `musicgpt::run(&args)`.
- **Isolate every test with `--home <tempdir>`** so parallel tests never touch
  `~/.musicgpt` or mutate process-global environment variables (`MUSICGPT_HOME`,
  `MUSICGPT_DAEMON_STATE`).
- **Assert on pretty-printed `RunReport` with `insta` (`EXPLAIN ANALYZE`
  contract)** — `RunReport`, `RunOutcome`, and `StageMetric` implement
  `fmt::Display` specifically so CLI integration tests can assert on full
  outcomes, ordered `stages` (`daemon.*`, `model.*`, `session.*`, `inference`,
  `output.*`, `models.*`), and errors using `insta::assert_snapshot!` (with
  `insta` filters redacting `<HOME>`, `<PORT>`, `<PID>`, and `<DURATION>`).
- If a test needs visibility into runtime behavior that `RunReport` does not
  expose yet, extend `RunReport` / `StageMetric` / `RunOutcome` (and their
  `Display` formatting) as part of the public contract rather than exposing
  internal modules.
- For daemon tests, run `daemon start --foreground` on a background thread via
  `run(&args)`, wait for readiness by polling `daemon status` through `run`, and
  stop cleanly via `daemon stop`.

```rust
let _guard = snapshot_settings(tmp.path()).bind_to_scope();
let parsed = Args::try_parse_from(["musicgpt", "--home", home, "daemon", "status"])?;
let report = musicgpt::run(&parsed)?;
assert_snapshot!(report, @"...");
```

### `audiocpp-sys` and `audiocpp`

- Lock binding parity where drift is likely: ABI/version checks, enum
  discriminants, NULL vs empty string handling, error status propagation,
  callback plumbing, and handle ownership/lifetimes.
- `cargo test -p audiocpp-sys` must pass out of the box without manually
  setting `LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, or `AUDIOCPP_LIB`.

## 4. Discipline & Verification

- Keep test helpers minimal and call the functions under test directly.
- Never cheat to make a failing test pass. If an upstream bug or missing model
  fixture prevents execution, mark the test `#[ignore = "reason"]`.
- Verify all crates with `cargo test --workspace` and ensure zero compiler
  warnings across both lib and test targets.
