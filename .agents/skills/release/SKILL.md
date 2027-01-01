---
name: release
description: >-
  Maintainer workflow for cutting and publishing a new release of MusicGPT
  (`audiocpp-sys`, `audiocpp`, `music-gpt`) to crates.io and GitHub Releases.
  Use when asked to release, publish a new version, or cut a GitHub release.
---

# Release MusicGPT

Internal release workflow for maintainers of `gabotechs/MusicGPT`.

Workspace crates are published in dependency order:

1. `audiocpp-sys` — FFI bindings to `audio.cpp`
2. `audiocpp` — safe Rust wrapper (depends on `audiocpp-sys`)
3. `music-gpt` — CLI binary `musicgpt` (depends on `audiocpp`)

Because `audiocpp-sys`/`audiocpp` and `music-gpt` are versioned independently,
confirm which crate(s) are being bumped before editing manifests.

## 1. Pre-flight & Quality Checks

1. Ensure the repo is on `main`, synced with `origin/main`, and has a clean
   working tree:

   ```sh
   git status -s
   git fetch origin
   git rev-list --left-right --count HEAD...origin/main
   ```

   If there are uncommitted changes or `main` is not synced with `origin/main`,
   stop and ask the user how to proceed.

2. Verify the latest CI run on `main` is green (covers macOS ARM, Linux x64, and
   Windows x64):

   ```sh
   gh run list -R gabotechs/MusicGPT --branch main --workflow ci.yml --limit 5
   ```

3. Run local checks and confirm every step passes:

   ```sh
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```

   Do not proceed if any check fails.

## 2. Determine Scope & Bump Versions

1. Inspect current versions in `audiocpp-sys/Cargo.toml`, `audiocpp/Cargo.toml`,
   and `music-gpt/Cargo.toml`, and inspect commits since the last tag:

   ```sh
   git describe --tags --abbrev=0 2>/dev/null || true
   git log <prev-tag>..HEAD --oneline
   ```

2. Confirm with the user which crate(s) to release and the target semver
   version(s) if not already specified (e.g. `patch`, `minor`, `major`, or an
   explicit version like `2.0.0-alpha.1`).
3. Update `[package].version` in each bumped crate's `Cargo.toml`. When bumping
   `audiocpp-sys` or `audiocpp`, also update the matching workspace
   path-dependency `version = "..."` in `audiocpp/Cargo.toml` and/or
   `music-gpt/Cargo.toml`.
4. Refresh `Cargo.lock` and dry-run packaging:

   ```sh
   cargo check --workspace
   cargo package --locked -p audiocpp-sys
   cargo package --locked --no-verify -p audiocpp
   cargo package --locked --no-verify -p music-gpt
   ```

   `--no-verify` is needed for `audiocpp` and `music-gpt` whenever their newly
   bumped workspace dependency is not yet live on crates.io; omit `--no-verify`
   for crates whose dependencies are already published.

5. Commit the version bump(s) and `Cargo.lock`, then push `main` to `origin`:

   ```sh
   git add audiocpp-sys/Cargo.toml audiocpp/Cargo.toml music-gpt/Cargo.toml Cargo.lock
   git commit -m "Release v<version>"
   git push origin main
   ```

   For standalone `audiocpp-sys` or `audiocpp` releases without `music-gpt`, use
   a crate-specific commit message (e.g. `Release audiocpp v<version>`).

## 3. Publish to crates.io (Dependency Order)

1. Ensure Cargo is authenticated with crates.io. Never ask the user to paste a
   crates.io token into chat — if credentials are missing or `cargo publish`
   fails with an auth error, ask the user to run `cargo login` interactively in
   a terminal.
2. Publish crates in strict order (`audiocpp-sys` → `audiocpp` → `music-gpt`),
   skipping versions already published on crates.io and waiting for each
   upstream crate to appear in the index before publishing its dependents:

   ```sh
   for crate in audiocpp-sys audiocpp music-gpt; do
     version="$(cargo metadata --no-deps --format-version 1 | jq -r --arg name "$crate" '.packages[] | select(.name == $name) | .version')"
     if curl -fsS -A "musicgpt-release" "https://crates.io/api/v1/crates/${crate}/${version}" >/dev/null 2>&1; then
       echo "Skipping ${crate} v${version} (already published on crates.io)"
       continue
     fi

     cargo publish --locked -p "${crate}"

     if [[ "$crate" != "music-gpt" ]]; then
       for _ in $(seq 1 30); do
         if curl -fsS -A "musicgpt-release" "https://crates.io/api/v1/crates/${crate}/${version}" >/dev/null 2>&1; then
           sleep 5
           break
         fi
         sleep 3
       done
     fi
   done
   ```

3. Verify every newly published version is live on crates.io:

   ```sh
   curl -fsS -A "musicgpt-release" "https://crates.io/api/v1/crates/<crate>/<version>" >/dev/null
   ```

## 4. Tag & Create GitHub Release

1. Find the previous release tag (if any) and collect commits since it:

   ```sh
   git describe --tags --abbrev=0 2>/dev/null || true
   git log <prev-tag>..HEAD --pretty=format:"- %s (%h)"
   ```

2. Draft concise, human-readable release notes grouped by category
   (**Features**, **Fixes**, **Maintenance**), listing the published crate
   versions and the install command:
   - Stable: `cargo install music-gpt`
   - Prerelease: `cargo install music-gpt --version <version>`

3. Create and push the annotated tag, then publish the GitHub Release (add
   `--prerelease` when `<version>` contains a prerelease suffix such as
   `-alpha.0`, `-beta.1`, or `-rc.1`):

   ```sh
   git tag -a v<version> -m "Release v<version>"
   git push origin v<version>
   gh release create v<version> -R gabotechs/MusicGPT --title "v<version>" --notes "<release-notes>"
   ```

   Reserve `v<version>` tags and GitHub Releases for `music-gpt` releases. For
   standalone `audiocpp-sys` or `audiocpp` releases, use crate-prefixed tags
   (e.g. `audiocpp-v<version>`) if tagging.

4. Report the published crates.io URLs
   (`https://crates.io/crates/<crate>/<version>`) and the GitHub Release URL
   back to the user.
