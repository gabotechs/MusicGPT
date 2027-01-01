---
name: musicgpt
description: >-
  Install and use the local `musicgpt` CLI (`audio.cpp`) to generate `.wav`
  music/audio from prompts, lyrics, or reference audio; analyze or transcribe
  audio (`musicgpt ask`); isolate stems/sounds (`musicgpt extract`); and manage
  models and the background daemon. Use when installing MusicGPT or generating,
  remixing, inspecting, or separating local audio.
license: MIT
---

# MusicGPT

Local CLI for music/audio generation, audio Q&A (`ask`), and sound/stem
extraction (`extract`), powered by `audio.cpp` with no Python runtime.

## 1. Install

Check whether `musicgpt` v2+ is on `PATH`:

```sh
musicgpt --version
```

If missing (or an older 0.x build without `models`/`ask`/`extract`/`daemon`),
install with Cargo (requires **Rust 1.95+**):

```sh
# macOS Apple Silicon gets Metal automatically; CPU elsewhere
cargo install musicgpt

# Optional GPU backends (Linux x64 and Windows x64)
cargo install musicgpt --features cuda    # Linux CUDA 12.8 / Windows CUDA 12.4
cargo install musicgpt --features vulkan
```

Add `--force` to upgrade an existing install. On first run, `musicgpt`
downloads the prebuilt `audio.cpp` runtime library automatically (on
unsupported platforms like musl Linux, build `0xShug0/audio.cpp` from source
and point `AUDIOCPP_LIB` at the shared library).

## 2. Commands

Run `musicgpt <subcommand> --help` for full flags and `musicgpt models` for
all model slugs, sizes, capabilities, installed/default status, and examples.

- **`musicgpt "<prompt>" -o <file.wav>`** — Generate music or audio from text,
  optional `--lyrics` (vocals), or `--audio` (remix/cover conditioning).
  Supports real-time stdout streaming on streaming models (`musicgpt --help`).
- **`musicgpt ask <audio.wav | -> [question]`** — Ask perceptual questions
  about an audio clip (instruments, genre, mood, structure) or transcribe
  speech/lyrics, printing the answer to stdout (`musicgpt ask --help`).
- **`musicgpt extract <audio.wav | -> "<sound>" -o <file.wav>`** — Isolate a
  described instrument or sound from a mix, with optional `--residual`
  (everything else), time slicing, and temporal anchors (`musicgpt extract --help`).
- **`musicgpt models [list | default [model]]`** — List built-in models with
  sizes, capabilities, installed status, and usage examples, or persist default
  models per task (`musicgpt models --help`).
- **`musicgpt daemon [status | start | unload | stop]`** — Inspect or control
  the auto-spawned background daemon that keeps models warm in memory between
  commands, or unload models to free RAM/VRAM (`musicgpt daemon --help`).

## 3. Agent Gotchas & Best Practices

- **Always pass `-o <file.wav>`** for generation and `musicgpt extract`. In
  non-TTY shells (agent shells/pipes), omitting `-o` writes raw WAV bytes to
  stdout.
- **Mind model downloads (1.3–9.3 GB):** Check `musicgpt models` first. Models
  auto-download from Hugging Face into `~/.musicgpt/models` (`$MUSICGPT_HOME`
  or `--home`) on first use — prefer models marked `(installed)` when suitable,
  or confirm before pulling a large new checkpoint.
- **Run sequentially:** Inference commands auto-spawn a local daemon that runs
  one job at a time (1 resident model slot by default). Use
  `musicgpt daemon unload` or `musicgpt daemon stop` to free RAM/VRAM.
- **WAV-only inputs:** Pass `.wav` files or `-` for stdin. For other formats,
  transcode on the fly:
  `ffmpeg -v error -i input.mp3 -f wav - | musicgpt ask - "Describe this track."`
- **Memory & prompting:** Pass `--low-mem` on larger models (`ace-*`,
  `sam-audio-large`) if memory is tight. For clean stems/instrumentals, include
  negative constraints (e.g. `"no vocals"`, `"no drums"`). For exact numeric
  audio metrics (loudness, sample rate, BPM, pitch), pair `musicgpt ask` with
  `ffprobe`/`ffmpeg` or a DSP tool.
