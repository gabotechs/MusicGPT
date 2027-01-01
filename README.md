# MusicGPT

Generate, analyze, and separate music locally from the command line using [`audio.cpp`](https://github.com/0xShug0/audio.cpp) — no Python, PyTorch, or manual model setup required.

- **Text-to-music & remixing** — generate WAV audio from prompts, lyrics, or reference clips, with live stdout streaming for real-time models.
- **Audio Q&A (`musicgpt ask`)** — describe instruments, tempo, structure, mood, or transcribe speech in a `.wav` file.
- **Stem & sound extraction (`musicgpt extract`)** — isolate any described instrument or sound (plus optional residual) with time slicing and temporal anchors.
- **Warm background daemon** — automatically keeps models loaded in memory between commands for fast repeat runs.

## Use with an AI agent

Install the MusicGPT [agent skill](https://github.com/gabotechs/MusicGPT/blob/main/.agents/skills/musicgpt/SKILL.md) to let your coding agent (Claude Code, Codex, Cursor, etc.) install `musicgpt`, pick models, generate or remix music, analyze audio, and extract stems directly:

```sh
npx skills add gabotechs/MusicGPT
```

## Install

Requires Rust 1.95+.

```sh
cargo install musicgpt
```

On macOS Apple Silicon, Metal acceleration is enabled automatically. On Linux x64 and Windows x64, opt into GPU backends with Cargo features:

```sh
# NVIDIA CUDA (requires CUDA 12.8 runtime on Linux, CUDA 12.4 on Windows)
cargo install musicgpt --features cuda

# Vulkan
cargo install musicgpt --features vulkan
```

On first run, MusicGPT automatically downloads the prebuilt `audio.cpp` runtime library into your OS cache directory and fetches the requested GGUF model checkpoint from Hugging Face into `~/.musicgpt/models`.

### Supported platforms

| Platform | Prebuilt `audio.cpp` backend |
| --- | --- |
| macOS Apple Silicon (`aarch64`) | Metal (default) |
| macOS Intel (`x86_64`) | CPU (default) |
| Linux `x86_64` (glibc) | CPU (default), CUDA (`--features cuda`), Vulkan (`--features vulkan`) |
| Linux `aarch64` (glibc) | CPU (default) |
| Windows `x86_64` | CPU (default), CUDA (`--features cuda`), Vulkan (`--features vulkan`) |

On other platforms (such as musl Linux or custom builds), build `audio.cpp` from source and point `AUDIOCPP_LIB` at the shared library path.

## Usage

### Generate music

```sh
# Write a 15-second track to lofi.wav
musicgpt "warm lofi hip hop beat" --secs 15 -o lofi.wav

# Stream live audio directly into ffplay (stdout is used automatically when piped)
musicgpt "disco funk" --model magenta-rt2-small --secs 20 | ffplay -autoexit -

# Remix or condition on an existing WAV file (or `-` for stdin)
musicgpt "ambient synth remix" --audio input.wav --strength 0.6 -o remix.wav

# Generate full songs with vocals and lyrics
musicgpt "indie synth pop" \
  --model ace-music-v1-flash \
  --lyrics "[verse]\nNeon lights in the rain" \
  --secs 20 \
  --low-mem
```

Useful flags: `--model`, `--secs` (default `10`), `-o/--output` (`-` for stdout, `musicgpt-generated.wav` on a TTY), `-a/--audio`, `--strength` (`0.0`–`1.0`, default `0.5`), `--lyrics`, `--seed`, `--backend` (`best|cpu|metal|cuda|vulkan`), `--low-mem`, `-v/--verbose`.

### Ask questions about audio

```sh
musicgpt ask song.wav "What instruments, genre, and mood are in this track?"

# Detailed music analysis from stdin
cat song.wav | musicgpt ask - "Break down the tempo and song structure" --model music-flamingo-2601
```

### Extract instruments and sounds

```sh
# Isolate drums into drums.wav
musicgpt extract song.wav "drums" -o drums.wav

# Extract vocals and also save the residual instrumental
musicgpt extract song.wav "vocals" -o vocals.wav --residual instrumental.wav

# Slice a window and guide separation with positive (+) / negative (-) time anchors
musicgpt extract song.wav "synth lead" \
  --start 12.5 --end 20.0 \
  --anchor +0.5..2.0 --anchor -3.0..4.5 \
  --model sam-audio-base \
  -o synth.wav
```

### Manage models

```sh
# List all built-in models, sizes, capabilities, and installed/default status
musicgpt models

# Set a default model (omit the model name in a terminal to open an interactive picker)
musicgpt models default magenta-rt2-small
```

### Background daemon

Inference commands auto-spawn a local loopback HTTP daemon that keeps models warm in memory (10-minute idle keep-alive, 1 resident model slot by default):

```sh
musicgpt daemon status
musicgpt daemon start --max-models 2 --keep-alive 1800
musicgpt daemon unload
musicgpt daemon stop
```

## Built-in models

| Task | Model slug | Size | Notes |
| --- | --- | --- | --- |
| Generate | `stable-audio-3-small` *(default)* | ~1.7 GB | Fast 8-step diffusion, 44.1 kHz stereo, audio-prompt |
| Generate | `stable-audio-3-medium` | ~3.6 GB | Higher-fidelity Stable Audio 3, audio-prompt |
| Generate | `magenta-rt2-small` | ~1.3 GB | Lightweight 230M real-time streaming, 48 kHz stereo |
| Generate | `magenta-rt2-base` | ~3.7 GB | 2.4B real-time streaming, 48 kHz stereo |
| Generate | `ace-music-v1-flash` | ~4.9 GB | Full songs with vocals, streaming, lyrics |
| Generate | `ace-step-1.5-turbo` | ~6.2 GB | Multilingual full-song generation, vocals & cover mode |
| Ask | `audio-flamingo-next` *(default)* | ~5.5 GB | General audio/music/speech Q&A & transcription (non-commercial) |
| Ask | `music-flamingo-2601` | ~9.3 GB | Music-specialized Q&A for harmony & structure (non-commercial) |
| Extract | `sam-audio-small` *(default)* | ~2.4 GB | Fast prompt-conditioned sound separation, 48 kHz mono |
| Extract | `sam-audio-base` | ~3.1 GB | Higher-accuracy sound separation |
| Extract | `sam-audio-large` | ~5.0 GB | Largest SAM Audio model for complex mixes |

## License

[MIT](LICENSE)
