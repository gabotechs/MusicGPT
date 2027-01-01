# MusicGPT v2

A minimal local music generation CLI built on top of [`audio.cpp`](https://github.com/0xShug0/audio.cpp).

## Workspace

- `audiocpp-sys` — low-level 1:1 `cxx` FFI bindings to `audio.cpp`'s C ABI (`include/audiocpp.h`).

## Development

```bash
cargo test --workspace
```
