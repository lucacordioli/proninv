# Build environment for the screenpipe capture layer (capture/screenpipe,
# fetched at the MIT tag app-v2.5.27 and patched by
# capture/fetch-screenpipe.sh).
#
# We never install Rust locally for this project; every build/check runs
# inside this container via docker compose. Base image version matches
# capture/screenpipe/rust-toolchain.toml exactly.
FROM rust:1.93.1-bookworm

# System libraries screenpipe's own devcontainer (.devcontainer/Dockerfile)
# installs to compile the Rust workspace, trimmed of GUI/E2E-test-only
# packages (webkit2gtk, tauri-driver, xvfb, bun, ...) since we only need
# `cargo check`/`cargo build` on the capture crates, not the Tauri app shell.
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    ffmpeg \
    tesseract-ocr \
    clang \
    cmake \
    libavformat-dev \
    libavfilter-dev \
    libavdevice-dev \
    libssl-dev \
    libtesseract-dev \
    libxdo-dev \
    libsdl2-dev \
    libclang-dev \
    libxtst-dev \
    libx11-dev \
    libxext-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxi-dev \
    libgl1-mesa-dev \
    libasound2-dev \
    libpulse-dev \
    pkg-config \
    libsqlite3-dev \
    sqlite3 \
    libbz2-dev \
    zlib1g-dev \
    libonig-dev \
    libsamplerate-dev \
    libwebrtc-audio-processing-dev \
    librsvg2-dev \
    libopenblas-dev \
    libpipewire-0.3-dev \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
