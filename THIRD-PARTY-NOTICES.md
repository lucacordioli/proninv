# Third-party notices

This repository's own code is under the MIT License (`LICENSE`). It uses the
following third-party material, none of which is relicensed by it.

| Material | Where | Licence | How it is used |
|---|---|---|---|
| [screenpipe](https://github.com/mediar-ai/screenpipe), tag `app-v2.5.27` (commit `54ecdf8d`) | fetched into `capture/screenpipe` by `capture/fetch-screenpipe.sh`; not redistributed here | MIT, Copyright (c) 2024-2026 louis030195. Upstream's `ee/` folder has its own licence and is neither built nor used | the capture layer; `capture/screenpipe.patch` holds our modifications, offered under the same MIT terms |
| Python and Rust dependencies | `pyproject.toml`, `constraints.txt`, `Cargo.toml`, `Cargo.lock` of each package; `apps/proninv/python/requirements.txt` | each under its own licence | installed at build time |
| ffmpeg, Ollama, the Whisper, voice-activity and speaker models, the local language models (Gemma 3, Llama 3.2, Qwen 3) | downloaded by `apps/proninv/scripts/build-bundle.sh` when the desktop application is built (versions and digests in `apps/proninv/scripts/versions.env`; the local language models by their registry manifests in `apps/proninv/scripts/ollama-manifests/`); not redistributed here | each under its own licence or terms of use (the ffmpeg build is GPL) | bundled into the application that the build produces |

The people, companies and addresses that appear in prompts and tests are
fictional.
