# Third-party notices

This repository's own code is under the MIT License (`LICENSE`). It uses the
following third-party material, none of which is relicensed by it.

| Material | Where | Licence | How it is used |
|---|---|---|---|
| [screenpipe](https://github.com/mediar-ai/screenpipe), tag `app-v2.5.27` (commit `54ecdf8d`) | fetched into `capture/screenpipe` by `capture/fetch-screenpipe.sh`; not redistributed here | MIT, Copyright (c) 2024-2026 louis030195. Upstream's `ee/` folder has its own licence and is neither built nor used | the capture layer; `capture/screenpipe.patch` holds our modifications, offered under the same MIT terms |
| AMI, QMSum, MeetingBank | not in this repository and not downloaded by it; the loaders in `services/memory/memory/datasource/` read a local copy if one is supplied | CC BY 4.0, MIT, CC BY-NC-SA 4.0 | offline evaluation of the memory pipeline, not reported in the paper |
| Python and Rust dependencies | `pyproject.toml`, `uv.lock`, `Cargo.toml`, `Cargo.lock`, `package.json` of each package | each under its own licence | installed at build time |

The people, companies and addresses that appear in prompts and tests are
fictional.
