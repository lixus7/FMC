#!/usr/bin/env bash
# Download the public code that the benchmark builds on, at the commits used in the paper, into benchmark/public/.
# Diffusion-TS (MIT) also provides the TS2Vec encoder of the C-FID. TransFusion is under Apache 2.0. PaD-TS has no
# license file, so this repository does not redistribute it.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p public && cd public
get() {
  [ -d "$1" ] || git clone --quiet "$2" "$1"
  git -C "$1" checkout --quiet "$3"
  echo "$1 at $(git -C "$1" rev-parse --short HEAD)"
}
get Diffusion-TS https://github.com/Y-debug-sys/Diffusion-TS.git 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5
get PaD-TS https://github.com/wmd3i/PaD-TS.git 4ec60058b32d0731d729c046c36aecdb3ae0e471
get TransFusion https://github.com/fahim-sikder/TransFusion.git 7be6389a083152dfe7067198bc797b3f8bcfd8f9
