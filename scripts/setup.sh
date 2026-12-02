#!/usr/bin/env bash
# Builds the patched, headless-capable Wesnoth used by Wesnoth Bench (Ubuntu 24.04), and installs the harness.
set -euo pipefail
cd "$(dirname "$0")/.."
SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null; then SUDO=sudo; fi
$SUDO apt-get update -qq
$SUDO apt-get install -y libboost-all-dev libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev \
  libpango1.0-dev libcairo2-dev libfontconfig-dev libvorbis-dev libssl-dev libcurl4-openssl-dev libbz2-dev \
  zlib1g-dev libreadline-dev ninja-build pkg-config cmake g++ git python3-venv
if [ ! -d wesnoth ]; then
  git clone --depth 1 --branch 1.18.8 https://github.com/wesnoth/wesnoth.git wesnoth
  (cd wesnoth && git submodule update --init --recursive --depth 1 && git apply ../patches/wesnoth-1.18.8-bench.patch)
fi
cmake -S wesnoth -B wesnoth/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SERVER=OFF -DENABLE_NLS=OFF \
  -DENABLE_TESTS=OFF -DENABLE_NOTIFICATIONS=OFF -DENABLE_DESKTOP_ENTRY=OFF -DENABLE_APPDATA_FILE=OFF
ninja -C wesnoth/build wesnoth
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -e ".[vision]"
echo "built: wesnoth/build/wesnoth; harness installed in .venv (source .venv/bin/activate)"
