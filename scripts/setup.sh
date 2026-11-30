#!/usr/bin/env bash
# Builds the patched, headless-capable Wesnoth used by Wesnoth Bench (Ubuntu 24.04).
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt-get update -qq || apt-get update -qq
(sudo apt-get install -y || apt-get install -y) libboost-all-dev libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev \
  libpango1.0-dev libcairo2-dev libfontconfig-dev libvorbis-dev libssl-dev libcurl4-openssl-dev libbz2-dev \
  zlib1g-dev libreadline-dev ninja-build pkg-config cmake g++
if [ ! -d wesnoth ]; then
  git clone --depth 1 --branch 1.18.8 https://github.com/wesnoth/wesnoth.git wesnoth
  (cd wesnoth && git submodule update --init --recursive --depth 1 && git apply ../patches/wesnoth-1.18.8-bench.patch)
fi
cmake -S wesnoth -B wesnoth/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SERVER=OFF -DENABLE_NLS=OFF \
  -DENABLE_TESTS=OFF -DENABLE_NOTIFICATIONS=OFF -DENABLE_DESKTOP_ENTRY=OFF -DENABLE_APPDATA_FILE=OFF
ninja -C wesnoth/build wesnoth
pip install anthropic
echo "built: wesnoth/build/wesnoth"
