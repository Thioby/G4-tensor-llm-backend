#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
    echo "ERROR: Set ANDROID_NDK_HOME before building."
    exit 1
fi

BUILD_DIR="${BUILD_DIR:-build-android}"
ENABLE_SVE2="${P10A_ENABLE_SVE2:-OFF}"

cmake -S . -B "$BUILD_DIR" \
    -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-35 \
    -DCMAKE_BUILD_TYPE=Release \
    -DP10A_ENABLE_SVE2="$ENABLE_SVE2"

cmake --build "$BUILD_DIR" -j
echo "Built successfully in $BUILD_DIR (p10a_calib, p10a_test)."
