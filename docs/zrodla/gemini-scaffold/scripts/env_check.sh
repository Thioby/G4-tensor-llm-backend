#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/3] Host Toolchain Check ==="
if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
    echo "ERROR: ANDROID_NDK_HOME is not set."
    echo "Example: export ANDROID_NDK_HOME=\$HOME/Library/Android/sdk/ndk/28.0.13004108"
    exit 1
fi
echo "NDK:   $ANDROID_NDK_HOME"
command -v cmake >/dev/null && cmake --version | head -n 1 || { echo "ERROR: cmake missing"; exit 1; }
command -v adb   >/dev/null && adb version | head -n 1     || { echo "ERROR: adb missing"; exit 1; }
command -v python3 >/dev/null && python3 --version         || { echo "ERROR: python3 missing"; exit 1; }

echo ""
echo "=== [2/3] Connected Pixel 10a Device Check ==="
adb devices
MODEL=$(adb shell getprop ro.product.model | tr -d '\r')
SOC=$(adb shell getprop ro.hardware | tr -d '\r')
API=$(adb shell getprop ro.build.version.sdk | tr -d '\r')
PAGESZ=$(adb shell getconf PAGESIZE | tr -d '\r')
echo "Device: $MODEL | Hardware: $SOC | Android API: $API | Page Size: $PAGESZ bytes"

echo ""
echo "=== [3/3] Tensor G4 CPU ISA & Core Frequencies ==="
adb shell "grep -m 1 '^Features' /proc/cpuinfo"
adb shell "for c in /sys/devices/system/cpu/cpu[0-9]*; do printf '%s: %s kHz\n' \"\$(basename \$c)\" \"\$(cat \$c/cpufreq/cpuinfo_max_freq 2>/dev/null)\"; done"
