#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build-android}"
REMOTE_DIR="/data/local/tmp/p10a"
mkdir -p benchmarks

adb shell "mkdir -p $REMOTE_DIR"
adb push "$BUILD_DIR/p10a_test" "$BUILD_DIR/p10a_calib" "$REMOTE_DIR/"
adb shell "chmod +x $REMOTE_DIR/p10a_test $REMOTE_DIR/p10a_calib"

echo "=== Running Numerical Parity Tests on Device ==="
adb shell "$REMOTE_DIR/p10a_test"

echo ""
echo "=== Running Stage 1 Speed-of-Light Calibration ==="
adb shell "$REMOTE_DIR/p10a_calib"
adb shell "$REMOTE_DIR/p10a_calib --json" > benchmarks/calib_latest.json

echo ""
echo "Saved JSON to benchmarks/calib_latest.json"
python3 tools/sol_calculator.py benchmarks/calib_latest.json
