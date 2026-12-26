#!/bin/sh
# Runs on macOS, with a local copy of the model. No camera or network needed.
set -eu
fixture=${1:-}
case "$fixture" in
    ""|/*) ;;
    *) fixture="$PWD/$fixture" ;;
esac
cd "$(dirname "$0")/.."
fixture=${fixture:-../../../PyCharm/VisionGuide-Python/bus.jpg}
if [ ! -f "$fixture" ]; then
    echo "Provide the absolute path to a local test image with a detectable object." >&2
    exit 2
fi
build=$(mktemp -d "${TMPDIR:-/tmp}/visionguide-model.XXXXXX")
trap 'rm -rf "$build"' EXIT
cp -R VisionGuide/Models/VisionGuide.mlmodelc VisionGuide/Models/VisionGuideClasses.json "$build/"
xcrun swiftc VisionGuide/Sources/FrameProcessor.swift VisionGuide/Sources/ObjectDetection.swift \
    Tests/ModelSmoke.swift -o "$build/test-model"
"$build/test-model" "$fixture"
