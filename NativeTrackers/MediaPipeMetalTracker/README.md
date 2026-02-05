# MediaPipe Metal Tracker (macOS)

Native C++ tracker that uses the MediaPipe Tasks C++ API with the GPU delegate
(Metal on macOS) and writes results into the shared memory ring buffer used by
SnekStudio.

This replaces the Python/UDP hand tracking path with a native binary.

## Prerequisites

1. **Bazel** (matching your MediaPipe version).
2. **MediaPipe source** checked out locally.
3. **OpenCV** installed (for camera capture).

## Setup

Clone MediaPipe into the local third_party folder:

```
cd NativeTrackers/MediaPipeMetalTracker
mkdir -p third_party
git clone https://github.com/google-ai-edge/mediapipe third_party/mediapipe
```

## Build (macOS)

```
cd NativeTrackers/MediaPipeMetalTracker
./scripts/build_macos.sh
```

The resulting binary will be written to:

```
NativeTrackers/MediaPipeMetalTracker/bin/SnekMediaPipeMetalTracker
```

## Run

SnekStudio will auto-start this binary when:

- `Prefer Native Hands` is enabled
- `Native Hands Binary` points at the binary path above

## Notes

- This tracker **only outputs hands**. Face + blendshapes still come from the
  Python MediaPipe tracker (with hand tracking disabled).
- The build uses the MediaPipe Tasks C++ API and GPU delegate. You may need to
  tweak Bazel flags depending on your MediaPipe revision.

