# Native Trackers

This folder contains native tracker implementations intended to replace the
Python + UDP pipeline with a low-latency shared memory ring buffer.

## macOS MediaPipe Metal Hands (experimental)

Location: `NativeTrackers/MediaPipeMetalTracker`

Build:

```
cd NativeTrackers/MediaPipeMetalTracker
./scripts/build_macos.sh
```

Copy output to:

```
NativeTrackers/MediaPipeMetalTracker/bin/SnekMediaPipeMetalTracker
```

Then in SnekStudio:

- Enable `Prefer Native Hands` in MediaPipeController advanced settings.
- Set `Native Hands Binary` to the binary path.

This tracker outputs hands only. The Python tracker still handles
face/blendshapes with hand tracking disabled.

---

## macOS Vision Hands (experimental)

Location: `NativeTrackers/MacVisionTracker`

Build:

```
cd NativeTrackers/MacVisionTracker
swift build -c release
```

The resulting binary will be in:

```
.build/release/SnekVisionTracker
```

Copy or symlink it to:

```
NativeTrackers/MacVisionTracker/bin/SnekVisionTracker
```

Then in SnekStudio:

- Enable `Prefer Native Hands` in MediaPipeController advanced settings.
- Ensure `Native Hands Binary` points to the binary path.

This tracker only outputs hands (no face/ blendshapes). The Python tracker
still handles face/ blendshapes with hand tracking disabled.
