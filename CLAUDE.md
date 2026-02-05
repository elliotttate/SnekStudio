# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SnekStudio is a 3D VTuber face/model tracking application built with **Godot 4.4** and **GDScript**. It uses MediaPipe (via Python subprocess) for camera-based facial/hand tracking and renders VRM avatar models. Includes Twitch integration for streaming interactivity.

## Development

- Open `project.godot` in Godot 4.4 editor
- Run from editor (F5); main scene is `res://Core/Main.tscn`
- Build scripts are in `/Build/` (`build.bsh`, Docker variant); CI via GitHub Actions
- Exports configured in `export_presets.cfg`

## Environment Variables

- `SNEKSTUDIO_CONFIG_PATH` — settings file location
- `SNEKSTUDIO_CACHE_PATH` — cache/Python location
- `SNEKSTUDIO_MODS_PATHS` — additional mod search paths
- `SNEKSTUDIO_SAMPLE_PATH` — sample models location

## Architecture

### Core (`Core/`)

- **Main.gd** — Root application controller. Manages scene, mod lifecycle, settings serialization (JSON), subwindows, and colliders.
- **ModelController.gd** — VRM model loading via GLTFDocument + VRM extension. Provides skeleton access and bone mapping.
- **UI/** — Window system built on `BasicSubWindow` (serializable position/size/popout state) and `SettingsWindowGroup` (collapsible sections).

### Mod System (`Mods/`)

The mod system is the central architectural pattern. All features are mods extending `Mod_Base.gd`.

**Mod lifecycle:** Each mod is a `.tscn` scene with a GDScript extending `Mod_Base`. Key hooks: `scene_init()`, `scene_shutdown()`, `_ready()`.

**Execution order matters.** Typical pipeline: `MediaPipe` → `MediaPipeToVRMBlendShapes` → `AnimationApplier` → `PoseIK`. Use `check_mod_dependency(mod_name, should_come_after)` to enforce ordering.

**Inter-mod communication:**
- `get_global_mod_data(key)` / `set_global_mod_data(key, value)` — shared dictionary (key channels: `"BlendShapes"`, `"trackers"`)
- `send_global_mod_message(key, values)` — broadcast messages

**Auto-generated settings UI:** Call `add_tracked_setting(property_name, display_name, type, ...)` in a mod to auto-generate UI controls (checkboxes, sliders, color pickers, etc.) and auto-serialize to JSON. Supports bool, int, float, String, Array, Color, Vector3.

**Scene access helpers:** `get_app()`, `get_skeleton()`, `get_model()`, `add_autodelete_object()`

**Twitch hooks:** `handle_channel_point_redeem()`, `handle_channel_chat_message()`, `handle_channel_raid()`, `get_redeem_names()`

Mods can also be loaded from ZIP files at runtime via `DirAccessWithMods.gd`.

### Python Integration (MediaPipe mod)

Python runs as a subprocess via the `KiriPythonRPCWrapper` addon. High-frequency tracker data flows over UDP (JSON packets). RPC calls (`call_rpc_sync`, `call_rpc_async`) handle configuration.

### Addons (`addons/`)

- `godot-vrm` — VRM model import/export
- `Godot-MToon-Shader` — VRM-compatible toon shader
- `KiriPythonRPCWrapper` — Python subprocess management
- `TwitchGD4` — Twitch API integration
- `SnekStudioExport` — Custom export plugin

## Settings Persistence

Settings auto-save to JSON on quit, auto-load on startup. Per-mod settings are stored in mod instances and serialized through `Main.gd`'s `serialize_settings()` / `deserialize_settings()`. Collider settings are stored per-model by filename.

## Creating a New Mod

1. Create a directory under `Mods/YourModName/`
2. Create a `.tscn` scene with a root node and attach a GDScript extending `Mod_Base`
3. Use `add_tracked_setting()` for any configurable properties
4. Implement `scene_init()` for setup, `scene_shutdown()` for cleanup
5. Use `check_mod_dependency()` if ordering relative to other mods matters
