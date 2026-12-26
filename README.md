# wvk

A thin Vulkan 1.3 abstraction in Odin using Buffer Device Address (BDA) and bindless `UPDATE_AFTER_BIND` descriptor heaps.

## Overview

- **Vulkan 1.3 core**: dynamic rendering, synchronization2, timeline semaphores, scalar block layout, 64-bit BDA (`Gpu_Ptr`, `Mem_Ptr`, `Ptr(T)`, `Slice(T)`), with optional `VK_KHR_device_address_commands` and `VK_KHR_unified_image_layouts`.
- **Bindless textures & samplers**: application-owned `Texture_Descriptor_Heap` (Set 0: sampled binding 0, storage binding 1) and `Sampler_Descriptor_Heap` (Set 1: binding 0), plus an 8-byte push constant root pointer.
- **Multi-queue & multithreaded recording**: `.Main`, `.Compute`, and `.Transfer` queues (with transparent fallback to `.Main`), per-thread `Command_Pool`s, and split dynamic render passes (`{.Suspending}` / `{.Resuming}`).
- **Built-in GPU suballocators**: `Bump_Allocator` (with lock-free `bump_allocate_atomic`), O(1) coalescing `Heap_Allocator`, and `Texture_Allocator`.
- **Swapchain presentation**: callback-based `Present_Setup` (works with SDL3, GLFW, Win32, etc.), dynamic present mode & format switching, and `Surface_Transform` pre-rotation helpers.
- **Dear ImGui backend (`wvk_imgui`)**: optional pure-`wvk` Dear ImGui 1.93+ renderer with SDL3, GLFW, and Win32 platform wrappers.

## Requirements

- [Odin](https://odin-lang.org/) (uses `vendor:vulkan` and, for windowed examples, `vendor:sdl3`)
- A Vulkan 1.3 runtime and GPU driver (Linux or Windows)
- [DXC](https://github.com/microsoft/DirectXShaderCompiler) (optional — precompiled `.spv` shaders are included; only needed if you modify `.hlsl` files)
- `git`, `clang` + `ar` (Linux) or Visual Studio MSVC `cl.exe` + `lib.exe` (Windows) — **only** if you use `wvk_imgui`

## Tests & Examples

Run the unit/GPU test suite (headless):

```sh
odin test .
```

Simulate a restricted/mobile Vulkan 1.3 profile (disables optional extensions & dedicated queues):

```sh
odin test . -define:WVK_MINIMAL_PROFILE=true
```

Run any of the included examples (no submodule needed for core examples):

```sh
odin run example/triangle_vert
odin run example/cube
odin run example/image_downsampling
odin run example/counting_triangles
odin run example/parallel_sort
odin run example/mt_split_render_pass
odin run example/mt_multiqueue_pipeline
```

The multithreaded examples also support headless verification:

```sh
odin run example/mt_split_render_pass -define:HEADLESS=true
odin run example/mt_multiqueue_pipeline -define:HEADLESS=true
```

## Using `wvk` from Another Odin Project

Add `wvk` as a git submodule (or copy it into your project):

```sh
git submodule add https://github.com/Spad0n/wvk third_party/wvk
```

If you only use core `wvk`, you do **not** need `--recursive` — `wvk` has zero external dependencies outside Odin's `base:`, `core:`, and `vendor:vulkan`. Import it directly:

```odin
import gpu "third_party/wvk"
```

If you also use `wvk_imgui`, initialize the nested `odin-imgui` submodule as well:

```sh
git submodule update --init --recursive
```

### Compile-time Feature Overrides (`#config`)

For testing fallback paths on desktop GPUs, `wvk` exposes optional `-define:` flags:

- `WVK_MINIMAL_PROFILE=true` (enables all `WVK_DISABLE_*` overrides below except KHR swapchain maintenance)
- `WVK_DISABLE_DEVICE_ADDRESS_COMMANDS=true` (forces the lock-free `Buffer_Address_Map` fallback)
- `WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS=true`
- `WVK_DISABLE_MULTI_QUEUE=true`
- `WVK_DISABLE_DRAW_INDIRECT_COUNT=true`
- `WVK_DISABLE_DEPTH_CLAMP=true`
- `WVK_DISABLE_WIREFRAME=true`
- `WVK_DISABLE_STORAGE_READ_WITHOUT_FORMAT=true`
- `WVK_DISABLE_VERTEX_STORES=true`
- `WVK_DISABLE_SHADER_DEMOTE=true`
- `WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE=true`

## Shaders (`shader.hlsl`)

Shaders are written in HLSL 2021 using `#include "shader.hlsl"` (which provides `GpuPtr`, `gpu_root<T>()`, `gpu_load<T>()`, `gpu_store<T>()`, `gpu_texture_*`, `gpu_rw_texture_*`, `gpu_sampler*`, and explicit `*_nonuniform` variants) and compiled to SPIR-V with DXC:

```sh
dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain   my_shader.hlsl -Fo my_vs.spv
dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain my_shader.hlsl -Fo my_fs.spv
dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main         my_shader.hlsl -Fo my_cs.spv
```

Embed the resulting `.spv` binaries in Odin with `#load("my_vs.spv", []u32)` and pass `slice.to_bytes(...)` to `create_graphics_pso` / `create_compute_pso`.

## Dear ImGui Backend (`wvk_imgui`)

`wvk_imgui` provides a pure-`wvk` Dear ImGui (1.93+) renderer backend with precompiled embedded SPIR-V (`wvk_imgui/imgui_wvk_*.spv`) and ready-to-use platform wrappers:

- `wvk_imgui` — renderer only (bring your own platform backend)
- `wvk_imgui/sdl3` — SDL3 + `wvk`
- `wvk_imgui/glfw` — GLFW + `wvk`
- `wvk_imgui/windows` — Win32 + `wvk`

### 1. Build the `odin-imgui` static library (one-time setup)

`wvk_imgui` depends on the [`odin-imgui`](https://gitlab.com/L-4/odin-imgui) submodule (hosted on GitLab). Both build scripts automatically initialize the `odin-imgui` submodule if needed (or clone it when `wvk` is used outside Git), fetch Dear ImGui / SDL3 / GLFW headers, and build the static library inside `odin-imgui/`:

- **Linux**:
  ```sh
  ./wvk_imgui/build_imgui_linux.sh
  ```
- **Windows** (from an *x64 Native Tools Command Prompt for VS*):
  ```bat
  wvk_imgui\build_imgui_windows.bat
  ```

### 2. Run the ImGui demo

```sh
odin run wvk_imgui/example
```

Or use `wvk_imgui/example/build.sh` (Linux) / `wvk_imgui/example/build.bat` (Windows) to recompile `cube.hlsl` and build `imgui_demo`.

### 3. Minimal usage (`wvk_imgui/sdl3`)

```odin
import gpu "third_party/wvk"
import wimgui "third_party/wvk/wvk_imgui/sdl3"
import imgui "third_party/wvk/odin-imgui"

// After creating your SDL3 window and wvk.Device:
ui, err := wimgui.init(window, device, {
    color_format     = .Bgra8_Srgb,
    depth_format     = .D32_Float, // match your render pass (or .Undefined)
    frames_in_flight = 2,
    enable_docking   = true,
    enable_keyboard  = true,
})
defer {
    _ = gpu.wait_idle(device)
    wimgui.destroy(&ui)
}

// Per-frame loop:
// 1. Forward SDL3 events: wimgui.process_event(&ui, &event)
// 2. Build UI:
wimgui.begin_frame(&ui)
if imgui.Begin("Debug") {
    imgui.Text("Hello from wvk_imgui")
}
imgui.End()

// 3. After acquire(commands), BEFORE begin_render_pass:
//    uploads dynamic font atlas textures and frame geometry.
_ = wimgui.prepare(&ui, commands)

// 4. Inside your render pass:
gpu.begin_render_pass(commands, { /* ... */ })
// ... draw your scene ...
wimgui.render(&ui, commands, frame.pre_transform)
gpu.end_render_pass(commands)
```

To display a `^gpu.Texture` inside `imgui.Image(...)`, register it with `wimgui.register_texture(&ui, tex, .Color)` (or `.Color_Opaque` / `.Depth_Grayscale`) and release it with `wimgui.unregister_texture(&ui, ref)`.
