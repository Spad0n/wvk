package wvk_imgui

import "base:runtime"
import "core:math"
import "core:mem"
import "core:slice"
import gpu ".."
import imgui "../odin-imgui"

// -----------------------------------------------------------------------------
// Precompiled SPIR-V Shaders (HLSL 2021, Vulkan 1.3 scalar layout)
// -----------------------------------------------------------------------------

@(private)
IMGUI_VS_WORDS :: #load("imgui_wvk_vs.spv", []u32)
@(private)
IMGUI_FS_WORDS :: #load("imgui_wvk_fs.spv", []u32)

// Shader bit flags matching `imgui_wvk.hlsl`.
@(private)
IMGUI_FLAG_SRGB_TARGET     :: u32(1) << 0
@(private)
IMGUI_FLAG_ALPHA8          :: u32(1) << 1
@(private)
IMGUI_FLAG_FORCE_OPAQUE    :: u32(1) << 2
@(private)
IMGUI_FLAG_DEPTH_GRAYSCALE :: u32(1) << 3

@(private)
SAMPLER_SLOT_LINEAR  :: u32(0)
@(private)
SAMPLER_SLOT_NEAREST :: u32(1)

// Binary layout assertions matching `imgui_wvk.hlsl` (`-fvk-use-scalar-layout`).
#assert(size_of(imgui.DrawVert) == 20)
#assert(size_of(imgui.DrawIdx) == 2)

@(private)
ImGui_Root_Args :: struct {
	vertices:      rawptr,
	scale:         [2]f32,
	translate:     [2]f32,
	texture_index: u32,
	sampler_index: u32,
	flags:         u32,
	rot_steps:     u32,
	_pad0:         u32,
	_pad1:         u32,
}
#assert(size_of(ImGui_Root_Args) == 48)

// -----------------------------------------------------------------------------
// Public Types
// -----------------------------------------------------------------------------

// Controls how a user-registered `^gpu.Texture` is displayed by `imgui.Image`.
Texture_Display_Mode :: enum u8 {
	Color,           // Standard RGBA sampling.
	Color_Opaque,    // RGB sampling with alpha forced to 1.0 (useful for render targets / G-buffers).
	Depth_Grayscale, // Single-channel float depth (.r) displayed as grayscale (e.g. D32_Float shadow map).
}

// Configuration for the pure `wvk` Dear ImGui renderer backend.
// Zero-valued fields automatically select sensible defaults.
Config :: struct {
	color_format:     gpu.Format, // Swapchain / target format (0 defaults to `.Bgra8_Srgb`).
	depth_format:     gpu.Format, // Render pass depth attachment format (`.Undefined` if none).
	stencil_format:   gpu.Format, // Render pass stencil attachment format (`.Undefined` if none).
	frames_in_flight: u32,        // Concurrent frames in flight (0 defaults to 2).
	texture_heap_mb:  u32,        // Texture heap capacity in MiB for Dear ImGui atlases (0 defaults to 32).
	staging_heap_mb:  u32,        // CPU-visible staging/geometry heap total size in MiB (0 defaults to 8).
	max_textures:     u32,        // Bindless texture descriptor slots (0 defaults to 64; slot 0 is reserved).
}

@(private)
Slot_Entry :: struct {
	in_use: bool,
	owned:  bool, // `true` for Dear ImGui managed `TextureData`, `false` for user `register_texture`.
	placed: gpu.Placed_Texture,
	flags:  u32,
}

@(private)
Frame_Arena :: struct {
	bump:         gpu.Bump_Allocator,
	has_geometry: bool,
	vtx_gpu:      gpu.Gpu_Ptr,
	idx_gpu:      gpu.Gpu_Ptr,
	root_args:    gpu.Slice(ImGui_Root_Args),
}

@(private)
Deferred_Heap :: struct {
	heap:         gpu.Gpu_Heap,
	retire_frame: u64,
}

// Pure Vulkan 1.3 (`wvk`) renderer backend for Dear ImGui 1.93+.
// Owns its own isolated pipeline, descriptor heaps, texture allocator, and per-frame staging arenas.
Renderer :: struct {
	device:           ^gpu.Device,
	allocator:        runtime.Allocator,
	pso:              ^gpu.PSO,
	tex_desc_heap:    ^gpu.Texture_Descriptor_Heap,
	smp_desc_heap:    ^gpu.Sampler_Descriptor_Heap,
	tex_heap:         gpu.Texture_Heap,
	tex_alloc:        gpu.Texture_Allocator,
	staging_heap:     gpu.Gpu_Heap,

	frames:           []Frame_Arena,
	frames_in_flight: u32,
	frame_index:      u64,

	slots:            []Slot_Entry,
	free_slots:       [dynamic]u32,
	max_textures:     u32,

	deferred_heaps:   [dynamic]Deferred_Heap,
	is_srgb_target:   bool,
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

@(private)
is_srgb_format :: proc "contextless" (format: gpu.Format) -> bool {
	#partial switch format {
	case .R8_Srgb, .Rg8_Srgb, .Rgba8_Srgb, .Bgra8_Srgb:
		return true
	}
	return false
}

@(private)
pack_texture_id :: proc "contextless" (slot: u32, flags: u32) -> imgui.TextureID {
	return imgui.TextureID(u64(slot) | (u64(flags) << 32))
}

@(private)
unpack_texture_id :: proc "contextless" (id: imgui.TextureID) -> (slot: u32, flags: u32) {
	raw := u64(id)
	return u32(raw & 0xFFFF_FFFF), u32(raw >> 32)
}

@(private)
allocate_slot :: proc(r: ^Renderer, loc := #caller_location) -> (slot: u32, err: gpu.Error) {
	if len(r.free_slots) == 0 {
		return 0, gpu.Allocation_Error{
			kind            = .Out_Of_Space,
			requested_bytes = 1,
			location        = loc,
		}
	}
	slot = pop(&r.free_slots)
	return slot, nil
}

@(private)
release_slot :: proc(r: ^Renderer, slot: u32) {
	if slot == 0 || slot >= r.max_textures do return
	if !r.slots[slot].in_use do return
	r.slots[slot] = {}
	append(&r.free_slots, slot)
}

// Allocates `byte_size` from the current frame's bump arena, falling back to a
// deferred temporary `Gpu_Heap` if the allocation exceeds remaining frame space.
@(private)
frame_alloc_bytes :: proc(
	r: ^Renderer,
	frame: ^Frame_Arena,
	byte_size: u64,
	loc := #caller_location,
) -> (res: gpu.Mem_Ptr, err: gpu.Error) {
	if mem_ptr, bump_err := gpu.bump_allocate_bytes(&frame.bump, byte_size, loc); bump_err == nil {
		return mem_ptr, nil
	}
	temp_heap := gpu.create_gpu_heap(r.device, byte_size, .Cpu_Visible, loc) or_return
	append(&r.deferred_heaps, Deferred_Heap{
		heap         = temp_heap,
		retire_frame = r.frame_index + u64(r.frames_in_flight),
	})
	return temp_heap.range, nil
}

@(private)
upload_texture_rect :: proc(
	r: ^Renderer,
	frame: ^Frame_Arena,
	commands: ^gpu.Command_Buffer,
	dst_tex: ^gpu.Texture,
	tex: ^imgui.TextureData,
	x, y, w, h: u32,
	loc := #caller_location,
) -> gpu.Error {
	if w == 0 || h == 0 do return nil
	bpp := u64(tex.BytesPerPixel)
	row_bytes := u64(w) * bpp
	total_bytes := row_bytes * u64(h)
	if total_bytes == 0 do return nil

	staging := frame_alloc_bytes(r, frame, total_bytes, loc) or_return
	src_pitch := uintptr(imgui.TextureData_GetPitch(tex))
	src_base := uintptr(imgui.TextureData_GetPixelsAt(tex, i32(x), i32(y)))

	if u64(src_pitch) == row_bytes {
		mem.copy_non_overlapping(staging.cpu, rawptr(src_base), int(total_bytes))
	} else {
		dst_base := uintptr(staging.cpu)
		for row in u64(0) ..< u64(h) {
			mem.copy_non_overlapping(
				rawptr(dst_base + uintptr(row * row_bytes)),
				rawptr(src_base + uintptr(row) * src_pitch),
				int(row_bytes),
			)
		}
	}

	gpu.copy_memory_to_texture(commands, staging.gpu, dst_tex, {
		offset = {x, y, 0},
		extent = {w, h, 1},
	}, loc)
	return nil
}

@(private)
destroy_managed_texture :: proc(r: ^Renderer, tex: ^imgui.TextureData) {
	if tex == nil do return
	slot := u32(uintptr(tex.BackendUserData))
	if slot > 0 && slot < r.max_textures && r.slots[slot].in_use && r.slots[slot].owned {
		gpu.texture_free(&r.tex_alloc, &r.slots[slot].placed)
		release_slot(r, slot)
	}
	tex.BackendUserData = nil
	imgui.TextureData_SetTexID(tex, 0)
	imgui.TextureData_SetStatus(tex, .Destroyed)
}

@(private)
apply_render_state :: proc(
	r: ^Renderer,
	commands: ^gpu.Command_Buffer,
	draw_data: ^imgui.DrawData,
	pre_transform: gpu.Surface_Transform,
	loc := #caller_location,
) {
	fb_w := draw_data.DisplaySize.x * draw_data.FramebufferScale.x
	fb_h := draw_data.DisplaySize.y * draw_data.FramebufferScale.y
	vp_w, vp_h := fb_w, fb_h
	if pre_transform == .Rotate_90 || pre_transform == .Rotate_270 {
		vp_w, vp_h = fb_h, fb_w
	}

	gpu.set_texture_descriptor_heap(commands, r.tex_desc_heap, loc)
	gpu.set_sampler_descriptor_heap(commands, r.smp_desc_heap, loc)
	gpu.bind_pso(commands, r.pso, loc)
	gpu.set_viewport(commands, {
		x         = 0,
		y         = 0,
		width     = vp_w,
		height    = vp_h,
		min_depth = 0.0,
		max_depth = 1.0,
	}, loc)
	gpu.set_depth_stencil(commands, {
		depth_test   = false,
		depth_write  = false,
		stencil_test = false,
	}, loc)
}

// -----------------------------------------------------------------------------
// Lifecycle: Init & Destroy
// -----------------------------------------------------------------------------

// Initializes the pure `wvk` renderer backend against the active Dear ImGui context.
// Requires `imgui.CreateContext()` to have already been called.
init :: proc(
	device: ^gpu.Device,
	config: Config = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (r: Renderer, err: gpu.Error) {
	assert(device != nil, "wvk_imgui.init requires a non-nil wvk.Device", loc)
	assert(imgui.GetCurrentContext() != nil, "wvk_imgui.init requires an active Dear ImGui context (call imgui.CreateContext() first)", loc)

	color_format     := config.color_format     if config.color_format != .Undefined else .Bgra8_Srgb
	frames_in_flight := config.frames_in_flight if config.frames_in_flight > 0       else 2
	texture_heap_mb  := config.texture_heap_mb  if config.texture_heap_mb > 0        else 32
	staging_heap_mb  := config.staging_heap_mb  if config.staging_heap_mb > 0        else 8
	max_textures     := config.max_textures     if config.max_textures >= 2          else 64

	caps := gpu.get_device_caps(device, loc)
	max_textures = min(max_textures, caps.max_sampled_descriptors)
	assert(max_textures >= 2, "device must support at least 2 sampled texture descriptors", loc)

	r.device           = device
	r.allocator        = allocator
	r.frames_in_flight = frames_in_flight
	r.max_textures     = max_textures
	r.is_srgb_target   = is_srgb_format(color_format)

	ok := false
	defer if !ok {
		destroy(&r)
	}

	// 1. Graphics PSO (standard non-premultiplied alpha blending, no culling, no depth test).
	color_target := [1]gpu.Color_Target_Desc{{
		format = color_format,
		blend = {
			enabled = true,
			color = {
				source      = .Source_Alpha,
				destination = .One_Minus_Source_Alpha,
				operation   = .Add,
			},
			alpha = {
				source      = .One,
				destination = .One_Minus_Source_Alpha,
				operation   = .Add,
			},
		},
	}}
	r.pso = gpu.create_graphics_pso(device, {
		vertex = {
			code        = slice.to_bytes(IMGUI_VS_WORDS),
			entry_point = "vertexMain",
		},
		fragment = {
			code        = slice.to_bytes(IMGUI_FS_WORDS),
			entry_point = "fragmentMain",
		},
		color_targets  = color_target[:],
		depth_format   = config.depth_format,
		stencil_format = config.stencil_format,
		rasterization = {
			cull = .None,
		},
	}, loc) or_return

	// 2. Isolated bindless descriptor heaps (no slot collisions with the host application).
	r.tex_desc_heap = gpu.create_texture_descriptor_heap(device, max_textures, 1, loc) or_return
	r.smp_desc_heap = gpu.create_sampler_descriptor_heap(device, 2, loc) or_return

	gpu.write_sampler_descriptor(r.smp_desc_heap, SAMPLER_SLOT_LINEAR, {
		min_filter = .Linear,
		mag_filter = .Linear,
		mip_filter = .Linear,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
		address_w  = .Clamp_To_Edge,
	}, loc) or_return

	gpu.write_sampler_descriptor(r.smp_desc_heap, SAMPLER_SLOT_NEAREST, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		mip_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
		address_w  = .Clamp_To_Edge,
	}, loc) or_return

	// 3. Dedicated Texture_Heap + Texture_Allocator for Dear ImGui dynamic textures (font atlases).
	tex_heap_bytes := u64(texture_heap_mb) * 1024 * 1024
	r.tex_heap = gpu.create_texture_heap(device, tex_heap_bytes, loc) or_return
	r.tex_alloc = gpu.texture_allocator_init(device, r.tex_heap, max_textures, allocator, loc) or_return

	// 4. Dedicated CPU-visible Gpu_Heap partitioned into per-frame Bump_Allocators.
	staging_bytes := u64(staging_heap_mb) * 1024 * 1024
	r.staging_heap = gpu.create_gpu_heap(device, staging_bytes, .Cpu_Visible, loc) or_return

	per_frame_bytes := (staging_bytes / u64(frames_in_flight)) & ~u64(gpu.BUMP_ALLOCATOR_ALIGNMENT - 1)
	assert(per_frame_bytes >= 4096, "staging_heap_mb is too small for frames_in_flight", loc)

	r.frames = make([]Frame_Arena, int(frames_in_flight), allocator, loc) or_return
	for i in u32(0) ..< frames_in_flight {
		sub := gpu.mem_subrange(r.staging_heap.range, u64(i) * per_frame_bytes, per_frame_bytes, loc)
		r.frames[i] = Frame_Arena{
			bump = {range = sub},
		}
	}

	// 5. Slot bookkeeping (slot 0 is reserved as invalid).
	r.slots = make([]Slot_Entry, int(max_textures), allocator, loc) or_return
	r.free_slots = make([dynamic]u32, 0, int(max_textures - 1), allocator, loc) or_return
	// Push in reverse so slot 1 is allocated first.
	for s := max_textures - 1; s >= 1; s -= 1 {
		append(&r.free_slots, s)
	}
	r.deferred_heaps = make([dynamic]Deferred_Heap, 0, 4, allocator, loc) or_return

	// 6. Announce Vulkan 1.3 renderer capabilities to Dear ImGui 1.93.
	io := imgui.GetIO()
	io.BackendRendererName = "wvk_imgui"
	io.BackendFlags += {.RendererHasVtxOffset, .RendererHasTextures}

	platform_io := imgui.GetPlatformIO()
	platform_io.Renderer_TextureMaxWidth = 4096
	platform_io.Renderer_TextureMaxHeight = 4096

	ok = true
	return r, nil
}

// Releases all GPU and CPU resources owned by the renderer backend.
// Call `gpu.wait_idle(device)` before calling `destroy`, and call `destroy` before `imgui.DestroyContext()`.
destroy :: proc(r: ^Renderer) {
	if r == nil do return

	if imgui.GetCurrentContext() != nil {
		platform_io := imgui.GetPlatformIO()
		if platform_io.Textures.Size > 0 && platform_io.Textures.Data != nil {
			tex_list := (cast([^]^imgui.TextureData)platform_io.Textures.Data)[:platform_io.Textures.Size]
			for tex in tex_list {
				if tex != nil && (tex.RefCount == 1 || tex.BackendUserData != nil) {
					destroy_managed_texture(r, tex)
				}
			}
		}
		io := imgui.GetIO()
		io.BackendRendererName = nil
		io.BackendFlags -= {.RendererHasVtxOffset, .RendererHasTextures}
		platform_io.Renderer_TextureMaxWidth = 0
		platform_io.Renderer_TextureMaxHeight = 0
	}

	// Safety net: free any remaining owned textures if DestroyContext() was called first.
	for &slot in r.slots {
		if slot.in_use && slot.owned && slot.placed.texture != nil {
			gpu.texture_free(&r.tex_alloc, &slot.placed)
			slot = {}
		}
	}

	for dh in r.deferred_heaps {
		gpu.destroy_gpu_heap(dh.heap)
	}
	delete(r.deferred_heaps)

	gpu.texture_allocator_destroy(&r.tex_alloc)
	gpu.destroy_texture_heap(r.tex_heap)
	gpu.destroy_gpu_heap(r.staging_heap)
	gpu.destroy_texture_descriptor_heap(r.tex_desc_heap)
	gpu.destroy_sampler_descriptor_heap(r.smp_desc_heap)
	gpu.destroy_pso(r.pso)

	delete(r.frames, r.allocator)
	delete(r.slots, r.allocator)
	delete(r.free_slots)
	r^ = {}
}

// -----------------------------------------------------------------------------
// Frame Prepare (Outside Render Pass) & Render (Inside Render Pass)
// -----------------------------------------------------------------------------

// Processes Dear ImGui 1.93 dynamic texture requests (create/update/destroy) and uploads
// vertex/index buffers for the current frame.
// MUST be called AFTER `imgui.Render()` and BEFORE `gpu.begin_render_pass()` (Vulkan 1.3 forbids
// transfers and image barriers inside dynamic rendering).
prepare :: proc(
	r: ^Renderer,
	commands: ^gpu.Command_Buffer,
	draw_data: ^imgui.DrawData,
	loc := #caller_location,
) -> gpu.Error {
	assert(r != nil && r.device != nil, "wvk_imgui.prepare called on an uninitialized Renderer", loc)
	assert(commands != nil, "wvk_imgui.prepare requires a valid Command_Buffer", loc)

	r.frame_index += 1

	// Retire deferred temporary staging heaps once all referencing frames have finished.
	for i := len(r.deferred_heaps) - 1; i >= 0; i -= 1 {
		if r.deferred_heaps[i].retire_frame <= r.frame_index {
			gpu.destroy_gpu_heap(r.deferred_heaps[i].heap)
			unordered_remove(&r.deferred_heaps, i)
		}
	}

	frame := &r.frames[r.frame_index % u64(r.frames_in_flight)]
	gpu.bump_reset(&frame.bump, loc)
	frame.has_geometry = false
	frame.vtx_gpu = {}
	frame.idx_gpu = {}
	frame.root_args = {}

	if draw_data == nil || !draw_data.Valid {
		return nil
	}

	// 1. Handle Dear ImGui 1.93 dynamic texture lifecycle (Create / Update / Destroy).
	uploaded_any := false
	emitted_pre_update_barrier := false
	if draw_data.Textures != nil && draw_data.Textures.Size > 0 && draw_data.Textures.Data != nil {
		tex_list := (cast([^]^imgui.TextureData)draw_data.Textures.Data)[:draw_data.Textures.Size]
		for tex in tex_list {
			if tex == nil do continue
			switch tex.Status {
			case .OK, .Destroyed:
				continue

			case .WantCreate:
				slot := allocate_slot(r, loc) or_return
				tex_fmt: gpu.Format
				flags: u32 = 0
				if tex.Format == .Alpha8 {
					tex_fmt = .R8_Unorm
					flags = IMGUI_FLAG_ALPHA8
				} else {
					tex_fmt = .Rgba8_Srgb if r.is_srgb_target else .Rgba8_Unorm
				}

				placed, alloc_err := gpu.texture_allocate(&r.tex_alloc, {
					type        = .Two_D,
					extent      = {u32(tex.Width), u32(tex.Height), 1},
					mip_levels  = 1,
					layer_count = 1,
					format      = tex_fmt,
					usage       = {.Sampled, .Transfer_Destination},
				}, loc)
				if alloc_err != nil {
					append(&r.free_slots, slot)
					return alloc_err
				}

				if desc_err := gpu.write_texture_descriptor(r.tex_desc_heap, slot, placed.texture, .Sampled, {}, loc); desc_err != nil {
					gpu.texture_free(&r.tex_alloc, &placed, loc)
					append(&r.free_slots, slot)
					return desc_err
				}

				gpu.initialize_texture(commands, placed.texture, loc)

				if up_err := upload_texture_rect(r, frame, commands, placed.texture, tex, 0, 0, u32(tex.Width), u32(tex.Height), loc); up_err != nil {
					gpu.texture_free(&r.tex_alloc, &placed, loc)
					append(&r.free_slots, slot)
					return up_err
				}

				r.slots[slot] = Slot_Entry{
					in_use = true,
					owned  = true,
					placed = placed,
					flags  = flags,
				}
				tex.BackendUserData = rawptr(uintptr(slot))
				imgui.TextureData_SetTexID(tex, pack_texture_id(slot, flags))
				imgui.TextureData_SetStatus(tex, .OK)
				uploaded_any = true

			case .WantUpdates:
				slot := u32(uintptr(tex.BackendUserData))
				if slot == 0 || slot >= r.max_textures || !r.slots[slot].in_use || !r.slots[slot].owned {
					continue
				}
				if !emitted_pre_update_barrier {
					// Synchronize against any prior in-flight fragment reads before updating sub-rects.
					gpu.barrier(commands, {.Fragment}, {.Shader_Read}, {.Transfer}, {.Transfer_Write}, loc)
					emitted_pre_update_barrier = true
				}
				rect := tex.UpdateRect
				upload_texture_rect(
					r,
					frame,
					commands,
					r.slots[slot].placed.texture,
					tex,
					u32(rect.x),
					u32(rect.y),
					u32(rect.w),
					u32(rect.h),
					loc,
				) or_return
				imgui.TextureData_SetStatus(tex, .OK)
				uploaded_any = true

			case .WantDestroy:
				if tex.UnusedFrames >= i32(r.frames_in_flight) {
					destroy_managed_texture(r, tex)
				}
			}
		}
	}

	if uploaded_any {
		gpu.barrier(commands, {.Transfer}, {.Transfer_Write}, {.Fragment}, {.Shader_Read}, loc)
	}

	// 2. Upload all vertex/index buffers and reserve per-draw root argument structs.
	if draw_data.TotalVtxCount <= 0 || draw_data.TotalIdxCount <= 0 || draw_data.CmdLists.Size <= 0 {
		return nil
	}

	cmd_lists := (cast([^]^imgui.DrawList)draw_data.CmdLists.Data)[:draw_data.CmdLists.Size]
	total_cmds: u64 = 0
	for dl in cmd_lists {
		total_cmds += u64(dl.CmdBuffer.Size)
	}
	if total_cmds == 0 {
		return nil
	}

	vtx_bytes  := u64(draw_data.TotalVtxCount) * u64(size_of(imgui.DrawVert))
	idx_bytes  := u64(draw_data.TotalIdxCount) * u64(size_of(imgui.DrawIdx))
	root_bytes := total_cmds * u64(size_of(ImGui_Root_Args))

	vtx_mem  := frame_alloc_bytes(r, frame, vtx_bytes, loc) or_return
	idx_mem  := frame_alloc_bytes(r, frame, idx_bytes, loc) or_return
	root_mem := frame_alloc_bytes(r, frame, root_bytes, loc) or_return

	vtx_dst := uintptr(vtx_mem.cpu)
	idx_dst := uintptr(idx_mem.cpu)
	for dl in cmd_lists {
		if dl.VtxBuffer.Size > 0 {
			nbytes := int(dl.VtxBuffer.Size) * size_of(imgui.DrawVert)
			mem.copy_non_overlapping(rawptr(vtx_dst), dl.VtxBuffer.Data, nbytes)
			vtx_dst += uintptr(nbytes)
		}
		if dl.IdxBuffer.Size > 0 {
			nbytes := int(dl.IdxBuffer.Size) * size_of(imgui.DrawIdx)
			mem.copy_non_overlapping(rawptr(idx_dst), dl.IdxBuffer.Data, nbytes)
			idx_dst += uintptr(nbytes)
		}
	}

	frame.vtx_gpu      = vtx_mem.gpu
	frame.idx_gpu      = idx_mem.gpu
	frame.root_args    = gpu.mem_as_slice(root_mem, ImGui_Root_Args, total_cmds, 0, loc)
	frame.has_geometry = true
	return nil
}

// Records Dear ImGui draw commands into an active render pass whose color/depth/stencil formats
// match the `Config` passed to `init()`.
// Pass `frame.pre_transform` on rotated mobile swapchains (defaults to `.Identity` on desktop).
render :: proc(
	r: ^Renderer,
	commands: ^gpu.Command_Buffer,
	draw_data: ^imgui.DrawData,
	pre_transform: gpu.Surface_Transform = .Identity,
	loc := #caller_location,
) {
	assert(r != nil && r.device != nil, "wvk_imgui.render called on an uninitialized Renderer", loc)
	assert(commands != nil, "wvk_imgui.render requires a valid Command_Buffer", loc)

	if draw_data == nil || !draw_data.Valid {
		return
	}

	fb_w := draw_data.DisplaySize.x * draw_data.FramebufferScale.x
	fb_h := draw_data.DisplaySize.y * draw_data.FramebufferScale.y
	if fb_w <= 0.0 || fb_h <= 0.0 {
		return
	}

	frame := &r.frames[r.frame_index % u64(r.frames_in_flight)]
	if !frame.has_geometry || draw_data.CmdLists.Size <= 0 {
		return
	}

	apply_render_state(r, commands, draw_data, pre_transform, loc)

	scale := [2]f32{
		2.0 / draw_data.DisplaySize.x,
		2.0 / draw_data.DisplaySize.y,
	}
	translate := [2]f32{
		-1.0 - draw_data.DisplayPos.x * scale.x,
		-1.0 - draw_data.DisplayPos.y * scale.y,
	}

	clip_off   := draw_data.DisplayPos
	clip_scale := draw_data.FramebufferScale
	base_flags: u32 = IMGUI_FLAG_SRGB_TARGET if r.is_srgb_target else 0
	rot_steps  := u32(pre_transform)
	vp_w, vp_h := fb_w, fb_h
	if pre_transform == .Rotate_90 || pre_transform == .Rotate_270 {
		vp_w, vp_h = fb_h, fb_w
	}

	platform_io := imgui.GetPlatformIO()
	active_sampler := SAMPLER_SLOT_LINEAR

	global_vtx_offset: u32 = 0
	global_idx_offset: u32 = 0
	root_cursor := 0

	cmd_lists := (cast([^]^imgui.DrawList)draw_data.CmdLists.Data)[:draw_data.CmdLists.Size]
	for dl in cmd_lists {
		if dl.CmdBuffer.Size > 0 {
			cmds := (cast([^]imgui.DrawCmd)dl.CmdBuffer.Data)[:dl.CmdBuffer.Size]
			for &cmd in cmds {
				if cmd.UserCallback != nil {
					if cmd.UserCallback == platform_io.DrawCallback_ResetRenderState {
						apply_render_state(r, commands, draw_data, pre_transform, loc)
						active_sampler = SAMPLER_SLOT_LINEAR
					} else if cmd.UserCallback == platform_io.DrawCallback_SetSamplerLinear {
						active_sampler = SAMPLER_SLOT_LINEAR
					} else if cmd.UserCallback == platform_io.DrawCallback_SetSamplerNearest {
						active_sampler = SAMPLER_SLOT_NEAREST
					} else {
						cmd.UserCallback(dl, &cmd)
					}
					continue
				}

				if cmd.ElemCount == 0 do continue

				// Project scissor into framebuffer coordinates.
				clip_min_x := (cmd.ClipRect.x - clip_off.x) * clip_scale.x
				clip_min_y := (cmd.ClipRect.y - clip_off.y) * clip_scale.y
				clip_max_x := (cmd.ClipRect.z - clip_off.x) * clip_scale.x
				clip_max_y := (cmd.ClipRect.w - clip_off.y) * clip_scale.y

				clip_min_x = clamp(clip_min_x, 0.0, fb_w)
				clip_min_y = clamp(clip_min_y, 0.0, fb_h)
				clip_max_x = clamp(clip_max_x, 0.0, fb_w)
				clip_max_y = clamp(clip_max_y, 0.0, fb_h)
				if clip_max_x <= clip_min_x || clip_max_y <= clip_min_y {
					continue
				}

				// Transform scissor rectangle into physical swapchain coordinates if pre-rotated.
				phys_min_x, phys_min_y, phys_max_x, phys_max_y: f32
				switch pre_transform {
				case .Identity:
					phys_min_x, phys_min_y = clip_min_x, clip_min_y
					phys_max_x, phys_max_y = clip_max_x, clip_max_y
				case .Rotate_90:
					phys_min_x, phys_max_x = fb_h - clip_max_y, fb_h - clip_min_y
					phys_min_y, phys_max_y = clip_min_x, clip_max_x
				case .Rotate_180:
					phys_min_x, phys_max_x = fb_w - clip_max_x, fb_w - clip_min_x
					phys_min_y, phys_max_y = fb_h - clip_max_y, fb_h - clip_min_y
				case .Rotate_270:
					phys_min_x, phys_max_x = clip_min_y, clip_max_y
					phys_min_y, phys_max_y = fb_w - clip_max_x, fb_w - clip_min_x
				}

				sx0 := i32(math.floor(clamp(phys_min_x, 0.0, vp_w)))
				sy0 := i32(math.floor(clamp(phys_min_y, 0.0, vp_h)))
				sx1 := i32(math.ceil(clamp(phys_max_x, 0.0, vp_w)))
				sy1 := i32(math.ceil(clamp(phys_max_y, 0.0, vp_h)))
				if sx1 <= sx0 || sy1 <= sy0 {
					continue
				}

				tex_id := imgui.DrawCmd_GetTexID(&cmd)
				tex_slot, tex_flags := unpack_texture_id(tex_id)
				if tex_slot == 0 || tex_slot >= r.max_textures || !r.slots[tex_slot].in_use {
					continue
				}

				if root_cursor >= gpu.slice_len(frame.root_args) {
					break
				}
				frame.root_args.cpu[root_cursor] = ImGui_Root_Args{
					vertices      = frame.vtx_gpu.ptr,
					scale         = scale,
					translate     = translate,
					texture_index = tex_slot,
					sampler_index = active_sampler,
					flags         = base_flags | tex_flags,
					rot_steps     = rot_steps,
				}
				root_ptr := gpu.slice_to_ptr(gpu.subslice(frame.root_args, root_cursor, root_cursor + 1, loc), loc)
				root_cursor += 1

				gpu.set_scissor(commands, {
					x      = sx0,
					y      = sy0,
					width  = u32(sx1 - sx0),
					height = u32(sy1 - sy0),
				}, loc)

				gpu.draw_indexed(
					commands,
					root_ptr.gpu,
					frame.idx_gpu,
					.Uint16,
					cmd.ElemCount,
					1,
					cmd.IdxOffset + global_idx_offset,
					i32(cmd.VtxOffset + global_vtx_offset),
					0,
					loc,
				)
			}
		}
		global_vtx_offset += u32(dl.VtxBuffer.Size)
		global_idx_offset += u32(dl.IdxBuffer.Size)
	}
}

// -----------------------------------------------------------------------------
// User Texture Registration (Display Any `^gpu.Texture` in `imgui.Image`)
// -----------------------------------------------------------------------------

// Registers an external `^gpu.Texture` (created by your game/renderer) into the backend's
// bindless descriptor heap and returns an `imgui.TextureRef` usable directly with `imgui.Image()`.
// The texture must have `{.Sampled}` usage and remain alive while referenced by Dear ImGui.
register_texture :: proc(
	r: ^Renderer,
	texture: ^gpu.Texture,
	mode: Texture_Display_Mode = .Color,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> (ref: imgui.TextureRef, err: gpu.Error) {
	assert(r != nil && r.device != nil, "wvk_imgui.register_texture called on an uninitialized Renderer", loc)
	assert(texture != nil, "wvk_imgui.register_texture requires a non-nil texture", loc)

	slot := allocate_slot(r, loc) or_return
	if write_err := gpu.write_texture_descriptor(r.tex_desc_heap, slot, texture, .Sampled, desc, loc); write_err != nil {
		append(&r.free_slots, slot)
		return {}, write_err
	}

	flags: u32 = 0
	switch mode {
	case .Color:           flags = 0
	case .Color_Opaque:    flags = IMGUI_FLAG_FORCE_OPAQUE
	case .Depth_Grayscale: flags = IMGUI_FLAG_DEPTH_GRAYSCALE
	}

	r.slots[slot] = Slot_Entry{
		in_use = true,
		owned  = false,
		flags  = flags,
	}
	return imgui.TextureRef{_TexID = pack_texture_id(slot, flags)}, nil
}

// Rebinds an existing registered `imgui.TextureRef` to a new `^gpu.Texture` (e.g. after recreating
// a resized render target). Call after ensuring the previous texture is no longer in flight.
update_registered_texture :: proc(
	r: ^Renderer,
	ref: imgui.TextureRef,
	texture: ^gpu.Texture,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> gpu.Error {
	assert(r != nil && r.device != nil, "wvk_imgui.update_registered_texture called on an uninitialized Renderer", loc)
	assert(texture != nil, "wvk_imgui.update_registered_texture requires a non-nil texture", loc)
	slot, _ := unpack_texture_id(ref._TexID)
	assert(slot > 0 && slot < r.max_textures && r.slots[slot].in_use && !r.slots[slot].owned, "invalid external TextureRef", loc)
	return gpu.write_texture_descriptor(r.tex_desc_heap, slot, texture, .Sampled, desc, loc)
}

// Unregisters a user texture slot previously returned by `register_texture`.
// Call after GPU submissions referencing the texture have completed.
unregister_texture :: proc(r: ^Renderer, ref: imgui.TextureRef) {
	if r == nil do return
	slot, _ := unpack_texture_id(ref._TexID)
	if slot == 0 || slot >= r.max_textures do return
	if !r.slots[slot].in_use || r.slots[slot].owned do return
	release_slot(r, slot)
}
