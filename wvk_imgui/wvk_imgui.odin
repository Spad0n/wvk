package wvk_imgui

import "base:runtime"
import "core:mem"
import "core:slice"
import gpu ".."
import imgui "../odin-imgui"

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
// Private Imperative Helpers (Honest Minimal Signatures — Logan Smith Method)
// -----------------------------------------------------------------------------

@(private = "file")
allocate_slot :: proc(free_slots: ^[dynamic]u32, loc := #caller_location) -> (u32, gpu.Error) {
	if len(free_slots) == 0 do return 0, gpu.Allocation_Error{kind = .Out_Of_Space, requested_bytes = 1, location = loc}
	return pop(free_slots), nil
}

@(private = "file")
release_slot :: proc(slots: []Slot_Entry, free_slots: ^[dynamic]u32, slot: u32) {
	if !is_valid_slot(slots, slot) do return
	slots[slot] = {}
	append(free_slots, slot)
}

// Allocates `byte_size` from the current frame's bump arena, falling back to a deferred temporary `Gpu_Heap`.
@(private = "file")
frame_alloc_bytes :: proc(
	device: ^gpu.Device,
	deferred: ^[dynamic]Deferred_Heap,
	retire_frame: u64,
	frame: ^Frame_Arena,
	byte_size: u64,
	loc := #caller_location,
) -> (res: gpu.Mem_Ptr, err: gpu.Error) {
	if mem_ptr, bump_err := gpu.bump_allocate(&frame.bump, byte_size, loc); bump_err == nil {
		return mem_ptr, nil
	}
	temp_heap := gpu.create_gpu_heap(device, byte_size, .Cpu_Visible, loc) or_return
	append(deferred, Deferred_Heap{heap = temp_heap, retire_frame = retire_frame})
	return temp_heap.range, nil
}

@(private = "file")
upload_texture_rect :: proc(
	device: ^gpu.Device,
	deferred: ^[dynamic]Deferred_Heap,
	retire_frame: u64,
	frame: ^Frame_Arena,
	commands: ^gpu.Command_Buffer,
	dst_tex: ^gpu.Texture,
	tex: ^imgui.TextureData,
	x, y, w, h: u32,
	loc := #caller_location,
) -> gpu.Error {
	if w == 0 || h == 0 do return nil
	row_bytes := u64(w) * u64(tex.BytesPerPixel)
	total_bytes := row_bytes * u64(h)
	if total_bytes == 0 do return nil

	staging := frame_alloc_bytes(device, deferred, retire_frame, frame, total_bytes, loc) or_return
	copy_strided_rect(staging.cpu, imgui.TextureData_GetPixelsAt(tex, i32(x), i32(y)), row_bytes, u64(imgui.TextureData_GetPitch(tex)), h)
	gpu.copy_memory_to_texture(commands, staging.gpu, dst_tex, {offset = {x, y, 0}, extent = {w, h, 1}}, loc)
	return nil
}

@(private = "file")
create_managed_texture :: proc(
	r: ^Renderer,
	frame: ^Frame_Arena,
	commands: ^gpu.Command_Buffer,
	tex: ^imgui.TextureData,
	loc := #caller_location,
) -> (err: gpu.Error) {
	slot := allocate_slot(&r.free_slots, loc) or_return
	placed: gpu.Placed_Texture
	defer if err != nil {
		gpu.texture_free(&r.tex_alloc, &placed, loc)
		append(&r.free_slots, slot)
	}

	tex_fmt, flags := managed_texture_format_and_flags(tex.Format == .Alpha8, r.is_srgb_target)
	placed = gpu.texture_allocate(&r.tex_alloc, {
		type = .Two_D, extent = {u32(tex.Width), u32(tex.Height), 1},
		mip_levels = 1, layer_count = 1, format = tex_fmt, usage = {.Sampled, .Transfer_Destination},
	}, loc) or_return
	gpu.write_texture_descriptor(r.tex_desc_heap, slot, placed.texture, .Sampled, {}, loc) or_return
	gpu.initialize_texture(commands, placed.texture, loc)
	upload_texture_rect(
		r.device, &r.deferred_heaps, r.frame_index + u64(r.frames_in_flight),
		frame, commands, placed.texture, tex, 0, 0, u32(tex.Width), u32(tex.Height), loc,
	) or_return

	r.slots[slot] = {in_use = true, owned = true, placed = placed, flags = flags}
	tex.BackendUserData = rawptr(uintptr(slot))
	imgui.TextureData_SetTexID(tex, pack_texture_id(slot, flags))
	imgui.TextureData_SetStatus(tex, .OK)
	return nil
}

@(private = "file")
destroy_managed_texture :: proc(
	tex_alloc: ^gpu.Texture_Allocator,
	slots: []Slot_Entry,
	free_slots: ^[dynamic]u32,
	tex: ^imgui.TextureData,
) {
	if tex == nil do return
	slot := u32(uintptr(tex.BackendUserData))
	if is_valid_owned_slot(slots, slot, true) {
		gpu.texture_free(tex_alloc, &slots[slot].placed)
		release_slot(slots, free_slots, slot)
	}
	tex.BackendUserData = nil
	imgui.TextureData_SetTexID(tex, 0)
	imgui.TextureData_SetStatus(tex, .Destroyed)
}

@(private = "file")
apply_render_state :: proc(
	pso: ^gpu.PSO,
	tex_heap: ^gpu.Texture_Descriptor_Heap,
	smp_heap: ^gpu.Sampler_Descriptor_Heap,
	commands: ^gpu.Command_Buffer,
	vp_w, vp_h: f32,
	loc := #caller_location,
) {
	gpu.set_texture_descriptor_heap(commands, tex_heap, loc)
	gpu.set_sampler_descriptor_heap(commands, smp_heap, loc)
	gpu.bind_pso(commands, pso, loc)
	gpu.set_viewport(commands, {width = vp_w, height = vp_h, max_depth = 1.0}, loc)
	gpu.set_depth_stencil(commands, {}, loc)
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

	cfg := resolve_config(config, gpu.get_device_caps(device, loc).max_sampled_descriptors)
	assert(cfg.max_textures >= 2, "device must support at least 2 sampled texture descriptors", loc)
	assert(cfg.per_frame_bytes >= 4096, "staging_heap_mb is too small for frames_in_flight", loc)

	r = {
		device           = device,
		allocator        = allocator,
		frames_in_flight = cfg.frames_in_flight,
		max_textures     = cfg.max_textures,
		is_srgb_target   = cfg.is_srgb_target,
	}
	defer if err != nil do destroy(&r)

	// 1. Graphics PSO (standard non-premultiplied alpha blending, no culling, no depth test).
	color_target := [1]gpu.Color_Target_Desc{{
		format = cfg.color_format,
		blend = {
			enabled = true,
			color   = {source = .Source_Alpha, destination = .One_Minus_Source_Alpha, operation = .Add},
			alpha   = {source = .One, destination = .One_Minus_Source_Alpha, operation = .Add},
		},
	}}
	r.pso = gpu.create_graphics_pso(device, {
		vertex         = {code = slice.to_bytes(IMGUI_VS_WORDS), entry_point = "vertexMain"},
		fragment       = {code = slice.to_bytes(IMGUI_FS_WORDS), entry_point = "fragmentMain"},
		color_targets  = color_target[:],
		depth_format   = config.depth_format,
		stencil_format = config.stencil_format,
		rasterization  = {cull = .None},
	}, loc) or_return

	// 2. Isolated bindless descriptor heaps (no slot collisions with the host application).
	r.tex_desc_heap = gpu.create_texture_descriptor_heap(device, cfg.max_textures, loc) or_return
	r.smp_desc_heap = gpu.create_sampler_descriptor_heap(device, 2, loc) or_return
	for filter, slot in ([2]gpu.Filter{.Linear, .Nearest}) {
		gpu.write_sampler_descriptor(r.smp_desc_heap, u32(slot), {
			min_filter = filter, mag_filter = filter, mip_filter = filter,
			address_u = .Clamp_To_Edge, address_v = .Clamp_To_Edge, address_w = .Clamp_To_Edge,
		}, loc) or_return
	}

	// 3. Dedicated Texture_Heap + Texture_Allocator for Dear ImGui dynamic textures (font atlases).
	r.tex_heap  = gpu.create_texture_heap(device, cfg.tex_heap_bytes, loc) or_return
	r.tex_alloc = gpu.texture_allocator_init(device, r.tex_heap, cfg.max_textures, allocator, loc) or_return

	// 4. Dedicated CPU-visible Gpu_Heap partitioned into per-frame Bump_Allocators.
	r.staging_heap = gpu.create_gpu_heap(device, cfg.staging_bytes, .Cpu_Visible, loc) or_return
	r.frames = make([]Frame_Arena, int(cfg.frames_in_flight), allocator, loc) or_return
	for i in u32(0) ..< cfg.frames_in_flight {
		r.frames[i].bump.range = gpu.mem_subrange(r.staging_heap.range, u64(i) * cfg.per_frame_bytes, cfg.per_frame_bytes, loc)
	}

	// 5. Slot bookkeeping (slot 0 reserved; push in reverse so slot 1 is allocated first).
	r.slots          = make([]Slot_Entry, int(cfg.max_textures), allocator, loc) or_return
	r.free_slots     = make([dynamic]u32, 0, int(cfg.max_textures - 1), allocator, loc) or_return
	for s := cfg.max_textures - 1; s >= 1; s -= 1 do append(&r.free_slots, s)
	r.deferred_heaps = make([dynamic]Deferred_Heap, 0, 4, allocator, loc) or_return

	// 6. Announce Vulkan 1.3 renderer capabilities to Dear ImGui 1.93.
	io := imgui.GetIO()
	io.BackendRendererName = "wvk_imgui"
	io.BackendFlags += {.RendererHasVtxOffset, .RendererHasTextures}
	platform_io := imgui.GetPlatformIO()
	platform_io.Renderer_TextureMaxWidth  = 4096
	platform_io.Renderer_TextureMaxHeight = 4096
	return r, nil
}

// Releases all GPU and CPU resources owned by the renderer backend.
// Call `gpu.wait_idle(device)` before calling `destroy`, and call `destroy` before `imgui.DestroyContext()`.
destroy :: proc(r: ^Renderer) {
	if r == nil do return
	if imgui.GetCurrentContext() != nil {
		platform_io := imgui.GetPlatformIO()
		if platform_io.Textures.Size > 0 && platform_io.Textures.Data != nil {
			for tex in (cast([^]^imgui.TextureData)platform_io.Textures.Data)[:platform_io.Textures.Size] {
				if tex != nil && (tex.RefCount == 1 || tex.BackendUserData != nil) {
					destroy_managed_texture(&r.tex_alloc, r.slots, &r.free_slots, tex)
				}
			}
		}
		io := imgui.GetIO()
		io.BackendRendererName = nil
		io.BackendFlags -= {.RendererHasVtxOffset, .RendererHasTextures}
		platform_io.Renderer_TextureMaxWidth  = 0
		platform_io.Renderer_TextureMaxHeight = 0
	}

	// Safety net: free any remaining owned textures if DestroyContext() was called first.
	for &slot in r.slots {
		if slot.in_use && slot.owned && slot.placed.texture != nil {
			gpu.texture_free(&r.tex_alloc, &slot.placed)
			slot = {}
		}
	}
	for dh in r.deferred_heaps do gpu.destroy_gpu_heap(dh.heap)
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
// MUST be called AFTER `imgui.Render()` and BEFORE `gpu.begin_render_pass()`.
prepare :: proc(r: ^Renderer, commands: ^gpu.Command_Buffer, draw_data: ^imgui.DrawData, loc := #caller_location) -> gpu.Error {
	assert(r != nil && r.device != nil, "wvk_imgui.prepare called on an uninitialized Renderer", loc)
	assert(commands != nil, "wvk_imgui.prepare requires a valid Command_Buffer", loc)

	r.frame_index += 1
	for i := len(r.deferred_heaps) - 1; i >= 0; i -= 1 {
		if r.deferred_heaps[i].retire_frame <= r.frame_index {
			gpu.destroy_gpu_heap(r.deferred_heaps[i].heap)
			unordered_remove(&r.deferred_heaps, i)
		}
	}

	frame := &r.frames[r.frame_index % u64(r.frames_in_flight)]
	gpu.bump_reset(&frame.bump, loc)
	frame.has_geometry, frame.vtx_gpu, frame.idx_gpu, frame.root_args = false, {}, {}, {}
	if draw_data == nil || !draw_data.Valid do return nil

	retire_frame := r.frame_index + u64(r.frames_in_flight)

	// 1. Handle Dear ImGui 1.93 dynamic texture lifecycle (Create / Update / Destroy).
	uploaded_any, emitted_pre_update_barrier: bool
	if draw_data.Textures != nil && draw_data.Textures.Size > 0 && draw_data.Textures.Data != nil {
		for tex in (cast([^]^imgui.TextureData)draw_data.Textures.Data)[:draw_data.Textures.Size] {
			if tex == nil do continue
			switch tex.Status {
			case .OK, .Destroyed:
				continue
			case .WantCreate:
				create_managed_texture(r, frame, commands, tex, loc) or_return
				uploaded_any = true
			case .WantUpdates:
				slot := u32(uintptr(tex.BackendUserData))
				if !is_valid_owned_slot(r.slots, slot, true) do continue
				if !emitted_pre_update_barrier {
					gpu.barrier(commands, {.Fragment}, {.Shader_Read}, {.Transfer}, {.Transfer_Write}, loc)
					emitted_pre_update_barrier = true
				}
				rect := tex.UpdateRect
				upload_texture_rect(
					r.device, &r.deferred_heaps, retire_frame, frame, commands,
					r.slots[slot].placed.texture, tex, u32(rect.x), u32(rect.y), u32(rect.w), u32(rect.h), loc,
				) or_return
				imgui.TextureData_SetStatus(tex, .OK)
				uploaded_any = true
			case .WantDestroy:
				if tex.UnusedFrames >= i32(r.frames_in_flight) {
					destroy_managed_texture(&r.tex_alloc, r.slots, &r.free_slots, tex)
				}
			}
		}
	}
	if uploaded_any do gpu.barrier(commands, {.Transfer}, {.Transfer_Write}, {.Fragment}, {.Shader_Read}, loc)

	// 2. Upload all vertex/index buffers and reserve per-draw root argument structs.
	if draw_data.TotalVtxCount <= 0 || draw_data.TotalIdxCount <= 0 || draw_data.CmdLists.Size <= 0 do return nil
	cmd_lists := (cast([^]^imgui.DrawList)draw_data.CmdLists.Data)[:draw_data.CmdLists.Size]
	total_cmds: u64
	for dl in cmd_lists do total_cmds += u64(dl.CmdBuffer.Size)
	if total_cmds == 0 do return nil

	vtx_mem  := frame_alloc_bytes(r.device, &r.deferred_heaps, retire_frame, frame, u64(draw_data.TotalVtxCount) * size_of(imgui.DrawVert), loc) or_return
	idx_mem  := frame_alloc_bytes(r.device, &r.deferred_heaps, retire_frame, frame, u64(draw_data.TotalIdxCount) * size_of(imgui.DrawIdx), loc) or_return
	root_mem := frame_alloc_bytes(r.device, &r.deferred_heaps, retire_frame, frame, total_cmds * size_of(ImGui_Root_Args), loc) or_return

	vtx_dst, idx_dst := uintptr(vtx_mem.cpu), uintptr(idx_mem.cpu)
	for dl in cmd_lists {
		if n := int(dl.VtxBuffer.Size) * size_of(imgui.DrawVert); n > 0 {
			mem.copy_non_overlapping(rawptr(vtx_dst), dl.VtxBuffer.Data, n)
			vtx_dst += uintptr(n)
		}
		if n := int(dl.IdxBuffer.Size) * size_of(imgui.DrawIdx); n > 0 {
			mem.copy_non_overlapping(rawptr(idx_dst), dl.IdxBuffer.Data, n)
			idx_dst += uintptr(n)
		}
	}

	frame.vtx_gpu      = vtx_mem.gpu
	frame.idx_gpu      = idx_mem.gpu
	frame.root_args    = gpu.mem_as_slice(root_mem, ImGui_Root_Args, total_cmds, 0, loc)
	frame.has_geometry = true
	return nil
}

// Records Dear ImGui draw commands into an active render pass matching `Config`.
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
	if draw_data == nil || !draw_data.Valid do return

	fb_w := draw_data.DisplaySize.x * draw_data.FramebufferScale.x
	fb_h := draw_data.DisplaySize.y * draw_data.FramebufferScale.y
	if fb_w <= 0.0 || fb_h <= 0.0 do return

	frame := &r.frames[r.frame_index % u64(r.frames_in_flight)]
	if !frame.has_geometry || draw_data.CmdLists.Size <= 0 do return

	vp_w, vp_h := compute_viewport_extent(fb_w, fb_h, pre_transform)
	apply_render_state(r.pso, r.tex_desc_heap, r.smp_desc_heap, commands, vp_w, vp_h, loc)

	scale, translate := compute_projection(draw_data.DisplayPos, draw_data.DisplaySize)
	base_flags := IMGUI_FLAG_SRGB_TARGET if r.is_srgb_target else u32(0)
	platform_io := imgui.GetPlatformIO()
	active_sampler := SAMPLER_SLOT_LINEAR

	global_vtx_offset, global_idx_offset: u32
	root_cursor := 0

	for dl in (cast([^]^imgui.DrawList)draw_data.CmdLists.Data)[:draw_data.CmdLists.Size] {
		if dl.CmdBuffer.Size > 0 {
			for &cmd in (cast([^]imgui.DrawCmd)dl.CmdBuffer.Data)[:dl.CmdBuffer.Size] {
				if cmd.UserCallback != nil {
					if cmd.UserCallback == platform_io.DrawCallback_ResetRenderState {
						apply_render_state(r.pso, r.tex_desc_heap, r.smp_desc_heap, commands, vp_w, vp_h, loc)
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

				scissor, visible := compute_physical_scissor(cmd.ClipRect, draw_data.DisplayPos, draw_data.FramebufferScale, fb_w, fb_h, vp_w, vp_h, pre_transform)
				if !visible do continue

				tex_slot, tex_flags := unpack_texture_id(imgui.DrawCmd_GetTexID(&cmd))
				if !is_valid_slot(r.slots, tex_slot) do continue
				if root_cursor >= gpu.slice_len(frame.root_args) do break

				frame.root_args.cpu[root_cursor] = build_root_args(frame.vtx_gpu.ptr, scale, translate, tex_slot, active_sampler, base_flags | tex_flags, pre_transform)
				root_ptr := gpu.slice_to_ptr(gpu.subslice(frame.root_args, root_cursor, root_cursor + 1, loc), loc)
				root_cursor += 1

				gpu.set_scissor(commands, scissor, loc)
				gpu.draw_indexed(
					commands, root_ptr.gpu, frame.idx_gpu, .Uint16,
					cmd.ElemCount, 1, cmd.IdxOffset + global_idx_offset, i32(cmd.VtxOffset + global_vtx_offset), 0, loc,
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

// Registers an external `^gpu.Texture` into the backend's bindless descriptor heap.
register_texture :: proc(
	r: ^Renderer,
	texture: ^gpu.Texture,
	mode: Texture_Display_Mode = .Color,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> (ref: imgui.TextureRef, err: gpu.Error) {
	assert(r != nil && r.device != nil, "wvk_imgui.register_texture called on an uninitialized Renderer", loc)
	assert(texture != nil, "wvk_imgui.register_texture requires a non-nil texture", loc)
	slot := allocate_slot(&r.free_slots, loc) or_return
	defer if err != nil do append(&r.free_slots, slot)
	gpu.write_texture_descriptor(r.tex_desc_heap, slot, texture, .Sampled, desc, loc) or_return
	flags := display_mode_flags(mode)
	r.slots[slot] = {in_use = true, owned = false, flags = flags}
	return {_TexID = pack_texture_id(slot, flags)}, nil
}

// Rebinds an existing registered `imgui.TextureRef` to a new `^gpu.Texture`.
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
	assert(is_valid_owned_slot(r.slots, slot, false), "invalid external TextureRef", loc)
	return gpu.write_texture_descriptor(r.tex_desc_heap, slot, texture, .Sampled, desc, loc)
}

// Unregisters a user texture slot previously returned by `register_texture`.
unregister_texture :: proc(r: ^Renderer, ref: imgui.TextureRef) {
	if r == nil do return
	slot, _ := unpack_texture_id(ref._TexID)
	if is_valid_owned_slot(r.slots, slot, false) do release_slot(r.slots, &r.free_slots, slot)
}
