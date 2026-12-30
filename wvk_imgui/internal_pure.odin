#+private
package wvk_imgui

import "core:math"
import "core:mem"
import gpu ".."
import imgui "../odin-imgui"

// -----------------------------------------------------------------------------
// Pure Functional Core for wvk_imgui (Logan Smith Method)
// - ZERO `gpu.*` or `imgui.*` FFI calls (only data types / enums)
// - ZERO mutable global state
// - 100% `proc "contextless"` (compiler-verified absence of implicit `context`)
// -----------------------------------------------------------------------------

IMGUI_VS_WORDS :: #load("imgui_wvk_vs.spv", []u32)
IMGUI_FS_WORDS :: #load("imgui_wvk_fs.spv", []u32)

// Shader bit flags matching `imgui_wvk.hlsl`.
IMGUI_FLAG_SRGB_TARGET     :: u32(1) << 0
IMGUI_FLAG_ALPHA8          :: u32(1) << 1
IMGUI_FLAG_FORCE_OPAQUE    :: u32(1) << 2
IMGUI_FLAG_DEPTH_GRAYSCALE :: u32(1) << 3

SAMPLER_SLOT_LINEAR  :: u32(0)
SAMPLER_SLOT_NEAREST :: u32(1)

// Binary layout assertions matching `imgui_wvk.hlsl` (`-fvk-use-scalar-layout`).
#assert(size_of(imgui.DrawVert) == 20)
#assert(size_of(imgui.DrawIdx) == 2)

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

Slot_Entry :: struct {
	in_use: bool,
	owned:  bool, // `true` for Dear ImGui managed `TextureData`, `false` for user `register_texture`.
	placed: gpu.Placed_Texture,
	flags:  u32,
}

Frame_Arena :: struct {
	bump:         gpu.Bump_Allocator,
	has_geometry: bool,
	vtx_gpu:      gpu.Gpu_Ptr,
	idx_gpu:      gpu.Gpu_Ptr,
	root_args:    gpu.Slice(ImGui_Root_Args),
}

Deferred_Heap :: struct {
	heap:         gpu.Gpu_Heap,
	retire_frame: u64,
}

Resolved_Config :: struct {
	color_format:     gpu.Format,
	frames_in_flight: u32,
	tex_heap_bytes:   u64,
	staging_bytes:    u64,
	per_frame_bytes:  u64,
	max_textures:     u32,
	is_srgb_target:   bool,
}

@(rodata)
DISPLAY_MODE_FLAGS := [Texture_Display_Mode]u32{
	.Color           = 0,
	.Color_Opaque    = IMGUI_FLAG_FORCE_OPAQUE,
	.Depth_Grayscale = IMGUI_FLAG_DEPTH_GRAYSCALE,
}

is_srgb_format :: proc "contextless" (format: gpu.Format) -> bool {
	#partial switch format {
	case .R8_Srgb, .Rg8_Srgb, .Rgba8_Srgb, .Bgra8_Srgb:
		return true
	}
	return false
}

pack_texture_id :: #force_inline proc "contextless" (slot, flags: u32) -> imgui.TextureID {
	return imgui.TextureID(u64(slot) | (u64(flags) << 32))
}

unpack_texture_id :: #force_inline proc "contextless" (id: imgui.TextureID) -> (slot, flags: u32) {
	raw := u64(id)
	return u32(raw & 0xFFFF_FFFF), u32(raw >> 32)
}

display_mode_flags :: #force_inline proc "contextless" (mode: Texture_Display_Mode) -> u32 {
	return DISPLAY_MODE_FLAGS[mode]
}

managed_texture_format_and_flags :: proc "contextless" (is_alpha8, is_srgb_target: bool) -> (gpu.Format, u32) {
	if is_alpha8 do return .R8_Unorm, IMGUI_FLAG_ALPHA8
	return .Rgba8_Srgb if is_srgb_target else .Rgba8_Unorm, 0
}

resolve_config :: proc "contextless" (config: Config, max_sampled_descriptors: u32) -> Resolved_Config {
	color_format     := config.color_format     if config.color_format != .Undefined else .Bgra8_Srgb
	frames_in_flight := config.frames_in_flight if config.frames_in_flight > 0       else 2
	tex_heap_mb      := config.texture_heap_mb  if config.texture_heap_mb > 0        else 32
	staging_heap_mb  := config.staging_heap_mb  if config.staging_heap_mb > 0        else 8
	max_textures     := min(config.max_textures if config.max_textures >= 2 else 64, max_sampled_descriptors)
	staging_bytes    := u64(staging_heap_mb) * 1024 * 1024
	return {
		color_format     = color_format,
		frames_in_flight = frames_in_flight,
		tex_heap_bytes   = u64(tex_heap_mb) * 1024 * 1024,
		staging_bytes    = staging_bytes,
		per_frame_bytes  = (staging_bytes / u64(frames_in_flight)) & ~u64(gpu.BUMP_ALLOCATOR_ALIGNMENT - 1),
		max_textures     = max_textures,
		is_srgb_target   = is_srgb_format(color_format),
	}
}

resolve_dpi_scale :: proc "contextless" (requested, detected: f32) -> f32 {
	scale := requested if requested > 0.0 else detected
	return scale if scale > 0.0 else 1.0
}

is_valid_slot :: #force_inline proc "contextless" (slots: []Slot_Entry, slot: u32) -> bool {
	return slot > 0 && int(slot) < len(slots) && slots[slot].in_use
}

is_valid_owned_slot :: #force_inline proc "contextless" (slots: []Slot_Entry, slot: u32, owned: bool) -> bool {
	return is_valid_slot(slots, slot) && slots[slot].owned == owned
}

compute_viewport_extent :: proc "contextless" (fb_w, fb_h: f32, pre_transform: gpu.Surface_Transform) -> (vp_w, vp_h: f32) {
	if pre_transform == .Rotate_90 || pre_transform == .Rotate_270 do return fb_h, fb_w
	return fb_w, fb_h
}

compute_projection :: proc "contextless" (display_pos, display_size: [2]f32) -> (scale, translate: [2]f32) {
	scale = {2.0 / display_size.x, 2.0 / display_size.y}
	translate = {-1.0 - display_pos.x * scale.x, -1.0 - display_pos.y * scale.y}
	return
}

compute_physical_scissor :: proc "contextless" (
	clip_rect: [4]f32,
	clip_off, clip_scale: [2]f32,
	fb_w, fb_h, vp_w, vp_h: f32,
	pre_transform: gpu.Surface_Transform,
) -> (scissor: gpu.Scissor, visible: bool) {
	min_x := clamp((clip_rect.x - clip_off.x) * clip_scale.x, 0.0, fb_w)
	min_y := clamp((clip_rect.y - clip_off.y) * clip_scale.y, 0.0, fb_h)
	max_x := clamp((clip_rect.z - clip_off.x) * clip_scale.x, 0.0, fb_w)
	max_y := clamp((clip_rect.w - clip_off.y) * clip_scale.y, 0.0, fb_h)
	if max_x <= min_x || max_y <= min_y do return {}, false

	pmin_x, pmin_y, pmax_x, pmax_y: f32
	switch pre_transform {
	case .Identity:   pmin_x, pmin_y, pmax_x, pmax_y = min_x, min_y, max_x, max_y
	case .Rotate_90:  pmin_x, pmax_x, pmin_y, pmax_y = fb_h - max_y, fb_h - min_y, min_x, max_x
	case .Rotate_180: pmin_x, pmax_x, pmin_y, pmax_y = fb_w - max_x, fb_w - min_x, fb_h - max_y, fb_h - min_y
	case .Rotate_270: pmin_x, pmax_x, pmin_y, pmax_y = min_y, max_y, fb_w - max_x, fb_w - min_x
	}
	sx0 := i32(math.floor(clamp(pmin_x, 0.0, vp_w)))
	sy0 := i32(math.floor(clamp(pmin_y, 0.0, vp_h)))
	sx1 := i32(math.ceil(clamp(pmax_x, 0.0, vp_w)))
	sy1 := i32(math.ceil(clamp(pmax_y, 0.0, vp_h)))
	if sx1 <= sx0 || sy1 <= sy0 do return {}, false
	return {x = sx0, y = sy0, width = u32(sx1 - sx0), height = u32(sy1 - sy0)}, true
}

build_root_args :: #force_inline proc "contextless" (
	vtx_ptr: rawptr,
	scale, translate: [2]f32,
	tex_slot, sampler, flags: u32,
	pre_transform: gpu.Surface_Transform,
) -> ImGui_Root_Args {
	return {
		vertices      = vtx_ptr,
		scale         = scale,
		translate     = translate,
		texture_index = tex_slot,
		sampler_index = sampler,
		flags         = flags,
		rot_steps     = u32(pre_transform),
	}
}

copy_strided_rect :: proc "contextless" (dst, src: rawptr, row_bytes, src_pitch: u64, height: u32) {
	if src_pitch == row_bytes {
		mem.copy_non_overlapping(dst, src, int(row_bytes * u64(height)))
		return
	}
	dst_base, src_base := uintptr(dst), uintptr(src)
	for row in u64(0) ..< u64(height) {
		mem.copy_non_overlapping(rawptr(dst_base + uintptr(row * row_bytes)), rawptr(src_base + uintptr(row * src_pitch)), int(row_bytes))
	}
}
