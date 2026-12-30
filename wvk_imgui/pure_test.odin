#+test
package wvk_imgui

import "core:testing"
import gpu ".."
import imgui "../odin-imgui"

// -----------------------------------------------------------------------------
// Pure Functional Core Unit Tests (Zero GPU / ImGui Context Required)
// -----------------------------------------------------------------------------

@(test)
test_imgui_pure_helpers :: proc(t: ^testing.T) {
	// Format & texture ID packing
	testing.expect(t, is_srgb_format(.Bgra8_Srgb) && is_srgb_format(.Rgba8_Srgb) && !is_srgb_format(.Rgba8_Unorm))
	id := pack_texture_id(42, IMGUI_FLAG_ALPHA8 | IMGUI_FLAG_FORCE_OPAQUE)
	slot, flags := unpack_texture_id(id)
	testing.expect_value(t, slot, u32(42))
	testing.expect_value(t, flags, IMGUI_FLAG_ALPHA8 | IMGUI_FLAG_FORCE_OPAQUE)

	// Display mode & managed format flags
	testing.expect_value(t, display_mode_flags(.Color), u32(0))
	testing.expect_value(t, display_mode_flags(.Color_Opaque), IMGUI_FLAG_FORCE_OPAQUE)
	testing.expect_value(t, display_mode_flags(.Depth_Grayscale), IMGUI_FLAG_DEPTH_GRAYSCALE)

	f_a8, fl_a8 := managed_texture_format_and_flags(true, true)
	testing.expect(t, f_a8 == .R8_Unorm && fl_a8 == IMGUI_FLAG_ALPHA8)
	f_srgb, fl_srgb := managed_texture_format_and_flags(false, true)
	testing.expect(t, f_srgb == .Rgba8_Srgb && fl_srgb == 0)
	f_lin, fl_lin := managed_texture_format_and_flags(false, false)
	testing.expect(t, f_lin == .Rgba8_Unorm && fl_lin == 0)

	// Config resolution & clamping
	cfg := resolve_config({}, 32)
	testing.expect(t, cfg.color_format == .Bgra8_Srgb && cfg.frames_in_flight == 2 && cfg.max_textures == 32 && cfg.is_srgb_target)
	testing.expect_value(t, cfg.per_frame_bytes % gpu.BUMP_ALLOCATOR_ALIGNMENT, u64(0))

	// DPI scale resolution
	testing.expect_value(t, resolve_dpi_scale(2.0, 1.5), f32(2.0))
	testing.expect_value(t, resolve_dpi_scale(0.0, 1.5), f32(1.5))
	testing.expect_value(t, resolve_dpi_scale(0.0, 0.0), f32(1.0))
	testing.expect_value(t, resolve_dpi_scale(-1.0, -2.0), f32(1.0))

	// Viewport & projection
	vw, vh := compute_viewport_extent(1280, 720, .Identity)
	testing.expect(t, vw == 1280 && vh == 720)
	vw90, vh90 := compute_viewport_extent(1280, 720, .Rotate_90)
	testing.expect(t, vw90 == 720 && vh90 == 1280)
	sc, tr := compute_projection({10, 20}, {100, 200})
	testing.expect_value(t, sc, [2]f32{0.02, 0.01})
	testing.expect_value(t, tr, [2]f32{-1.2, -1.2})

	// Physical scissor clipping + all 4 pre-rotations
	s0, ok0 := compute_physical_scissor({10, 20, 110, 70}, {0, 0}, {1, 1}, 200, 100, 200, 100, .Identity)
	testing.expect(t, ok0 && s0 == {x = 10, y = 20, width = 100, height = 50})
	s90, ok90 := compute_physical_scissor({10, 20, 110, 70}, {0, 0}, {1, 1}, 200, 100, 100, 200, .Rotate_90)
	testing.expect(t, ok90 && s90 == {x = 30, y = 10, width = 50, height = 100})
	s180, ok180 := compute_physical_scissor({10, 20, 110, 70}, {0, 0}, {1, 1}, 200, 100, 200, 100, .Rotate_180)
	testing.expect(t, ok180 && s180 == {x = 90, y = 30, width = 100, height = 50})
	s270, ok270 := compute_physical_scissor({10, 20, 110, 70}, {0, 0}, {1, 1}, 200, 100, 100, 200, .Rotate_270)
	testing.expect(t, ok270 && s270 == {x = 20, y = 90, width = 50, height = 100})
	_, offscreen := compute_physical_scissor({300, 0, 400, 50}, {0, 0}, {1, 1}, 200, 100, 200, 100, .Identity)
	testing.expect(t, !offscreen)

	// Strided rect copy (contiguous & pitched)
	src := [12]u8{1, 2, 99, 99, 3, 4, 99, 99, 5, 6, 99, 99}
	dst: [6]u8
	copy_strided_rect(&dst[0], &src[0], 2, 4, 3)
	testing.expect_value(t, dst, [6]u8{1, 2, 3, 4, 5, 6})

	// Slot validation
	slots := [4]Slot_Entry{
		{},
		{in_use = true, owned = true},
		{in_use = true, owned = false},
		{},
	}
	testing.expect(t, !is_valid_slot(slots[:], 0))
	testing.expect(t, is_valid_owned_slot(slots[:], 1, true) && !is_valid_owned_slot(slots[:], 1, false))
	testing.expect(t, is_valid_owned_slot(slots[:], 2, false) && !is_valid_owned_slot(slots[:], 2, true))
	testing.expect(t, !is_valid_slot(slots[:], 3) && !is_valid_slot(slots[:], 99))
}

// -----------------------------------------------------------------------------
// Headless GPU Integration Test (Full Prepare + Render + Register Texture Cycle)
// -----------------------------------------------------------------------------

@(test)
test_imgui_headless_gpu_render :: proc(t: ^testing.T) {
	device, dev_err := gpu.create_device()
	if !testing.expect(t, dev_err == nil, "create_device failed") do return
	defer gpu.destroy_device(device)

	imgui_ctx := imgui.CreateContext()
	defer imgui.DestroyContext(imgui_ctx)
	imgui.SetCurrentContext(imgui_ctx)

	io := imgui.GetIO()
	io.DisplaySize = {256, 128}
	io.DisplayFramebufferScale = {1, 1}
	io.DeltaTime = 1.0 / 60.0
	io.IniFilename = nil

	r, r_err := init(device, {color_format = .Rgba8_Srgb, frames_in_flight = 2, texture_heap_mb = 8, staging_heap_mb = 2})
	if !testing.expect(t, r_err == nil, "wvk_imgui.init failed") do return
	defer {
		_ = gpu.wait_idle(device)
		destroy(&r)
	}

	// Offscreen color target + user texture for register/update/unregister
	tex_heap, th_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
	if !testing.expect(t, th_err == nil) do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_alloc, ta_err := gpu.texture_allocator_init(device, tex_heap, 8)
	if !testing.expect(t, ta_err == nil) do return
	defer gpu.texture_allocator_destroy(&tex_alloc)

	rt, rt_err := gpu.texture_allocate(&tex_alloc, {type = .Two_D, extent = {256, 128, 1}, format = .Rgba8_Srgb, usage = {.Color_Attachment, .Sampled}})
	if !testing.expect(t, rt_err == nil) do return
	defer gpu.texture_free(&tex_alloc, &rt)

	rt_view, rv_err := gpu.create_render_view(rt.texture)
	if !testing.expect(t, rv_err == nil) do return
	defer gpu.destroy_render_view(rt_view)

	user_tex, ut_err := gpu.texture_allocate(&tex_alloc, {type = .Two_D, extent = {16, 16, 1}, format = .Rgba8_Unorm, usage = {.Sampled}})
	if !testing.expect(t, ut_err == nil) do return
	defer gpu.texture_free(&tex_alloc, &user_tex)

	ref, reg_err := register_texture(&r, user_tex.texture, .Color_Opaque)
	if !testing.expect(t, reg_err == nil) do return
	testing.expect(t, update_registered_texture(&r, ref, user_tex.texture) == nil)
	defer unregister_texture(&r, ref)

	pool, p_err := gpu.create_command_pool(device, .Main)
	if !testing.expect(t, p_err == nil) do return
	defer gpu.destroy_command_pool(pool)

	sem, s_err := gpu.create_timeline_semaphore(device, 0)
	if !testing.expect(t, s_err == nil) do return
	defer gpu.destroy_timeline_semaphore(sem)

	imgui.NewFrame()
	if imgui.Begin("Headless Test") {
		imgui.Text("Hello wvk_reduce")
		imgui.Image(ref, {16, 16})
	}
	imgui.End()
	imgui.Render()

	cmd, b_err := gpu.begin_commands(pool)
	if !testing.expect(t, b_err == nil) do return
	gpu.initialize_texture(cmd, rt.texture)
	gpu.initialize_texture(cmd, user_tex.texture)
	if !testing.expect(t, prepare(&r, cmd, imgui.GetDrawData()) == nil) do return

	gpu.begin_render_pass(cmd, {colors = {{render_view = rt_view, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}}})
	render(&r, cmd, imgui.GetDrawData(), .Identity)
	gpu.end_render_pass(cmd)
	if !testing.expect(t, gpu.end_commands(cmd) == nil) do return

	pt := gpu.Timeline_Point{semaphore = sem, value = 1}
	if !testing.expect(t, gpu.submit(device, {commands = {cmd}, completion = pt}) == nil) do return
	testing.expect(t, gpu.wait_timeline(pt) == nil)
}
