package wvk_imgui

import gpu ".."
import imgui "../odin-imgui"

// -----------------------------------------------------------------------------
// Shared Platform Wrapper Infrastructure (Used by sdl3, glfw & windows backends)
// -----------------------------------------------------------------------------

Theme :: enum u8 {
	Dark = 0,
	Light,
	Classic,
}

// Common configuration shared across SDL3, GLFW, and Win32 platform wrappers.
// Zero-valued fields select sensible defaults (`.Bgra8_Srgb`, 2 frames in flight, Dark theme, auto DPI).
Platform_Config :: struct {
	using renderer:   Config,
	theme:            Theme,
	enable_docking:   bool,
	enable_keyboard:  bool,
	enable_gamepad:   bool,
	disable_ini_file: bool,
	dpi_scale:        f32, // <= 0 auto-detects via the platform window API.
}

// Combined platform + `wvk` Vulkan 1.3 renderer context for Dear ImGui.
Platform_Context :: struct {
	imgui_ctx:    ^imgui.Context,
	renderer:     Renderer,
	frame_active: bool,
}

// Creates and configures a Dear ImGui context (flags, theme, DPI scaling) prior to platform backend init.
platform_setup_context :: proc(config: Platform_Config, detected_dpi: f32) -> ^imgui.Context {
	imgui_ctx := imgui.CreateContext()
	imgui.SetCurrentContext(imgui_ctx)

	io := imgui.GetIO()
	if config.enable_docking   do io.ConfigFlags += {.DockingEnable}
	if config.enable_keyboard  do io.ConfigFlags += {.NavEnableKeyboard}
	if config.enable_gamepad   do io.ConfigFlags += {.NavEnableGamepad}
	if config.disable_ini_file do io.IniFilename = nil

	switch config.theme {
	case .Dark:    imgui.StyleColorsDark()
	case .Light:   imgui.StyleColorsLight()
	case .Classic: imgui.StyleColorsClassic()
	}

	scale := resolve_dpi_scale(config.dpi_scale, detected_dpi)
	style := imgui.GetStyle()
	if scale != 1.0 do imgui.Style_ScaleAllSizes(style, scale)
	style.FontScaleDpi = scale
	return imgui_ctx
}

// Completes initialization of `wvk_imgui.Renderer`, tearing down platform & ImGui context on error.
platform_finish_init :: proc(
	imgui_ctx: ^imgui.Context,
	device: ^gpu.Device,
	renderer_cfg: Config,
	shutdown_fn: proc "c" (),
	allocator := context.allocator,
	loc := #caller_location,
) -> (ctx: Platform_Context, err: gpu.Error) {
	renderer, r_err := init(device, renderer_cfg, allocator, loc)
	if r_err != nil {
		if shutdown_fn != nil do shutdown_fn()
		imgui.DestroyContext(imgui_ctx)
		return {}, r_err
	}
	return {imgui_ctx = imgui_ctx, renderer = renderer}, nil
}

// Shuts down `wvk_imgui`, calls the platform `shutdown_fn`, and destroys the Dear ImGui context.
platform_destroy :: proc(ctx: ^Platform_Context, shutdown_fn: proc "c" ()) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.EndFrame()
		ctx.frame_active = false
	}
	destroy(&ctx.renderer)
	if shutdown_fn != nil do shutdown_fn()
	imgui.DestroyContext(ctx.imgui_ctx)
	ctx^ = {}
}

// Starts a new Dear ImGui frame, safely closing any prior unrendered frame (e.g. minimized skip).
platform_begin_frame :: proc(ctx: ^Platform_Context, new_frame_fn: proc "c" ()) {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui platform begin_frame called on an uninitialized Context")
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.EndFrame()
		ctx.frame_active = false
	}
	if new_frame_fn != nil do new_frame_fn()
	imgui.NewFrame()
	ctx.frame_active = true
}

// Finalizes the ImGui frame (`imgui.Render`) and uploads dynamic textures + vertex/index buffers.
// MUST be called OUTSIDE any `gpu.begin_render_pass` / `gpu.end_render_pass` block.
platform_prepare :: proc(ctx: ^Platform_Context, commands: ^gpu.Command_Buffer, loc := #caller_location) -> gpu.Error {
	if ctx == nil || ctx.imgui_ctx == nil do return nil
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.Render()
		ctx.frame_active = false
	}
	return prepare(&ctx.renderer, commands, imgui.GetDrawData(), loc)
}

// Draws the prepared Dear ImGui frame inside an active render pass.
platform_render :: proc(
	ctx: ^Platform_Context,
	commands: ^gpu.Command_Buffer,
	pre_transform: gpu.Surface_Transform = .Identity,
	loc := #caller_location,
) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	imgui.SetCurrentContext(ctx.imgui_ctx)
	render(&ctx.renderer, commands, imgui.GetDrawData(), pre_transform, loc)
}

platform_want_capture_mouse :: proc(ctx: ^Platform_Context) -> bool {
	if ctx == nil || ctx.imgui_ctx == nil do return false
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui.GetIO().WantCaptureMouse
}

platform_want_capture_keyboard :: proc(ctx: ^Platform_Context) -> bool {
	if ctx == nil || ctx.imgui_ctx == nil do return false
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui.GetIO().WantCaptureKeyboard
}

platform_register_texture :: proc(
	ctx: ^Platform_Context,
	texture: ^gpu.Texture,
	mode: Texture_Display_Mode = .Color,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> (imgui.TextureRef, gpu.Error) {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui platform register_texture called on an uninitialized Context", loc)
	return register_texture(&ctx.renderer, texture, mode, desc, loc)
}

platform_update_registered_texture :: proc(
	ctx: ^Platform_Context,
	ref: imgui.TextureRef,
	texture: ^gpu.Texture,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> gpu.Error {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui platform update_registered_texture called on an uninitialized Context", loc)
	return update_registered_texture(&ctx.renderer, ref, texture, desc, loc)
}

platform_unregister_texture :: proc(ctx: ^Platform_Context, ref: imgui.TextureRef) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	unregister_texture(&ctx.renderer, ref)
}
