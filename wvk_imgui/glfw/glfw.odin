package wvk_imgui_glfw

import gpu "../.."
import core ".."
import imgui "../../odin-imgui"
import imgui_glfw "../../odin-imgui/imgui_impl_glfw"
import "vendor:glfw"

// Re-export texture display modes so callers only need to import `wvk_imgui/glfw`.
Texture_Display_Mode :: core.Texture_Display_Mode

Theme :: enum u8 {
	Dark = 0,
	Light,
	Classic,
}

// All-in-one configuration for GLFW + Dear ImGui + `wvk`.
// Zero-valued fields automatically install GLFW callbacks (chained with any existing callbacks),
// select `.Bgra8_Srgb`, 2 frames in flight, Dark theme, and auto DPI scale.
Config :: struct {
	using renderer:   core.Config,
	theme:            Theme,
	enable_docking:   bool,
	enable_keyboard:  bool,
	enable_gamepad:   bool,
	disable_ini_file: bool,
	manual_callbacks: bool, // Set `true` only if you forward GLFW callbacks to `imgui_impl_glfw` yourself.
	dpi_scale:        f32,  // <= 0 auto-detects via `ImGui_ImplGlfw_GetContentScaleForWindow`.
}

// Combined GLFW platform + `wvk` Vulkan 1.3 renderer context for Dear ImGui.
Context :: struct {
	imgui_ctx:    ^imgui.Context,
	renderer:     core.Renderer,
	frame_active: bool,
}

// Creates a Dear ImGui context, initializes `imgui_impl_glfw` for Vulkan, and initializes `wvk_imgui`.
init :: proc(
	window: glfw.WindowHandle,
	device: ^gpu.Device,
	config: Config = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (ctx: Context, err: gpu.Error) {
	assert(window != nil, "wvk_imgui_glfw.init requires a non-nil GLFW window handle", loc)
	assert(device != nil, "wvk_imgui_glfw.init requires a non-nil wvk.Device", loc)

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

	scale := config.dpi_scale
	if scale <= 0.0 {
		scale = imgui_glfw.GetContentScaleForWindow(window)
	}
	if scale <= 0.0 {
		scale = 1.0
	}
	style := imgui.GetStyle()
	if scale != 1.0 {
		imgui.Style_ScaleAllSizes(style, scale)
	}
	style.FontScaleDpi = scale

	if !imgui_glfw.InitForVulkan(window, !config.manual_callbacks) {
		imgui.DestroyContext(imgui_ctx)
		return {}, gpu.Unsupported_Error{
			reason   = .Feature_Unsupported,
			detail   = "ImGui_ImplGlfw_InitForVulkan failed",
			location = loc,
		}
	}

	renderer, r_err := core.init(device, config.renderer, allocator, loc)
	if r_err != nil {
		imgui_glfw.Shutdown()
		imgui.DestroyContext(imgui_ctx)
		return {}, r_err
	}

	return Context{
		imgui_ctx = imgui_ctx,
		renderer  = renderer,
	}, nil
}

// Shuts down `wvk_imgui`, `imgui_impl_glfw`, and destroys the Dear ImGui context.
// Call `gpu.wait_idle(device)` before `destroy`.
destroy :: proc(ctx: ^Context) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.EndFrame()
		ctx.frame_active = false
	}
	core.destroy(&ctx.renderer)
	imgui_glfw.Shutdown()
	imgui.DestroyContext(ctx.imgui_ctx)
	ctx^ = {}
}

// Starts a new Dear ImGui frame. Safely closes a prior unrendered frame (e.g. minimized window skip).
begin_frame :: proc(ctx: ^Context) {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui_glfw.begin_frame called on an uninitialized Context")
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.EndFrame()
		ctx.frame_active = false
	}
	imgui_glfw.NewFrame()
	imgui.NewFrame()
	ctx.frame_active = true
}

// Finalizes the ImGui frame (`imgui.Render`) and uploads dynamic textures + vertex/index buffers.
// MUST be called OUTSIDE any `gpu.begin_render_pass` / `gpu.end_render_pass` block.
prepare :: proc(ctx: ^Context, commands: ^gpu.Command_Buffer, loc := #caller_location) -> gpu.Error {
	if ctx == nil || ctx.imgui_ctx == nil do return nil
	imgui.SetCurrentContext(ctx.imgui_ctx)
	if ctx.frame_active {
		imgui.Render()
		ctx.frame_active = false
	}
	return core.prepare(&ctx.renderer, commands, imgui.GetDrawData(), loc)
}

// Draws the prepared Dear ImGui frame inside an active render pass.
render :: proc(
	ctx: ^Context,
	commands: ^gpu.Command_Buffer,
	pre_transform: gpu.Surface_Transform = .Identity,
	loc := #caller_location,
) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	imgui.SetCurrentContext(ctx.imgui_ctx)
	core.render(&ctx.renderer, commands, imgui.GetDrawData(), pre_transform, loc)
}

want_capture_mouse :: proc(ctx: ^Context) -> bool {
	if ctx == nil || ctx.imgui_ctx == nil do return false
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui.GetIO().WantCaptureMouse
}

want_capture_keyboard :: proc(ctx: ^Context) -> bool {
	if ctx == nil || ctx.imgui_ctx == nil do return false
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui.GetIO().WantCaptureKeyboard
}

register_texture :: proc(
	ctx: ^Context,
	texture: ^gpu.Texture,
	mode: Texture_Display_Mode = .Color,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> (imgui.TextureRef, gpu.Error) {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui_glfw.register_texture called on an uninitialized Context", loc)
	return core.register_texture(&ctx.renderer, texture, mode, desc, loc)
}

update_registered_texture :: proc(
	ctx: ^Context,
	ref: imgui.TextureRef,
	texture: ^gpu.Texture,
	desc: gpu.Texture_Descriptor_Desc = {},
	loc := #caller_location,
) -> gpu.Error {
	assert(ctx != nil && ctx.imgui_ctx != nil, "wvk_imgui_glfw.update_registered_texture called on an uninitialized Context", loc)
	return core.update_registered_texture(&ctx.renderer, ref, texture, desc, loc)
}

unregister_texture :: proc(ctx: ^Context, ref: imgui.TextureRef) {
	if ctx == nil || ctx.imgui_ctx == nil do return
	core.unregister_texture(&ctx.renderer, ref)
}
