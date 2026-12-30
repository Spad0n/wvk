package wvk_imgui_glfw

import gpu "../.."
import core ".."
import imgui "../../odin-imgui"
import imgui_glfw "../../odin-imgui/imgui_impl_glfw"
import "vendor:glfw"

// Re-exports so callers only need to import `wvk_imgui/glfw`.
Texture_Display_Mode :: core.Texture_Display_Mode
Theme                :: core.Theme
Context              :: core.Platform_Context

// All-in-one configuration for GLFW + Dear ImGui + `wvk`.
Config :: struct {
	using base:       core.Platform_Config,
	manual_callbacks: bool, // Set `true` only if you forward GLFW callbacks to `imgui_impl_glfw` yourself.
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

	detected := imgui_glfw.GetContentScaleForWindow(window) if config.dpi_scale <= 0.0 else config.dpi_scale
	imgui_ctx := core.platform_setup_context(config.base, detected)
	if !imgui_glfw.InitForVulkan(window, !config.manual_callbacks) {
		imgui.DestroyContext(imgui_ctx)
		return {}, gpu.Unsupported_Error{reason = .Feature_Unsupported, detail = "ImGui_ImplGlfw_InitForVulkan failed", location = loc}
	}
	return core.platform_finish_init(imgui_ctx, device, config.renderer, imgui_glfw.Shutdown, allocator, loc)
}

destroy                   :: proc(ctx: ^Context) { core.platform_destroy(ctx, imgui_glfw.Shutdown) }
begin_frame               :: proc(ctx: ^Context) { core.platform_begin_frame(ctx, imgui_glfw.NewFrame) }
prepare                   :: core.platform_prepare
render                    :: core.platform_render
want_capture_mouse        :: core.platform_want_capture_mouse
want_capture_keyboard     :: core.platform_want_capture_keyboard
register_texture          :: core.platform_register_texture
update_registered_texture :: core.platform_update_registered_texture
unregister_texture        :: core.platform_unregister_texture
