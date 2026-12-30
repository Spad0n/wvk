package wvk_imgui_sdl3

import gpu "../.."
import core ".."
import imgui "../../odin-imgui"
import imgui_sdl3 "../../odin-imgui/imgui_impl_sdl3"
import sdl "vendor:sdl3"

// Re-exports so callers only need to import `wvk_imgui/sdl3`.
Texture_Display_Mode :: core.Texture_Display_Mode
Theme                :: core.Theme
Config               :: core.Platform_Config
Context              :: core.Platform_Context

// Creates a Dear ImGui context, initializes `imgui_impl_sdl3` for Vulkan, and initializes `wvk_imgui`.
init :: proc(
	window: ^sdl.Window,
	device: ^gpu.Device,
	config: Config = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (ctx: Context, err: gpu.Error) {
	assert(window != nil, "wvk_imgui_sdl3.init requires a non-nil SDL3 window", loc)
	assert(device != nil, "wvk_imgui_sdl3.init requires a non-nil wvk.Device", loc)

	detected := sdl.GetWindowDisplayScale(window) if config.dpi_scale <= 0.0 else config.dpi_scale
	imgui_ctx := core.platform_setup_context(config, detected)
	if !imgui_sdl3.InitForVulkan(window) {
		imgui.DestroyContext(imgui_ctx)
		return {}, gpu.Unsupported_Error{reason = .Feature_Unsupported, detail = "ImGui_ImplSDL3_InitForVulkan failed", location = loc}
	}
	return core.platform_finish_init(imgui_ctx, device, config.renderer, imgui_sdl3.Shutdown, allocator, loc)
}

// Feeds an SDL3 event to Dear ImGui. Call for every polled `sdl.Event`.
process_event :: proc(ctx: ^Context, event: ^sdl.Event) -> bool {
	if ctx == nil || ctx.imgui_ctx == nil do return false
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui_sdl3.ProcessEvent(event)
}

destroy                   :: proc(ctx: ^Context) { core.platform_destroy(ctx, imgui_sdl3.Shutdown) }
begin_frame               :: proc(ctx: ^Context) { core.platform_begin_frame(ctx, imgui_sdl3.NewFrame) }
prepare                   :: core.platform_prepare
render                    :: core.platform_render
want_capture_mouse        :: core.platform_want_capture_mouse
want_capture_keyboard     :: core.platform_want_capture_keyboard
register_texture          :: core.platform_register_texture
update_registered_texture :: core.platform_update_registered_texture
unregister_texture        :: core.platform_unregister_texture
