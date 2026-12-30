#+build windows
package wvk_imgui_windows

import "core:sys/windows"
import gpu "../.."
import core ".."
import imgui "../../odin-imgui"
import imgui_win32 "../../odin-imgui/imgui_impl_win32"

// Re-exports so callers only need to import `wvk_imgui/windows`.
Texture_Display_Mode :: core.Texture_Display_Mode
Theme                :: core.Theme
Context              :: core.Platform_Context

// All-in-one configuration for Win32 + Dear ImGui + `wvk`.
Config :: struct {
	using base:           core.Platform_Config,
	enable_dpi_awareness: bool, // Calls `ImGui_ImplWin32_EnableDpiAwareness()` before reading HWND DPI scale.
}

// Creates a Dear ImGui context, initializes `imgui_impl_win32`, and initializes `wvk_imgui`.
init :: proc(
	hwnd: windows.HWND,
	device: ^gpu.Device,
	config: Config = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (ctx: Context, err: gpu.Error) {
	assert(hwnd != nil, "wvk_imgui_windows.init requires a non-nil Win32 HWND", loc)
	assert(device != nil, "wvk_imgui_windows.init requires a non-nil wvk.Device", loc)
	if config.enable_dpi_awareness do imgui_win32.EnableDpiAwareness()

	detected := imgui_win32.GetDpiScaleForHwnd(hwnd) if config.dpi_scale <= 0.0 else config.dpi_scale
	imgui_ctx := core.platform_setup_context(config.base, detected)
	if !imgui_win32.Init(hwnd) {
		imgui.DestroyContext(imgui_ctx)
		return {}, gpu.Unsupported_Error{reason = .Feature_Unsupported, detail = "ImGui_ImplWin32_Init failed", location = loc}
	}
	return core.platform_finish_init(imgui_ctx, device, config.renderer, imgui_win32.Shutdown, allocator, loc)
}

// Forwards a Win32 message from your `WndProc` to Dear ImGui.
wnd_proc :: proc(
	ctx: ^Context,
	hwnd: windows.HWND,
	msg: windows.UINT,
	wparam: windows.WPARAM,
	lparam: windows.LPARAM,
) -> windows.LRESULT {
	if ctx == nil || ctx.imgui_ctx == nil do return 0
	imgui.SetCurrentContext(ctx.imgui_ctx)
	return imgui_win32.WndProcHandler(hwnd, msg, wparam, lparam)
}

destroy                   :: proc(ctx: ^Context) { core.platform_destroy(ctx, imgui_win32.Shutdown) }
begin_frame               :: proc(ctx: ^Context) { core.platform_begin_frame(ctx, imgui_win32.NewFrame) }
prepare                   :: core.platform_prepare
render                    :: core.platform_render
want_capture_mouse        :: core.platform_want_capture_mouse
want_capture_keyboard     :: core.platform_want_capture_keyboard
register_texture          :: core.platform_register_texture
update_registered_texture :: core.platform_update_registered_texture
unregister_texture        :: core.platform_unregister_texture
