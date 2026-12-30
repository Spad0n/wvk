package wvk

import "base:intrinsics"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Swapchain & Presentation Types
// -----------------------------------------------------------------------------

// Swapchain presentation color space.
Color_Space :: enum u32 {
	Srgb,
	Extended_Srgb_Linear,
}

// Swapchain presentation mode controlling vertical sync and queuing behavior.
Present_Mode :: enum u8 {
	Fifo = 0,     // Strict VSync (always supported by Vulkan).
	Fifo_Relaxed, // Adaptive VSync (tears only if a frame misses VBlank).
	Mailbox,      // Low-latency triple-buffered VSync without tearing.
	Immediate,    // VSync off (lowest latency; tearing possible).
}

// Bit set of supported swapchain presentation modes returned by `get_supported_present_modes`.
Present_Modes :: distinct bit_set[Present_Mode; u8]

// Cross-platform window surface setup passed in `Device_Desc.present`.
Present_Setup :: struct {
	instance_extensions: []cstring,
	create_surface:      proc(instance: vk.Instance, userdata: rawptr) -> vk.SurfaceKHR,
	userdata:            rawptr,
	width:               u32,
	height:              u32,
}

// Surface pre-rotation baked into the swapchain relative to the display's natural orientation.
Surface_Transform :: enum u8 {
	Identity   = 0,
	Rotate_90  = 1,
	Rotate_180 = 2,
	Rotate_270 = 3,
}

@(private = "file")
surface_transform_matrix_typed :: proc "contextless" (
	transform: Surface_Transform,
	$T: typeid,
) -> matrix[4, 4]T where intrinsics.type_is_float(T) {
	rot := [Surface_Transform][2]T{
		.Identity   = { 1,  0},
		.Rotate_90  = { 0,  1},
		.Rotate_180 = {-1,  0},
		.Rotate_270 = { 0, -1},
	}
	c, s := rot[transform].x, rot[transform].y
	return matrix[4, 4]T{
		c, -s, 0, 0,
		s,  c, 0, 0,
		0,  0, 1, 0,
		0,  0, 0, 1,
	}
}

@(private = "file")
surface_transform_matrix_f32 :: proc "contextless" (transform: Surface_Transform) -> matrix[4, 4]f32 {
	return surface_transform_matrix_typed(transform, f32)
}

/*
Returns the 2D clip-space pre-rotation matrix matching `transform` (det = +1, preserves winding).
Accepts `(transform)` -> `matrix[4, 4]f32` or `(transform, T)` -> `matrix[4, 4]T` for any float `T`.
*/
surface_transform_matrix :: proc {
	surface_transform_matrix_f32,
	surface_transform_matrix_typed,
}

// Acquired swapchain image returned by `acquire`.
Swapchain_Frame :: struct {
	render_view:   ^Render_View,
	extent:        [2]u32,
	pre_transform: Surface_Transform,
}

// -----------------------------------------------------------------------------
// Swapchain Configuration & Frame Acquisition
// -----------------------------------------------------------------------------

@(private = "file")
recreate_or_rollback :: proc(swapchain: ^Swapchain, field: ^$T, new_val: T, loc := #caller_location) -> Error {
	old_val := field^
	field^ = new_val
	err := recreate_swapchain(swapchain, loc)
	if err != nil {
		field^ = old_val
		if swapchain.handle == 0 do _ = recreate_swapchain(swapchain, loc)
	}
	return err
}

set_swapchain_format :: proc(device: ^Device, format: Format, color_space: Color_Space = .Srgb, loc := #caller_location) -> Error {
	assert(device != nil && device.acquired_swapchain == nil, "set_swapchain_format requires a valid device outside presentation", loc)
	if device.swapchain == nil do return unsupported_err(.Surface_Configuration, "headless device has no swapchain", loc)
	if color_space != .Srgb && !device.swapchain_color_space_enabled {
		return unsupported_err(.Color_Space_Unsupported, "VK_EXT_swapchain_colorspace is unavailable", loc)
	}
	swapchain := device.swapchain
	vk_cs := vk.ColorSpaceKHR.EXTENDED_SRGB_LINEAR_EXT if color_space == .Extended_Srgb_Linear else vk.ColorSpaceKHR.SRGB_NONLINEAR
	if swapchain.format == format && swapchain.color_space == vk_cs do return nil

	old_fmt, old_cs := swapchain.format, swapchain.color_space
	swapchain.format, swapchain.color_space = format, vk_cs
	err := recreate_swapchain(swapchain, loc)
	if err != nil {
		swapchain.format, swapchain.color_space = old_fmt, old_cs
		if swapchain.handle == 0 do _ = recreate_swapchain(swapchain, loc)
	}
	return err
}

// Returns the set of `Present_Mode` values supported by `device`'s presentation surface (`{}` on headless devices).
get_supported_present_modes :: proc(device: ^Device, loc := #caller_location) -> Present_Modes {
	assert(device != nil, "get_supported_present_modes called with a null device", loc)
	return {} if device.swapchain == nil else device.swapchain.supported_present_modes
}

// Returns the currently active `Present_Mode` of `device`'s swapchain (`.Fifo` on headless devices).
get_present_mode :: proc(device: ^Device, loc := #caller_location) -> Present_Mode {
	assert(device != nil, "get_present_mode called with a null device", loc)
	if device.swapchain == nil do return .Fifo
	mode, _ := from_vk_present_mode(device.swapchain.present_mode)
	return mode
}

/*
Changes the swapchain presentation mode (`Fifo`, `Fifo_Relaxed`, `Mailbox`, `Immediate`) while
keeping the device and all GPU resources alive.

When `mode` is compatible with the active swapchain (via `VK_KHR_swapchain_maintenance1`), the
switch takes effect seamlessly on the next `submit_and_present` without recreating the swapchain.
*/
set_present_mode :: proc(device: ^Device, mode: Present_Mode, loc := #caller_location) -> Error {
	assert(device != nil && device.acquired_swapchain == nil, "set_present_mode requires a valid device outside presentation", loc)
	if device.swapchain == nil do return unsupported_err(.Present_Mode_Unsupported, "headless device has no swapchain", loc)
	swapchain := device.swapchain
	if mode not_in swapchain.supported_present_modes do return unsupported_err(.Present_Mode_Unsupported, "requested present mode is unsupported", loc)

	vk_mode := VK_PRESENT_MODES[mode]
	if swapchain.present_mode == vk_mode do return nil
	if device.swapchain_maintenance && swapchain.handle != 0 && !swapchain.recreate_required {
		for compat in swapchain.compatible_present_modes {
			if compat == vk_mode {
				swapchain.present_mode = vk_mode
				return nil
			}
		}
	}
	return recreate_or_rollback(swapchain, &swapchain.present_mode, vk_mode, loc)
}

set_drawable_extent :: proc(device: ^Device, width, height: u32, loc := #caller_location) {
	assert(device != nil && device.acquired_swapchain == nil, "set_drawable_extent requires a valid device outside presentation", loc)
	if device.swapchain == nil do return
	s := device.swapchain
	changed := !s.has_fallback_extent || s.fallback_width != width || s.fallback_height != height
	s.fallback_width, s.fallback_height, s.has_fallback_extent = width, height, true
	if changed || (s.handle != 0 && (s.width != width || s.height != height)) do s.recreate_required = true
}

// Returns the pre-transform currently active on `device`'s swapchain (`.Identity` on headless devices).
get_surface_transform :: proc(device: ^Device, loc := #caller_location) -> Surface_Transform {
	assert(device != nil, "get_surface_transform called with a null device", loc)
	return .Identity if device.swapchain == nil else from_vk_surface_transform(device.swapchain.transform)
}

get_drawable_extent :: proc(device: ^Device, loc := #caller_location) -> (extent_out: [2]u32, err: Error) {
	assert(device != nil && device.acquired_swapchain == nil, "get_drawable_extent requires a valid device outside presentation", loc)
	if device.swapchain == nil do return {}, nil
	caps: vk.SurfaceCapabilitiesKHR
	vk_check(vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(device.physical_device, device.surface, &caps), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", 0, loc) or_return
	s := device.swapchain
	extent, ok := resolve_surface_extent(&caps, s.fallback_width, s.fallback_height, s.has_fallback_extent)
	if !ok do return {}, unsupported_err(.Surface_Configuration, "display surface does not provide a fixed drawable extent", loc)
	if s.handle != 0 && (s.width != extent.width || s.height != extent.height) do s.recreate_required = true
	return {extent.width, extent.height}, nil
}

acquire :: proc(commands: ^Command_Buffer, loc := #caller_location) -> (frame: Swapchain_Frame, err: Error) {
	assert(commands != nil && commands.state != nil && commands.swapchain == nil, "acquire requires an active non-swapchain command buffer", loc)
	device := commands.state
	assert(device.swapchain != nil && !device.swapchain.acquired && device.acquired_swapchain == nil, "acquire called without an available swapchain", loc)
	device_poll_presentation_retirement(device, loc) or_return

	swapchain := device.swapchain
	present_context: ^Present_Context

	for {
		if swapchain.handle == 0 || swapchain.recreate_required {
			recreate_swapchain(swapchain, loc) or_return
			if swapchain.handle == 0 || swapchain.width == 0 || swapchain.height == 0 do return {}, nil
		}
		if present_context == nil {
			present_context = &device.present_contexts[device.next_present_context]
			device_wait_present_context(device, present_context, loc) or_return
			assert(!present_context.present_pending && present_context.swapchain == 0, "present context must be idle after wait", loc)
		}

		image_index: u32
		result := vk.AcquireNextImageKHR(device.device, swapchain.handle, ~u64(0), present_context.acquired, 0, &image_index)
		if result == .ERROR_OUT_OF_DATE_KHR {
			swapchain.recreate_required = true
			continue
		}
		if result != .SUCCESS && result != .SUBOPTIMAL_KHR do return {}, vk_check(result, "vkAcquireNextImageKHR", 0, loc)
		assert(image_index < swapchain.image_count, "swapchain returned an invalid image index", loc)

		recreate_needed := false
		if result == .SUBOPTIMAL_KHR {
			recreate_needed = swapchain_surface_configuration_changed(swapchain, loc) or_return
		}
		swapchain.image_index         = image_index
		swapchain.present_context     = present_context
		swapchain.acquired            = true
		swapchain.recreate_required   = recreate_needed
		swapchain.transition_commands = commands
		device.acquired_swapchain     = swapchain
		commands.swapchain            = swapchain
		commands.acquire_barrier = {
			sType               = .IMAGE_MEMORY_BARRIER_2,
			srcStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			dstStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			dstAccessMask       = {.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
			oldLayout           = .PRESENT_SRC_KHR if swapchain.initialized[image_index] else .UNDEFINED,
			newLayout           = SWAPCHAIN_RENDER_LAYOUT,
			srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			image               = swapchain.images[image_index],
			subresourceRange    = {aspectMask = {.COLOR}, levelCount = 1, layerCount = 1},
		}
		return {
			render_view   = &swapchain.render_views[image_index],
			extent        = {swapchain.width, swapchain.height},
			pre_transform = from_vk_surface_transform(swapchain.transform),
		}, nil
	}
}
