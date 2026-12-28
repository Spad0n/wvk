package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Swapchain Configuration & Frame Acquisition
// -----------------------------------------------------------------------------

set_swapchain_format :: proc(
	device: ^Device,
	format: Format,
	color_space: Color_Space = .Srgb,
	loc := #caller_location,
) -> Error {
	assert(device != nil && device.acquired_swapchain == nil, "set_swapchain_format requires a valid device outside presentation", loc)
	if device.swapchain == nil {
		return unsupported_err(.Surface_Configuration, "headless device has no swapchain", loc)
	}
	if color_space != .Srgb && !device.swapchain_color_space_enabled {
		return unsupported_err(.Color_Space_Unsupported, "VK_EXT_swapchain_colorspace is unavailable", loc)
	}

	swapchain := device.swapchain
	requested_color_space: vk.ColorSpaceKHR = .EXTENDED_SRGB_LINEAR_EXT if color_space == .Extended_Srgb_Linear else .SRGB_NONLINEAR
	if swapchain.format == format && swapchain.color_space == requested_color_space {
		return nil
	}

	old_format := swapchain.format
	old_color_space := swapchain.color_space
	swapchain.format = format
	swapchain.color_space = requested_color_space
	err := recreate_swapchain(swapchain, loc)
	if err != nil {
		swapchain.format = old_format
		swapchain.color_space = old_color_space
		if swapchain.handle == 0 {
			_ = recreate_swapchain(swapchain, loc)
		}
	}
	return err
}

// Returns the set of `Present_Mode` values supported by `device`'s presentation surface (`{}` on headless devices).
get_supported_present_modes :: proc(device: ^Device, loc := #caller_location) -> Present_Modes {
	assert(device != nil, "get_supported_present_modes called with a null device", loc)
	if device.swapchain == nil do return {}
	return device.swapchain.supported_present_modes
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
	if device.swapchain == nil {
		return unsupported_err(.Present_Mode_Unsupported, "headless device has no swapchain", loc)
	}
	swapchain := device.swapchain
	if mode not_in swapchain.supported_present_modes {
		return unsupported_err(.Present_Mode_Unsupported, "requested present mode is unsupported", loc)
	}

	vk_mode := to_vk_present_mode(mode)
	if swapchain.present_mode == vk_mode {
		return nil
	}

	if device.swapchain_maintenance && swapchain.handle != 0 && !swapchain.recreate_required {
		for compat in swapchain.compatible_present_modes {
			if compat == vk_mode {
				swapchain.present_mode = vk_mode
				return nil
			}
		}
	}

	old_mode := swapchain.present_mode
	swapchain.present_mode = vk_mode
	err := recreate_swapchain(swapchain, loc)
	if err != nil {
		swapchain.present_mode = old_mode
		if swapchain.handle == 0 {
			_ = recreate_swapchain(swapchain, loc)
		}
	}
	return err
}

set_drawable_extent :: proc(device: ^Device, width, height: u32, loc := #caller_location) {
	assert(device != nil, "set_drawable_extent called with a null device", loc)
	assert(device.acquired_swapchain == nil, "set_drawable_extent must be called outside presentation", loc)
	if device.swapchain == nil do return

	swapchain := device.swapchain
	changed := !swapchain.has_fallback_extent || swapchain.fallback_width != width || swapchain.fallback_height != height
	swapchain.fallback_width = width
	swapchain.fallback_height = height
	swapchain.has_fallback_extent = true
	if changed || (swapchain.handle != 0 && (swapchain.width != width || swapchain.height != height)) {
		swapchain.recreate_required = true
	}
}

// Returns the pre-transform currently active on `device`'s swapchain (`.Identity` on headless devices).
get_surface_transform :: proc(device: ^Device, loc := #caller_location) -> Surface_Transform {
	assert(device != nil, "get_surface_transform called with a null device", loc)
	if device.swapchain == nil do return .Identity
	return from_vk_surface_transform(device.swapchain.transform)
}

get_drawable_extent :: proc(device: ^Device, loc := #caller_location) -> (extent_out: [2]u32, err: Error) {
	assert(device != nil, "get_drawable_extent called with a null device", loc)
	assert(device.acquired_swapchain == nil, "get_drawable_extent must be called outside presentation", loc)
	if device.swapchain == nil do return {}, nil

	capabilities: vk.SurfaceCapabilitiesKHR
	vk_check(
		vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(device.physical_device, device.surface, &capabilities),
		"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
		0,
		loc,
	) or_return
	swapchain := device.swapchain
	extent, ok := resolve_surface_extent(&capabilities, swapchain.fallback_width, swapchain.fallback_height, swapchain.has_fallback_extent)
	if !ok {
		return {}, unsupported_err(.Surface_Configuration, "display surface does not provide a fixed drawable extent", loc)
	}

	if swapchain.handle != 0 && (swapchain.width != extent.width || swapchain.height != extent.height) {
		swapchain.recreate_required = true
	}
	return {extent.width, extent.height}, nil
}

acquire :: proc(commands: ^Command_Buffer, loc := #caller_location) -> (frame: Swapchain_Frame, err: Error) {
	assert(commands != nil && commands.state != nil && commands.swapchain == nil, "acquire requires an active non-swapchain command buffer", loc)
	device := commands.state
	assert(device.swapchain != nil && !device.swapchain.acquired && device.acquired_swapchain == nil, "acquire called without an available swapchain", loc)
	device_poll_presentation_retirement(device, loc) or_return

	swapchain := device.swapchain
	present_context: ^Present_Context = nil

	for {
		if swapchain.handle == 0 || swapchain.recreate_required {
			recreate_swapchain(swapchain, loc) or_return
			drawable := swapchain.handle != 0 && swapchain.width != 0 && swapchain.height != 0
			if !drawable do return {}, nil
		}

		if present_context == nil {
			present_context = &device.present_contexts[device.next_present_context]
			device_wait_present_context(device, present_context, loc) or_return
			assert(!present_context.present_pending && present_context.swapchain == 0, "present context must be idle after wait", loc)
		}

		image_index: u32 = 0
		result := vk.AcquireNextImageKHR(
			device.device,
			swapchain.handle,
			~u64(0),
			present_context.acquired,
			0,
			&image_index,
		)
		if result == .ERROR_OUT_OF_DATE_KHR {
			swapchain.recreate_required = true
			continue
		}
		if result != .SUCCESS && result != .SUBOPTIMAL_KHR {
			return {}, vk_check(result, "vkAcquireNextImageKHR", 0, loc)
		}
		assert(image_index < swapchain.image_count, "swapchain returned an invalid image index", loc)

		recreate_needed := false
		if result == .SUBOPTIMAL_KHR {
			recreate_needed = swapchain_surface_configuration_changed(swapchain, loc) or_return
		}

		swapchain.image_index = image_index
		swapchain.present_context = present_context
		swapchain.acquired = true
		swapchain.recreate_required = recreate_needed
		device.acquired_swapchain = swapchain
		// Chain the layout transition after the color-output acquisition wait and merge into the next barrier flush.
		commands.acquire_barrier = {
			sType               = .IMAGE_MEMORY_BARRIER_2,
			srcStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			srcAccessMask       = {},
			dstStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			dstAccessMask       = {.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
			oldLayout           = .PRESENT_SRC_KHR if swapchain.initialized[image_index] else .UNDEFINED,
			newLayout           = SWAPCHAIN_RENDER_LAYOUT,
			srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			image               = swapchain.images[image_index],
			subresourceRange = {
				aspectMask = {.COLOR},
				levelCount = 1,
				layerCount = 1,
			},
		}
		commands.swapchain = swapchain
		swapchain.transition_commands = commands
		return {
			render_view   = &swapchain.render_views[image_index],
			extent        = {swapchain.width, swapchain.height},
			pre_transform = from_vk_surface_transform(swapchain.transform),
		}, nil
	}
}
