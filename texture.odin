package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Texture Heaps, Placed Textures & Render Views
// -----------------------------------------------------------------------------

create_texture_heap :: proc(
	device: ^Device,
	byte_count: u64,
	loc := #caller_location,
) -> (res: Texture_Heap, err: Error) {
	assert(device != nil, "create_texture_heap called with a null device", loc)
	if byte_count == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}
	owner := new(Texture_Heap_Owner, device.allocator, loc) or_return
	owner.state = device
	allocate_info := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = vk.DeviceSize(byte_count),
		memoryTypeIndex = device.texture_memory_type,
	}
	if err := vk_check(vk.AllocateMemory(device.device, &allocate_info, nil, &owner.memory), "vkAllocateMemory (texture heap)", byte_count, loc); err != nil {
		free(owner, device.allocator, loc)
		return {}, err
	}
	return Texture_Heap{
		size  = byte_count,
		owner = owner,
	}, nil
}

destroy_texture_heap :: proc(heap: Texture_Heap, loc := #caller_location) {
	if heap.owner == nil do return
	assert(heap.owner.state != nil, "destroy_texture_heap called on an already-destroyed Texture_Heap", loc)
	allocator := heap.owner.state.allocator
	vk.FreeMemory(heap.owner.state.device, heap.owner.memory, nil)
	heap.owner.state = nil
	free(heap.owner, allocator, loc)
}

get_texture_size_align :: proc(
	device: ^Device,
	desc: Texture_Desc,
	loc := #caller_location,
) -> (res: Size_Align, err: Error) {
	assert(device != nil, "get_texture_size_align called with a null device", loc)
	actual_format := desc.format if desc.format != .Undefined else .Rgba8_Unorm
	actual_usage  := desc.usage if desc.usage != {} else {.Sampled}
	if !supports_texture_format(device, actual_format, actual_usage, loc) {
		return {}, unsupported_err(.Texture_Format_Unsupported, "texture format does not support requested usage on this GPU", loc)
	}
	texture: Prepared_Texture
	prepare_texture(device, desc, &texture)
	supported := supports_image_create_info(device, &texture.image_info, nil, loc) or_return
	if !supported {
		return {}, unsupported_err(.Texture_Format_Unsupported, "GPU cannot create requested texture format, usage, or extent", loc)
	}
	requirements := image_memory_requirements(device, &texture.image_info)
	return Size_Align{
		size  = u64(requirements.size),
		align = u64(requirements.alignment),
	}, nil
}

create_texture :: proc(
	device: ^Device,
	desc: Texture_Desc,
	heap: Texture_Heap,
	offset: u64,
	loc := #caller_location,
) -> (tex: ^Texture, err: Error) {
	assert(device != nil && heap.owner != nil && heap.owner.state == device, "create_texture requires a valid device and matching Texture_Heap", loc)
	actual_format := desc.format if desc.format != .Undefined else .Rgba8_Unorm
	actual_usage  := desc.usage if desc.usage != {} else {.Sampled}
	if !supports_texture_format(device, actual_format, actual_usage, loc) {
		return nil, unsupported_err(.Texture_Format_Unsupported, "texture format does not support requested usage on this GPU", loc)
	}
	texture: Prepared_Texture
	prepare_texture(device, desc, &texture)

	result := new(Texture, device.allocator, loc) or_return
	result.state       = device
	result.width       = texture.image_info.extent.width
	result.height      = texture.image_info.extent.height
	result.depth       = texture.image_info.extent.depth
	result.mip_levels  = texture.image_info.mipLevels
	result.layer_count = texture.image_info.arrayLayers
	result.type                  = desc.type
	result.format                = actual_format
	result.depth_only_attachment = actual_usage == {.Depth_Stencil_Attachment}

	if err := vk_check(vk.CreateImage(device.device, &texture.image_info, nil, &result.image), "vkCreateImage", 0, loc); err != nil {
		free(result, device.allocator, loc)
		return nil, err
	}
	mem_req: vk.MemoryRequirements
	vk.GetImageMemoryRequirements(device.device, result.image, &mem_req)
	if (mem_req.memoryTypeBits & (1 << device.texture_memory_type)) == 0 ||
	   (offset % u64(mem_req.alignment)) != 0 ||
	   offset > heap.size || u64(mem_req.size) > heap.size - offset {
		vk.DestroyImage(device.device, result.image, nil)
		free(result, device.allocator, loc)
		return nil, alloc_err(.Incompatible_Placement, u64(mem_req.size), loc)
	}
	if err := vk_check(vk.BindImageMemory(device.device, result.image, heap.owner.memory, vk.DeviceSize(offset)), "vkBindImageMemory", u64(mem_req.size), loc); err != nil {
		vk.DestroyImage(device.device, result.image, nil)
		free(result, device.allocator, loc)
		return nil, err
	}
	return result, nil
}

destroy_texture :: proc(texture: ^Texture, loc := #caller_location) {
	if texture == nil do return
	allocator := texture.state.allocator
	vk.DestroyImage(texture.state.device, texture.image, nil)
	free(texture, allocator, loc)
}

initialize_texture :: proc(commands: ^Command_Buffer, texture: ^Texture, loc := #caller_location) {
	assert(commands != nil && texture != nil && commands.state == texture.state, "initialize_texture requires valid commands and texture", loc)
	when DEPTH_RENDER_LAYOUT != .GENERAL {
		assert(
			!texture.depth_only_attachment || .GRAPHICS in commands.queue_flags,
			"initialize_texture on a depth/stencil-only attachment requires a .Main (graphics) queue command buffer",
			loc,
		)
	}

	// Metadata initialization can access aliased storage and must follow any pending memory dependency.
	flush_barriers(commands, loc)
	image_barrier := [1]vk.ImageMemoryBarrier2{{
		sType               = .IMAGE_MEMORY_BARRIER_2,
		// Chain after prior dependencies without re-flushing unrelated writes.
		srcStageMask        = {.ALL_COMMANDS},
		srcAccessMask       = {},
		dstStageMask        = {.ALL_COMMANDS},
		dstAccessMask       = {.MEMORY_READ, .MEMORY_WRITE},
		oldLayout           = .UNDEFINED,
		newLayout           = DEPTH_RENDER_LAYOUT if texture.depth_only_attachment else .GENERAL,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = texture.image,
		subresourceRange = {
			aspectMask = image_aspects(texture.format),
			levelCount = vk.REMAINING_MIP_LEVELS,
			layerCount = vk.REMAINING_ARRAY_LAYERS,
		},
	}}
	record_image_barriers(commands.command_buffer, image_barrier[:], loc)
}

create_render_view :: proc(
	texture: ^Texture,
	desc: Render_View_Desc = {},
	loc := #caller_location,
) -> (view: ^Render_View, err: Error) {
	assert(texture != nil && texture.state != nil, "create_render_view requires a valid texture", loc)

	width := max(texture.width >> desc.mip_level, 1)
	height := max(texture.height >> desc.mip_level, 1)
	result := new(Render_View, texture.state.allocator, loc) or_return
	result.state                 = texture.state
	result.width                 = width
	result.height                = height
	result.depth_only_attachment = texture.depth_only_attachment

	view_usage := vk.ImageViewUsageCreateInfo {
		sType = .IMAGE_VIEW_USAGE_CREATE_INFO,
		usage = {.COLOR_ATTACHMENT} if image_aspects(texture.format) == {.COLOR} else {.DEPTH_STENCIL_ATTACHMENT},
	}
	view_format := texture.format if desc.format == .Undefined else desc.format
	view_info := vk.ImageViewCreateInfo {
		sType    = .IMAGE_VIEW_CREATE_INFO,
		pNext    = &view_usage,
		image    = texture.image,
		viewType = .D2,
		format   = to_vk_format(view_format),
		subresourceRange = {
			aspectMask     = image_aspects(texture.format),
			baseMipLevel   = desc.mip_level,
			levelCount     = 1,
			baseArrayLayer = desc.slice,
			layerCount     = 1,
		},
	}
	if err := vk_check(vk.CreateImageView(texture.state.device, &view_info, nil, &result.view), "vkCreateImageView", 0, loc); err != nil {
		free(result, texture.state.allocator, loc)
		return nil, err
	}
	return result, nil
}

destroy_render_view :: proc(render_view: ^Render_View, loc := #caller_location) {
	if render_view == nil do return
	assert(!render_view.swapchain_view, "swapchain render views are owned by their swapchain", loc)
	allocator := render_view.state.allocator
	vk.DestroyImageView(render_view.state.device, render_view.view, nil)
	free(render_view, allocator, loc)
}
