package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Texture & Render View Types
// -----------------------------------------------------------------------------

// Memory placement size and alignment (in bytes) returned by `get_texture_size_align`.
Size_Align :: struct {
	size:  u64,
	align: u64,
}

/*
An opaque GPU-only image memory block returned by `create_texture_heap`.

Copies alias the same allocation; pass one unchanged copy to `destroy_texture_heap` exactly once.
*/
Texture_Heap :: struct {
	size:  u64,
	owner: ^Texture_Heap_Owner,
}

// Dimensionality of a `Texture`. `.Two_D == 0` so zero-initialized `Texture_Desc` is 2D.
Texture_Type :: enum u8 {
	Two_D = 0,
	One_D,
	Three_D,
	Cube,
	Two_D_Array,
	Cube_Array,
}

// Individual usage bits combined into the `Texture_Usage` bit_set.
Texture_Usage_Flag :: enum u32 {
	Sampled                  = 0,
	Storage                  = 1,
	Color_Attachment         = 2,
	Depth_Stencil_Attachment = 3,
	Transfer_Source          = 4,
	Transfer_Destination     = 5,
}
// Bit set of allowed operations on a `Texture`. An empty `{}` in `Texture_Desc` defaults to `{.Sampled}`.
Texture_Usage :: distinct bit_set[Texture_Usage_Flag; u32]

// Aspect selection for `Texture_Descriptor_Desc` and `Texture_To_Texture_Copy_Desc`.
Texture_Aspect :: enum u8 {
	Automatic,
	Color,
	Depth,
	Stencil,
}

// Describes a placed texture for `get_texture_size_align` and `create_texture`.
Texture_Desc :: struct {
	type:           Texture_Type,
	extent:         [3]u32,
	mip_levels:     u32,
	layer_count:    u32,
	format:         Format,
	mutable_format: bool, // Allow all format-compatible views (may disable hardware color compression on some GPUs).
	srgb_views:     bool, // Allow only the paired sRGB/UNORM view format (preserves hardware color compression).
	usage:          Texture_Usage,
}

// Selects the format override, mip level, and physical array/cube slice for `create_render_view`.
Render_View_Desc :: struct {
	format:    Format, // `.Undefined` (0) inherits `texture.format`.
	mip_level: u32,
	slice:     u32,
}

// Opaque placed texture handle created with `create_texture`.
Texture :: struct {
	state:                 ^Device,
	image:                 vk.Image,
	width:                 u32,
	height:                u32,
	depth:                 u32,
	mip_levels:            u32,
	layer_count:           u32,
	type:                  Texture_Type,
	format:                Format,
	depth_only_attachment: bool,
}

// Opaque 2D render attachment view created with `create_render_view` or owned by a swapchain (`acquire`).
Render_View :: struct {
	state:                 ^Device,
	view:                  vk.ImageView,
	width:                 u32,
	height:                u32,
	swapchain_view:        bool,
	depth_only_attachment: bool,
}

// -----------------------------------------------------------------------------
// Texture Heaps, Placed Textures & Render Views
// -----------------------------------------------------------------------------

@(private = "file")
validate_and_prepare_texture :: proc(
	device: ^Device,
	desc: Texture_Desc,
	out: ^Prepared_Texture,
	loc := #caller_location,
) -> (actual_format: Format, actual_usage: Texture_Usage, err: Error) {
	actual_format = desc.format if desc.format != .Undefined else .Rgba8_Unorm
	actual_usage  = desc.usage if desc.usage != {} else {.Sampled}
	if !supports_texture_format(device, actual_format, actual_usage, loc) {
		return {}, {}, unsupported_err(.Texture_Format_Unsupported, "texture format does not support requested usage on this GPU", loc)
	}
	prepare_texture(&device.format_features, device.queue_families[:], desc, out)
	return
}

create_texture_heap :: proc(device: ^Device, byte_count: u64, loc := #caller_location) -> (res: Texture_Heap, err: Error) {
	assert(device != nil, "create_texture_heap called with a null device", loc)
	if byte_count == 0 do return {}, alloc_err(.Zero_Size, 0, loc)
	owner := new(Texture_Heap_Owner, device.allocator, loc) or_return
	defer if err != nil do free(owner, device.allocator, loc)
	owner.state = device
	alloc_info := vk.MemoryAllocateInfo{
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = vk.DeviceSize(byte_count),
		memoryTypeIndex = device.texture_memory_type,
	}
	vk_check(vk.AllocateMemory(device.device, &alloc_info, nil, &owner.memory), "vkAllocateMemory (texture heap)", byte_count, loc) or_return
	return {size = byte_count, owner = owner}, nil
}

destroy_texture_heap :: proc(heap: Texture_Heap, loc := #caller_location) {
	if heap.owner == nil do return
	assert(heap.owner.state != nil, "destroy_texture_heap called on an already-destroyed Texture_Heap", loc)
	allocator := heap.owner.state.allocator
	vk.FreeMemory(heap.owner.state.device, heap.owner.memory, nil)
	heap.owner.state = nil
	free(heap.owner, allocator, loc)
}

get_texture_size_align :: proc(device: ^Device, desc: Texture_Desc, loc := #caller_location) -> (res: Size_Align, err: Error) {
	assert(device != nil, "get_texture_size_align called with a null device", loc)
	texture: Prepared_Texture
	validate_and_prepare_texture(device, desc, &texture, loc) or_return
	if _, supported := supports_image_create_info(device.physical_device, &texture.image_info, loc) or_return; !supported {
		return {}, unsupported_err(.Texture_Format_Unsupported, "GPU cannot create requested texture format, usage, or extent", loc)
	}
	req := image_memory_requirements(device.device, &texture.image_info)
	return {size = u64(req.size), align = u64(req.alignment)}, nil
}

create_texture :: proc(
	device: ^Device,
	desc: Texture_Desc,
	heap: Texture_Heap,
	offset: u64,
	loc := #caller_location,
) -> (tex: ^Texture, err: Error) {
	assert(device != nil && heap.owner != nil && heap.owner.state == device, "create_texture requires a valid device and matching Texture_Heap", loc)
	texture: Prepared_Texture
	actual_format, actual_usage := validate_and_prepare_texture(device, desc, &texture, loc) or_return

	result := new(Texture, device.allocator, loc) or_return
	defer if err != nil {
		if result.image != 0 do vk.DestroyImage(device.device, result.image, nil)
		free(result, device.allocator, loc)
	}
	result^ = {
		state                 = device,
		width                 = texture.image_info.extent.width,
		height                = texture.image_info.extent.height,
		depth                 = texture.image_info.extent.depth,
		mip_levels            = texture.image_info.mipLevels,
		layer_count           = texture.image_info.arrayLayers,
		type                  = desc.type,
		format                = actual_format,
		depth_only_attachment = actual_usage == {.Depth_Stencil_Attachment},
	}

	vk_check(vk.CreateImage(device.device, &texture.image_info, nil, &result.image), "vkCreateImage", 0, loc) or_return
	mem_req: vk.MemoryRequirements
	vk.GetImageMemoryRequirements(device.device, result.image, &mem_req)
	if (mem_req.memoryTypeBits & (1 << device.texture_memory_type)) == 0 ||
	   (offset % u64(mem_req.alignment)) != 0 ||
	   offset > heap.size || u64(mem_req.size) > heap.size - offset {
		return nil, alloc_err(.Incompatible_Placement, u64(mem_req.size), loc)
	}
	vk_check(vk.BindImageMemory(device.device, result.image, heap.owner.memory, vk.DeviceSize(offset)), "vkBindImageMemory", u64(mem_req.size), loc) or_return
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
		srcStageMask        = {.ALL_COMMANDS},
		dstStageMask        = {.ALL_COMMANDS},
		dstAccessMask       = {.MEMORY_READ, .MEMORY_WRITE},
		oldLayout           = .UNDEFINED,
		newLayout           = DEPTH_RENDER_LAYOUT if texture.depth_only_attachment else .GENERAL,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = texture.image,
		subresourceRange    = {aspectMask = image_aspects(texture.format), levelCount = vk.REMAINING_MIP_LEVELS, layerCount = vk.REMAINING_ARRAY_LAYERS},
	}}
	record_image_barriers(commands.command_buffer, image_barrier[:], loc)
}

create_render_view :: proc(texture: ^Texture, desc: Render_View_Desc = {}, loc := #caller_location) -> (view: ^Render_View, err: Error) {
	assert(texture != nil && texture.state != nil, "create_render_view requires a valid texture", loc)
	mip := mip_extent(texture.width, texture.height, texture.depth, desc.mip_level)
	result := new(Render_View, texture.state.allocator, loc) or_return
	defer if err != nil do free(result, texture.state.allocator, loc)
	result^ = {
		state                 = texture.state,
		width                 = mip.x,
		height                = mip.y,
		depth_only_attachment = texture.depth_only_attachment,
	}
	aspects := image_aspects(texture.format)
	view_usage := vk.ImageViewUsageCreateInfo{
		sType = .IMAGE_VIEW_USAGE_CREATE_INFO,
		usage = {.COLOR_ATTACHMENT} if aspects == {.COLOR} else {.DEPTH_STENCIL_ATTACHMENT},
	}
	view_info := vk.ImageViewCreateInfo{
		sType            = .IMAGE_VIEW_CREATE_INFO,
		pNext            = &view_usage,
		image            = texture.image,
		viewType         = .D2,
		format           = to_vk_format(texture.format if desc.format == .Undefined else desc.format),
		subresourceRange = {aspectMask = aspects, baseMipLevel = desc.mip_level, levelCount = 1, baseArrayLayer = desc.slice, layerCount = 1},
	}
	vk_check(vk.CreateImageView(texture.state.device, &view_info, nil, &result.view), "vkCreateImageView", 0, loc) or_return
	return result, nil
}

destroy_render_view :: proc(render_view: ^Render_View, loc := #caller_location) {
	if render_view == nil do return
	assert(!render_view.swapchain_view, "swapchain render views are owned by their swapchain", loc)
	allocator := render_view.state.allocator
	vk.DestroyImageView(render_view.state.device, render_view.view, nil)
	free(render_view, allocator, loc)
}
