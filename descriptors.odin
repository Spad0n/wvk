package wvk

import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Bindless Texture & Sampler Descriptor Heaps (Vulkan 1.3 UPDATE_AFTER_BIND)
// -----------------------------------------------------------------------------

create_texture_descriptor_heap :: proc(
	device: ^Device,
	capacity: u32,
	storage_capacity: u32 = 0,
	loc := #caller_location,
) -> (res: ^Texture_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_texture_descriptor_heap requires a valid device and capacity > 0", loc)
	actual_storage := storage_capacity if storage_capacity != 0 else min(capacity, device.max_storage_descriptors)
	if capacity > device.max_sampled_descriptors || actual_storage > device.max_storage_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Texture_Descriptor_Heap capacity exceeds device bindless descriptor limits", loc)
	}

	pool_sizes := [2]vk.DescriptorPoolSize{
		{type = .SAMPLED_IMAGE, descriptorCount = device.max_sampled_descriptors},
		{type = .STORAGE_IMAGE, descriptorCount = device.max_storage_descriptors},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.UPDATE_AFTER_BIND},
		maxSets       = 1,
		poolSizeCount = 2,
		pPoolSizes    = &pool_sizes[0],
	}
	pool: vk.DescriptorPool
	vk_check(vk.CreateDescriptorPool(device.device, &pool_info, nil, &pool), "vkCreateDescriptorPool (textures)", 0, loc) or_return

	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = pool,
		descriptorSetCount = 1,
		pSetLayouts        = &device.texture_set_layout,
	}
	set: vk.DescriptorSet
	if err := vk_check(vk.AllocateDescriptorSets(device.device, &alloc_info, &set), "vkAllocateDescriptorSets (textures)", 0, loc); err != nil {
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, err
	}

	heap, heap_err := new(Texture_Descriptor_Heap, device.allocator, loc)
	if heap_err != nil {
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, heap_err
	}
	sampled_views, sampled_err := make([]vk.ImageView, int(capacity), device.allocator, loc)
	if sampled_err != nil {
		free(heap, device.allocator, loc)
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, sampled_err
	}
	storage_views, storage_err := make([]vk.ImageView, int(actual_storage), device.allocator, loc)
	if storage_err != nil {
		delete(sampled_views, device.allocator, loc)
		free(heap, device.allocator, loc)
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, storage_err
	}

	heap.state            = device
	heap.pool             = pool
	heap.set              = set
	heap.sampled_views    = sampled_views
	heap.storage_views    = storage_views
	heap.capacity         = capacity
	heap.storage_capacity = actual_storage
	return heap, nil
}

destroy_texture_descriptor_heap :: proc(heap: ^Texture_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	allocator := heap.state.allocator
	vk_dev := heap.state.device
	for view in heap.sampled_views {
		if view != 0 {
			vk.DestroyImageView(vk_dev, view, nil)
		}
	}
	for view in heap.storage_views {
		if view != 0 {
			vk.DestroyImageView(vk_dev, view, nil)
		}
	}
	if heap.pool != 0 {
		vk.DestroyDescriptorPool(vk_dev, heap.pool, nil)
	}
	delete(heap.sampled_views, allocator, loc)
	delete(heap.storage_views, allocator, loc)
	free(heap, allocator, loc)
}

create_sampler_descriptor_heap :: proc(
	device: ^Device,
	capacity: u32,
	loc := #caller_location,
) -> (res: ^Sampler_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_sampler_descriptor_heap requires a valid device and capacity > 0", loc)
	if capacity > device.max_sampler_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Sampler_Descriptor_Heap capacity exceeds device bindless sampler limits", loc)
	}

	pool_size := vk.DescriptorPoolSize {
		type            = .SAMPLER,
		descriptorCount = device.max_sampler_descriptors,
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.UPDATE_AFTER_BIND},
		maxSets       = 1,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size,
	}
	pool: vk.DescriptorPool
	vk_check(vk.CreateDescriptorPool(device.device, &pool_info, nil, &pool), "vkCreateDescriptorPool (samplers)", 0, loc) or_return

	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = pool,
		descriptorSetCount = 1,
		pSetLayouts        = &device.sampler_set_layout,
	}
	set: vk.DescriptorSet
	if err := vk_check(vk.AllocateDescriptorSets(device.device, &alloc_info, &set), "vkAllocateDescriptorSets (samplers)", 0, loc); err != nil {
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, err
	}

	heap, heap_err := new(Sampler_Descriptor_Heap, device.allocator, loc)
	if heap_err != nil {
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, heap_err
	}
	samplers, smp_err := make([]vk.Sampler, int(capacity), device.allocator, loc)
	if smp_err != nil {
		free(heap, device.allocator, loc)
		vk.DestroyDescriptorPool(device.device, pool, nil)
		return nil, smp_err
	}

	heap.state    = device
	heap.pool     = pool
	heap.set      = set
	heap.samplers = samplers
	heap.capacity = capacity
	return heap, nil
}

destroy_sampler_descriptor_heap :: proc(heap: ^Sampler_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	allocator := heap.state.allocator
	vk_dev := heap.state.device
	for smp in heap.samplers {
		if smp != 0 {
			vk.DestroySampler(vk_dev, smp, nil)
		}
	}
	if heap.pool != 0 {
		vk.DestroyDescriptorPool(vk_dev, heap.pool, nil)
	}
	delete(heap.samplers, allocator, loc)
	free(heap, allocator, loc)
}

write_texture_descriptor :: proc(
	heap: ^Texture_Descriptor_Heap,
	index: u32,
	texture: ^Texture,
	type: Texture_Descriptor_Type,
	desc: Texture_Descriptor_Desc = {format = .Undefined, aspect = .Automatic},
	loc := #caller_location,
) -> Error {
	assert(heap != nil && texture != nil && heap.state == texture.state, "write_texture_descriptor requires a valid heap and matching texture", loc)
	max_index := heap.capacity if type == .Sampled else heap.storage_capacity
	assert(index < max_index, "write_texture_descriptor index out of range for descriptor type", loc)

	descriptor_usage := vk.ImageUsageFlags{.SAMPLED} if type == .Sampled else vk.ImageUsageFlags{.STORAGE}

	descriptor_aspect: vk.ImageAspectFlags
	switch desc.aspect {
	case .Automatic:
		if has_depth_aspect(texture.format) {
			descriptor_aspect = {.DEPTH}
		} else if has_stencil_aspect(texture.format) {
			descriptor_aspect = {.STENCIL}
		} else {
			descriptor_aspect = {.COLOR}
		}
	case .Color:   descriptor_aspect = {.COLOR}
	case .Depth:   descriptor_aspect = {.DEPTH}
	case .Stencil: descriptor_aspect = {.STENCIL}
	}
	view_usage := vk.ImageViewUsageCreateInfo {
		sType = .IMAGE_VIEW_USAGE_CREATE_INFO,
		usage = descriptor_usage,
	}
	view_info := vk.ImageViewCreateInfo {
		sType    = .IMAGE_VIEW_CREATE_INFO,
		pNext    = &view_usage,
		image    = texture.image,
		viewType = to_vk_view_type(texture.type),
		format   = to_vk_format(texture.format if desc.format == .Undefined else desc.format),
		subresourceRange = {
			aspectMask     = descriptor_aspect,
			baseMipLevel   = desc.base_mip,
			levelCount     = vk.REMAINING_MIP_LEVELS if desc.mip_count == 0 else desc.mip_count,
			baseArrayLayer = desc.base_layer,
			layerCount     = vk.REMAINING_ARRAY_LAYERS if desc.layer_count == 0 else desc.layer_count,
		},
	}

	device := heap.state
	new_view: vk.ImageView
	vk_check(vk.CreateImageView(device.device, &view_info, nil, &new_view), "vkCreateImageView (descriptor)", 0, loc) or_return

	image_info := vk.DescriptorImageInfo {
		imageView   = new_view,
		imageLayout = .GENERAL,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = heap.set,
		dstBinding      = 0 if type == .Sampled else 1,
		dstArrayElement = index,
		descriptorCount = 1,
		descriptorType  = .SAMPLED_IMAGE if type == .Sampled else .STORAGE_IMAGE,
		pImageInfo      = &image_info,
	}

	sync.mutex_lock(&heap.mutex)
	vk.UpdateDescriptorSets(device.device, 1, &write, 0, nil)
	target_views := heap.sampled_views if type == .Sampled else heap.storage_views
	old_view := target_views[index]
	target_views[index] = new_view
	sync.mutex_unlock(&heap.mutex)

	if old_view != 0 {
		vk.DestroyImageView(device.device, old_view, nil)
	}
	return nil
}

write_sampler_descriptor :: proc(
	heap: ^Sampler_Descriptor_Heap,
	index: u32,
	desc: Sampler_Desc = {},
	loc := #caller_location,
) -> Error {
	assert(heap != nil && index < heap.capacity, "write_sampler_descriptor requires a valid heap and in-range index", loc)
	device := heap.state
	max_aniso := min(f32(4.0), device.physical_properties.limits.maxSamplerAnisotropy)
	sampler_info := vk.SamplerCreateInfo {
		sType            = .SAMPLER_CREATE_INFO,
		magFilter        = to_vk_filter(desc.mag_filter),
		minFilter        = to_vk_filter(desc.min_filter),
		mipmapMode       = to_vk_mipmap_mode(desc.mip_filter),
		addressModeU     = vk.SamplerAddressMode(desc.address_u),
		addressModeV     = vk.SamplerAddressMode(desc.address_v),
		addressModeW     = vk.SamplerAddressMode(desc.address_w),
		anisotropyEnable = b32(desc.anisotropic),
		maxAnisotropy    = max_aniso if desc.anisotropic else 1.0,
		compareEnable    = b32(desc.compare_enabled),
		compareOp        = to_vk_compare_op(desc.compare, .LESS_OR_EQUAL),
		maxLod           = vk.LOD_CLAMP_NONE,
	}

	new_sampler: vk.Sampler
	vk_check(vk.CreateSampler(device.device, &sampler_info, nil, &new_sampler), "vkCreateSampler (descriptor)", 0, loc) or_return

	image_info := vk.DescriptorImageInfo {
		sampler = new_sampler,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = heap.set,
		dstBinding      = 0,
		dstArrayElement = index,
		descriptorCount = 1,
		descriptorType  = .SAMPLER,
		pImageInfo      = &image_info,
	}

	sync.mutex_lock(&heap.mutex)
	vk.UpdateDescriptorSets(device.device, 1, &write, 0, nil)
	old_sampler := heap.samplers[index]
	heap.samplers[index] = new_sampler
	sync.mutex_unlock(&heap.mutex)

	if old_sampler != 0 {
		vk.DestroySampler(device.device, old_sampler, nil)
	}
	return nil
}
