package wvk

import "core:mem"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Bindless Texture & Sampler Descriptor Heaps
// Native: `VK_EXT_descriptor_heap` (zero VkImageView/VkSampler objects, lock-free)
// Fallback: `VK_EXT_descriptor_buffer` (refcounted Descriptor_Object, lock-free on disjoint slots)
// -----------------------------------------------------------------------------

@(private = "file")
release_descriptor_object :: proc(device: ^Device, object: ^Descriptor_Object, loc := #caller_location) {
	if object == nil do return
	if sync.atomic_sub_explicit(&object.references, 1, .Acq_Rel) > 1 do return
	if object.view != 0 do vk.DestroyImageView(device.device, object.view, nil)
	if object.sampler != 0 do vk.DestroySampler(device.device, object.sampler, nil)
	free(object, device.allocator, loc)
}

@(private = "file")
copy_descriptor_objects :: proc(
	device: ^Device,
	source: []^Descriptor_Object,
	destination: []^Descriptor_Object,
	loc := #caller_location,
) {
	for obj in source {
		if obj != nil {
			sync.atomic_add_explicit(&obj.references, 1, .Relaxed)
		}
	}
	for obj in destination {
		release_descriptor_object(device, obj, loc)
	}
	mem.copy(raw_data(destination), raw_data(source), len(source) * size_of(^Descriptor_Object))
}

@(private = "file")
upload_texture_descriptors :: proc(heap: ^Texture_Descriptor_Heap, index: u32, count: u32) {
	device := heap.state
	stride := device.resource_descriptor_stride
	if device.descriptor_heap {
		byte_offset := u64(index) * stride
		byte_count  := int(u64(count) * stride)
		mem.copy_non_overlapping(
			rawptr(uintptr(heap.storage.range.cpu) + uintptr(byte_offset)),
			rawptr(uintptr(raw_data(heap.descriptors)) + uintptr(byte_offset)),
			byte_count,
		)
		return
	}
	sampled_size := u64(device.descriptor_properties.sampledImageDescriptorSize)
	storage_size := u64(device.descriptor_properties.storageImageDescriptorSize)
	sampled_base := u64(device.descriptor_offsets[0])
	storage_base := u64(heap.storage_offset) + u64(device.descriptor_offsets[1])
	cpu_base     := uintptr(heap.storage.range.cpu)
	cache_base   := uintptr(raw_data(heap.descriptors))
	for slot := u64(index); slot < u64(index) + u64(count); slot += 1 {
		cache_ptr := cache_base + uintptr(slot * stride)
		mem.copy_non_overlapping(
			rawptr(cpu_base + uintptr(sampled_base + slot * sampled_size)),
			rawptr(cache_ptr),
			int(sampled_size),
		)
		mem.copy_non_overlapping(
			rawptr(cpu_base + uintptr(storage_base + slot * storage_size)),
			rawptr(cache_ptr + uintptr(sampled_size)),
			int(storage_size),
		)
	}
}

create_texture_descriptor_heap :: proc(
	device: ^Device,
	capacity: u32,
	loc := #caller_location,
) -> (res: ^Texture_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_texture_descriptor_heap requires a valid device and capacity > 0", loc)
	if capacity > device.max_sampled_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Texture_Descriptor_Heap capacity exceeds device descriptor limits", loc)
	}

	storage_offset: vk.DeviceSize = 0
	size: vk.DeviceSize = vk.DeviceSize(u64(capacity) * device.resource_descriptor_stride)
	if !device.descriptor_heap {
		sampled_size := u64(device.descriptor_properties.sampledImageDescriptorSize)
		storage_size := u64(device.descriptor_properties.storageImageDescriptorSize)
		offset_align := max(u64(device.descriptor_properties.descriptorBufferOffsetAlignment), 1)
		storage_offset = vk.DeviceSize(align_up(u64(device.descriptor_offsets[0]) + u64(capacity) * sampled_size, offset_align, loc))
		size = storage_offset + device.descriptor_offsets[1] + vk.DeviceSize(u64(capacity) * storage_size)
		if capacity > device.descriptor_counts[0] || capacity > device.descriptor_counts[1] ||
		   size > device.descriptor_properties.maxResourceDescriptorBufferRange {
			return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Texture_Descriptor_Heap capacity exceeds device descriptor buffer limits", loc)
		}
	}

	heap := new(Texture_Descriptor_Heap, device.allocator, loc) or_return
	heap.state          = device
	heap.capacity       = capacity
	heap.storage_offset = storage_offset
	defer if err != nil {
		destroy_texture_descriptor_heap(heap, loc)
	}

	heap.storage     = device_allocate_descriptor_heap(device, size, .Texture, loc) or_return
	heap.descriptors = make([]byte, int(u64(capacity) * device.resource_descriptor_stride), device.allocator, loc) or_return
	if !device.descriptor_heap {
		heap.objects = make([]^Descriptor_Object, int(capacity), device.allocator, loc) or_return
	}
	return heap, nil
}

destroy_texture_descriptor_heap :: proc(heap: ^Texture_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	device    := heap.state
	allocator := device.allocator
	for obj in heap.objects {
		release_descriptor_object(device, obj, loc)
	}
	destroy_gpu_heap(heap.storage, loc)
	delete(heap.objects, allocator, loc)
	delete(heap.descriptors, allocator, loc)
	free(heap, allocator, loc)
}

create_sampler_descriptor_heap :: proc(
	device: ^Device,
	capacity: u32,
	loc := #caller_location,
) -> (res: ^Sampler_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_sampler_descriptor_heap requires a valid device and capacity > 0", loc)
	if capacity > device.max_sampler_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Sampler_Descriptor_Heap capacity exceeds device sampler descriptor limits", loc)
	}

	offset := vk.DeviceSize(0) if device.descriptor_heap else device.descriptor_offsets[2]
	size := vk.DeviceSize(u64(capacity) * device.sampler_descriptor_stride) + offset
	if !device.descriptor_heap &&
	   (capacity > device.descriptor_counts[2] || size > device.descriptor_properties.maxSamplerDescriptorBufferRange) {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Sampler_Descriptor_Heap capacity exceeds device descriptor buffer limits", loc)
	}

	heap := new(Sampler_Descriptor_Heap, device.allocator, loc) or_return
	heap.state    = device
	heap.capacity = capacity
	defer if err != nil {
		destroy_sampler_descriptor_heap(heap, loc)
	}

	heap.storage     = device_allocate_descriptor_heap(device, size, .Sampler, loc) or_return
	heap.descriptors = make([]byte, int(u64(capacity) * device.sampler_descriptor_stride), device.allocator, loc) or_return
	if !device.descriptor_heap {
		heap.objects = make([]^Descriptor_Object, int(capacity), device.allocator, loc) or_return
	}
	return heap, nil
}

destroy_sampler_descriptor_heap :: proc(heap: ^Sampler_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	device    := heap.state
	allocator := device.allocator
	for obj in heap.objects {
		release_descriptor_object(device, obj, loc)
	}
	destroy_gpu_heap(heap.storage, loc)
	delete(heap.objects, allocator, loc)
	delete(heap.descriptors, allocator, loc)
	free(heap, allocator, loc)
}

copy_texture_descriptors :: proc(
	source: ^Texture_Descriptor_Heap,
	source_index: u32,
	destination: ^Texture_Descriptor_Heap,
	destination_index: u32,
	count: u32,
	loc := #caller_location,
) {
	assert(source != nil && destination != nil && source.state == destination.state, "copy_texture_descriptors requires matching valid heaps", loc)
	assert(source_index <= source.capacity && count <= source.capacity - source_index, "copy_texture_descriptors source range out of bounds", loc)
	assert(destination_index <= destination.capacity && count <= destination.capacity - destination_index, "copy_texture_descriptors destination range out of bounds", loc)
	if count == 0 || (source == destination && source_index == destination_index) do return

	if source.objects != nil {
		copy_descriptor_objects(
			source.state,
			source.objects[source_index : source_index + count],
			destination.objects[destination_index : destination_index + count],
			loc,
		)
	}
	stride := source.state.resource_descriptor_stride
	mem.copy(
		rawptr(uintptr(raw_data(destination.descriptors)) + uintptr(u64(destination_index) * stride)),
		rawptr(uintptr(raw_data(source.descriptors)) + uintptr(u64(source_index) * stride)),
		int(u64(count) * stride),
	)
	upload_texture_descriptors(destination, destination_index, count)
}

copy_sampler_descriptors :: proc(
	source: ^Sampler_Descriptor_Heap,
	source_index: u32,
	destination: ^Sampler_Descriptor_Heap,
	destination_index: u32,
	count: u32,
	loc := #caller_location,
) {
	assert(source != nil && destination != nil && source.state == destination.state, "copy_sampler_descriptors requires matching valid heaps", loc)
	assert(source_index <= source.capacity && count <= source.capacity - source_index, "copy_sampler_descriptors source range out of bounds", loc)
	assert(destination_index <= destination.capacity && count <= destination.capacity - destination_index, "copy_sampler_descriptors destination range out of bounds", loc)
	if count == 0 || (source == destination && source_index == destination_index) do return

	device := source.state
	if source.objects != nil {
		copy_descriptor_objects(
			device,
			source.objects[source_index : source_index + count],
			destination.objects[destination_index : destination_index + count],
			loc,
		)
	}
	stride := device.sampler_descriptor_stride
	dst_byte_offset := u64(destination_index) * stride
	byte_count      := int(u64(count) * stride)
	mem.copy(
		rawptr(uintptr(raw_data(destination.descriptors)) + uintptr(dst_byte_offset)),
		rawptr(uintptr(raw_data(source.descriptors)) + uintptr(u64(source_index) * stride)),
		byte_count,
	)
	base_offset := u64(0) if device.descriptor_heap else u64(device.descriptor_offsets[2])
	mem.copy_non_overlapping(
		rawptr(uintptr(destination.storage.range.cpu) + uintptr(base_offset + dst_byte_offset)),
		rawptr(uintptr(raw_data(destination.descriptors)) + uintptr(dst_byte_offset)),
		byte_count,
	)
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
	assert(index < heap.capacity, "write_texture_descriptor index out of range", loc)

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
	stride := device.resource_descriptor_stride
	slot_ptr := rawptr(uintptr(raw_data(heap.descriptors)) + uintptr(u64(index) * stride))

	if !device.descriptor_heap {
		object := new(Descriptor_Object, device.allocator, loc) or_return
		object.references = 1
		if view_err := vk_check(vk.CreateImageView(device.device, &view_info, nil, &object.view), "vkCreateImageView (descriptor)", 0, loc); view_err != nil {
			free(object, device.allocator, loc)
			return view_err
		}
		image_info := vk.DescriptorImageInfo {
			imageView   = object.view,
			imageLayout = .GENERAL,
		}
		get_info := vk.DescriptorGetInfoEXT {
			sType = .DESCRIPTOR_GET_INFO_EXT,
			type  = .SAMPLED_IMAGE if type == .Sampled else .STORAGE_IMAGE,
		}
		if type == .Sampled {
			get_info.data.pSampledImage = &image_info
		} else {
			get_info.data.pStorageImage = &image_info
		}
		sampled_size := device.descriptor_properties.sampledImageDescriptorSize
		storage_size := device.descriptor_properties.storageImageDescriptorSize
		mem.zero(slot_ptr, int(stride))
		dst_ptr  := slot_ptr if type == .Sampled else rawptr(uintptr(slot_ptr) + uintptr(sampled_size))
		dst_size := sampled_size if type == .Sampled else storage_size
		vk.GetDescriptorEXT(device.device, &get_info, dst_size, dst_ptr)
		release_descriptor_object(device, heap.objects[index], loc)
		heap.objects[index] = object
		upload_texture_descriptors(heap, index, 1)
		return nil
	}

	image_descriptor := vk.ImageDescriptorInfoEXT {
		sType  = .IMAGE_DESCRIPTOR_INFO_EXT,
		pView  = &view_info,
		layout = .GENERAL,
	}
	descriptor_info := vk.ResourceDescriptorInfoEXT {
		sType = .RESOURCE_DESCRIPTOR_INFO_EXT,
		type  = .SAMPLED_IMAGE if type == .Sampled else .STORAGE_IMAGE,
		data  = {pImage = &image_descriptor},
	}
	image_size := u64(device.heap_properties.imageDescriptorSize)
	if stride > image_size {
		mem.zero(rawptr(uintptr(slot_ptr) + uintptr(image_size)), int(stride - image_size))
	}
	destination := vk.HostAddressRangeEXT {
		address = slot_ptr,
		size    = int(image_size),
	}
	vk_check(vk.WriteResourceDescriptorsEXT(device.device, 1, &descriptor_info, &destination), "vkWriteResourceDescriptorsEXT", 0, loc) or_return
	mem.copy_non_overlapping(
		rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(index) * stride)),
		slot_ptr,
		int(stride),
	)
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

	stride   := device.sampler_descriptor_stride
	slot_ptr := rawptr(uintptr(raw_data(heap.descriptors)) + uintptr(u64(index) * stride))

	if !device.descriptor_heap {
		object := new(Descriptor_Object, device.allocator, loc) or_return
		object.references = 1
		if smp_err := vk_check(vk.CreateSampler(device.device, &sampler_info, nil, &object.sampler), "vkCreateSampler (descriptor)", 0, loc); smp_err != nil {
			free(object, device.allocator, loc)
			return smp_err
		}
		get_info := vk.DescriptorGetInfoEXT {
			sType = .DESCRIPTOR_GET_INFO_EXT,
			type  = .SAMPLER,
			data  = {pSampler = &object.sampler},
		}
		vk.GetDescriptorEXT(device.device, &get_info, int(stride), slot_ptr)
		release_descriptor_object(device, heap.objects[index], loc)
		heap.objects[index] = object
		mem.copy_non_overlapping(
			rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(device.descriptor_offsets[2]) + u64(index) * stride)),
			slot_ptr,
			int(stride),
		)
		return nil
	}

	destination := vk.HostAddressRangeEXT {
		address = slot_ptr,
		size    = int(stride),
	}
	vk_check(vk.WriteSamplerDescriptorsEXT(device.device, 1, &sampler_info, &destination), "vkWriteSamplerDescriptorsEXT", 0, loc) or_return
	mem.copy_non_overlapping(
		rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(index) * stride)),
		slot_ptr,
		int(stride),
	)
	return nil
}
