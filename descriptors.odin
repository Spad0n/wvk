package wvk

import "base:runtime"
import "core:mem"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Bindless Descriptor & Sampler Types
// -----------------------------------------------------------------------------

// Selects whether `write_texture_descriptor` writes a sampled or storage image descriptor.
Texture_Descriptor_Type :: enum u8 {
	Sampled,
	Storage,
}

// Subresource and format overrides for `write_texture_descriptor`.
Texture_Descriptor_Desc :: struct {
	format:      Format,
	aspect:      Texture_Aspect,
	base_mip:    u32,
	mip_count:   u32,
	base_layer:  u32,
	layer_count: u32,
}

// Sampling filter mode. `.Linear == 0` so zero-initialized `Sampler_Desc` uses linear filtering.
Filter :: enum u8 {
	Linear  = 0,
	Nearest = 1,
}

// Texture coordinate wrapping mode for `Sampler_Desc`.
Address_Mode :: enum u8 {
	Repeat,
	Mirrored_Repeat,
	Clamp_To_Edge,
}

// Sampler configuration encoded by `write_sampler_descriptor`.
Sampler_Desc :: struct {
	min_filter:      Filter,
	mag_filter:      Filter,
	mip_filter:      Filter,
	address_u:       Address_Mode,
	address_v:       Address_Mode,
	address_w:       Address_Mode,
	anisotropic:     bool,
	compare_enabled: bool,
	compare:         Compare_Op,
}

@(private)
Descriptor_Heap_Base :: struct {
	state:       ^Device,
	storage:     Gpu_Heap,
	descriptors: []byte,
	objects:     []^Descriptor_Object,
	capacity:    u32,
}

// Application-owned bindless texture descriptor heap (native `VK_EXT_descriptor_heap` or fallback `VK_EXT_descriptor_buffer`).
Texture_Descriptor_Heap :: struct {
	using base:     Descriptor_Heap_Base,
	storage_offset: vk.DeviceSize,
}

// Application-owned bindless sampler descriptor heap (native `VK_EXT_descriptor_heap` or fallback `VK_EXT_descriptor_buffer`).
Sampler_Descriptor_Heap :: struct {
	using base: Descriptor_Heap_Base,
}

// -----------------------------------------------------------------------------
// Private Descriptor Helpers (Honest Minimal Signatures)
// -----------------------------------------------------------------------------

@(private = "file")
release_descriptor_object :: proc(vk_device: vk.Device, allocator: runtime.Allocator, object: ^Descriptor_Object, loc := #caller_location) {
	if object == nil do return
	if sync.atomic_sub_explicit(&object.references, 1, .Acq_Rel) > 1 do return
	if object.view    != 0 do vk.DestroyImageView(vk_device, object.view, nil)
	if object.sampler != 0 do vk.DestroySampler(vk_device, object.sampler, nil)
	free(object, allocator, loc)
}

@(private = "file")
init_descriptor_heap_base :: proc(
	base: ^Descriptor_Heap_Base,
	device: ^Device,
	capacity: u32,
	gpu_size: vk.DeviceSize,
	stride: u64,
	kind: Descriptor_Heap_Kind,
	loc := #caller_location,
) -> Error {
	base.state    = device
	base.capacity = capacity
	base.storage     = device_allocate_descriptor_heap(device, gpu_size, kind, loc) or_return
	base.descriptors = make([]byte, int(u64(capacity) * stride), device.allocator, loc) or_return
	if !device.descriptor_heap {
		base.objects = make([]^Descriptor_Object, int(capacity), device.allocator, loc) or_return
	}
	return nil
}

@(private = "file")
destroy_descriptor_heap_base :: proc(base: ^Descriptor_Heap_Base, loc := #caller_location) {
	vk_dev, allocator := base.state.device, base.state.allocator
	for obj in base.objects do release_descriptor_object(vk_dev, allocator, obj, loc)
	destroy_gpu_heap(base.storage, loc)
	delete(base.objects, allocator, loc)
	delete(base.descriptors, allocator, loc)
}

@(private = "file")
copy_descriptor_range :: proc(
	src, dst: ^Descriptor_Heap_Base,
	src_index, dst_index, count: u32,
	stride: u64,
	loc := #caller_location,
) -> bool {
	assert(src != nil && dst != nil && src.state == dst.state, "descriptor copy requires matching valid heaps", loc)
	assert(src_index <= src.capacity && count <= src.capacity - src_index, "descriptor copy source range out of bounds", loc)
	assert(dst_index <= dst.capacity && count <= dst.capacity - dst_index, "descriptor copy destination range out of bounds", loc)
	if count == 0 || (src == dst && src_index == dst_index) do return false

	if src.objects != nil {
		src_objs := src.objects[src_index : src_index + count]
		dst_objs := dst.objects[dst_index : dst_index + count]
		for obj in src_objs do if obj != nil do sync.atomic_add_explicit(&obj.references, 1, .Relaxed)
		for obj in dst_objs do release_descriptor_object(src.state.device, src.state.allocator, obj, loc)
		mem.copy(raw_data(dst_objs), raw_data(src_objs), len(src_objs) * size_of(^Descriptor_Object))
	}
	mem.copy(
		rawptr(uintptr(raw_data(dst.descriptors)) + uintptr(u64(dst_index) * stride)),
		rawptr(uintptr(raw_data(src.descriptors)) + uintptr(u64(src_index) * stride)),
		int(u64(count) * stride),
	)
	return true
}

@(private = "file")
upload_texture_descriptors :: proc "contextless" (heap: ^Texture_Descriptor_Heap, index, count: u32) {
	device := heap.state
	stride := device.resource_descriptor_stride
	if device.descriptor_heap {
		off := uintptr(u64(index) * stride)
		mem.copy_non_overlapping(rawptr(uintptr(heap.storage.range.cpu) + off), rawptr(uintptr(raw_data(heap.descriptors)) + off), int(u64(count) * stride))
		return
	}
	sampled_size := u64(device.descriptor_properties.sampledImageDescriptorSize)
	storage_size := u64(device.descriptor_properties.storageImageDescriptorSize)
	sampled_base := u64(device.descriptor_offsets[0])
	storage_base := u64(heap.storage_offset) + u64(device.descriptor_offsets[1])
	cpu_base, cache_base := uintptr(heap.storage.range.cpu), uintptr(raw_data(heap.descriptors))
	for slot := u64(index); slot < u64(index) + u64(count); slot += 1 {
		cache_ptr := cache_base + uintptr(slot * stride)
		mem.copy_non_overlapping(rawptr(cpu_base + uintptr(sampled_base + slot * sampled_size)), rawptr(cache_ptr), int(sampled_size))
		mem.copy_non_overlapping(rawptr(cpu_base + uintptr(storage_base + slot * storage_size)), rawptr(cache_ptr + uintptr(sampled_size)), int(storage_size))
	}
}

// -----------------------------------------------------------------------------
// Public Bindless Descriptor Heap API
// -----------------------------------------------------------------------------

create_texture_descriptor_heap :: proc(device: ^Device, capacity: u32, loc := #caller_location) -> (res: ^Texture_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_texture_descriptor_heap requires a valid device and capacity > 0", loc)
	if capacity > device.max_sampled_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Texture_Descriptor_Heap capacity exceeds device descriptor limits", loc)
	}

	storage_offset: vk.DeviceSize
	size := vk.DeviceSize(u64(capacity) * device.resource_descriptor_stride)
	if !device.descriptor_heap {
		sampled_size := u64(device.descriptor_properties.sampledImageDescriptorSize)
		storage_size := u64(device.descriptor_properties.storageImageDescriptorSize)
		offset_align := max(u64(device.descriptor_properties.descriptorBufferOffsetAlignment), 1)
		storage_offset = vk.DeviceSize(align_up(u64(device.descriptor_offsets[0]) + u64(capacity) * sampled_size, offset_align, loc))
		size = storage_offset + device.descriptor_offsets[1] + vk.DeviceSize(u64(capacity) * storage_size)
		if capacity > device.descriptor_counts[0] || capacity > device.descriptor_counts[1] || size > device.descriptor_properties.maxResourceDescriptorBufferRange {
			return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Texture_Descriptor_Heap capacity exceeds device descriptor buffer limits", loc)
		}
	}

	heap := new(Texture_Descriptor_Heap, device.allocator, loc) or_return
	defer if err != nil do destroy_texture_descriptor_heap(heap, loc)
	heap.storage_offset = storage_offset
	init_descriptor_heap_base(&heap.base, device, capacity, size, device.resource_descriptor_stride, .Texture, loc) or_return
	return heap, nil
}

destroy_texture_descriptor_heap :: proc(heap: ^Texture_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	allocator := heap.state.allocator
	destroy_descriptor_heap_base(&heap.base, loc)
	free(heap, allocator, loc)
}

create_sampler_descriptor_heap :: proc(device: ^Device, capacity: u32, loc := #caller_location) -> (res: ^Sampler_Descriptor_Heap, err: Error) {
	assert(device != nil && capacity > 0, "create_sampler_descriptor_heap requires a valid device and capacity > 0", loc)
	if capacity > device.max_sampler_descriptors {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Sampler_Descriptor_Heap capacity exceeds device sampler descriptor limits", loc)
	}
	offset := vk.DeviceSize(0) if device.descriptor_heap else device.descriptor_offsets[2]
	size := vk.DeviceSize(u64(capacity) * device.sampler_descriptor_stride) + offset
	if !device.descriptor_heap && (capacity > device.descriptor_counts[2] || size > device.descriptor_properties.maxSamplerDescriptorBufferRange) {
		return nil, unsupported_err(.Descriptor_Limit_Exceeded, "Sampler_Descriptor_Heap capacity exceeds device descriptor buffer limits", loc)
	}

	heap := new(Sampler_Descriptor_Heap, device.allocator, loc) or_return
	defer if err != nil do destroy_sampler_descriptor_heap(heap, loc)
	init_descriptor_heap_base(&heap.base, device, capacity, size, device.sampler_descriptor_stride, .Sampler, loc) or_return
	return heap, nil
}

destroy_sampler_descriptor_heap :: proc(heap: ^Sampler_Descriptor_Heap, loc := #caller_location) {
	if heap == nil do return
	allocator := heap.state.allocator
	destroy_descriptor_heap_base(&heap.base, loc)
	free(heap, allocator, loc)
}

copy_texture_descriptors :: proc(
	source: ^Texture_Descriptor_Heap, source_index: u32,
	destination: ^Texture_Descriptor_Heap, destination_index: u32,
	count: u32, loc := #caller_location,
) {
	assert(source != nil && destination != nil, "copy_texture_descriptors requires non-nil heaps", loc)
	if copy_descriptor_range(&source.base, &destination.base, source_index, destination_index, count, source.state.resource_descriptor_stride, loc) {
		upload_texture_descriptors(destination, destination_index, count)
	}
}

copy_sampler_descriptors :: proc(
	source: ^Sampler_Descriptor_Heap, source_index: u32,
	destination: ^Sampler_Descriptor_Heap, destination_index: u32,
	count: u32, loc := #caller_location,
) {
	assert(source != nil && destination != nil, "copy_sampler_descriptors requires non-nil heaps", loc)
	device := source.state
	stride := device.sampler_descriptor_stride
	if !copy_descriptor_range(&source.base, &destination.base, source_index, destination_index, count, stride, loc) do return
	dst_off := u64(destination_index) * stride
	base_off := u64(0) if device.descriptor_heap else u64(device.descriptor_offsets[2])
	mem.copy_non_overlapping(
		rawptr(uintptr(destination.storage.range.cpu) + uintptr(base_off + dst_off)),
		rawptr(uintptr(raw_data(destination.descriptors)) + uintptr(dst_off)),
		int(u64(count) * stride),
	)
}

write_texture_descriptor :: proc(
	heap: ^Texture_Descriptor_Heap,
	index: u32,
	texture: ^Texture,
	type: Texture_Descriptor_Type,
	desc: Texture_Descriptor_Desc = {format = .Undefined, aspect = .Automatic},
	loc := #caller_location,
) -> (err: Error) {
	assert(heap != nil && texture != nil && heap.state == texture.state, "write_texture_descriptor requires a valid heap and matching texture", loc)
	assert(index < heap.capacity, "write_texture_descriptor index out of range", loc)

	view_usage := vk.ImageViewUsageCreateInfo{
		sType = .IMAGE_VIEW_USAGE_CREATE_INFO,
		usage = {.SAMPLED} if type == .Sampled else {.STORAGE},
	}
	view_info := vk.ImageViewCreateInfo{
		sType    = .IMAGE_VIEW_CREATE_INFO,
		pNext    = &view_usage,
		image    = texture.image,
		viewType = VK_VIEW_TYPES[texture.type],
		format   = to_vk_format(texture.format if desc.format == .Undefined else desc.format),
		subresourceRange = {
			aspectMask     = resolve_descriptor_aspect(texture.format, desc.aspect),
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
		defer if err != nil do free(object, device.allocator, loc)
		object.references = 1
		vk_check(vk.CreateImageView(device.device, &view_info, nil, &object.view), "vkCreateImageView (descriptor)", 0, loc) or_return
		image_info := vk.DescriptorImageInfo{imageView = object.view, imageLayout = .GENERAL}
		get_info := vk.DescriptorGetInfoEXT{sType = .DESCRIPTOR_GET_INFO_EXT, type = .SAMPLED_IMAGE if type == .Sampled else .STORAGE_IMAGE}
		if type == .Sampled { get_info.data.pSampledImage = &image_info } else { get_info.data.pStorageImage = &image_info }
		sampled_size, storage_size := device.descriptor_properties.sampledImageDescriptorSize, device.descriptor_properties.storageImageDescriptorSize
		mem.zero(slot_ptr, int(stride))
		dst_ptr  := slot_ptr if type == .Sampled else rawptr(uintptr(slot_ptr) + uintptr(sampled_size))
		vk.GetDescriptorEXT(device.device, &get_info, sampled_size if type == .Sampled else storage_size, dst_ptr)
		release_descriptor_object(device.device, device.allocator, heap.objects[index], loc)
		heap.objects[index] = object
		upload_texture_descriptors(heap, index, 1)
		return nil
	}

	image_desc := vk.ImageDescriptorInfoEXT{sType = .IMAGE_DESCRIPTOR_INFO_EXT, pView = &view_info, layout = .GENERAL}
	desc_info  := vk.ResourceDescriptorInfoEXT{sType = .RESOURCE_DESCRIPTOR_INFO_EXT, type = .SAMPLED_IMAGE if type == .Sampled else .STORAGE_IMAGE, data = {pImage = &image_desc}}
	image_size := u64(device.heap_properties.imageDescriptorSize)
	if stride > image_size do mem.zero(rawptr(uintptr(slot_ptr) + uintptr(image_size)), int(stride - image_size))
	destination := vk.HostAddressRangeEXT{address = slot_ptr, size = int(image_size)}
	vk_check(vk.WriteResourceDescriptorsEXT(device.device, 1, &desc_info, &destination), "vkWriteResourceDescriptorsEXT", 0, loc) or_return
	mem.copy_non_overlapping(rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(index) * stride)), slot_ptr, int(stride))
	return nil
}

write_sampler_descriptor :: proc(heap: ^Sampler_Descriptor_Heap, index: u32, desc: Sampler_Desc = {}, loc := #caller_location) -> (err: Error) {
	assert(heap != nil && index < heap.capacity, "write_sampler_descriptor requires a valid heap and in-range index", loc)
	device := heap.state
	max_aniso := min(f32(4.0), device.physical_properties.limits.maxSamplerAnisotropy)
	sampler_info := vk.SamplerCreateInfo{
		sType            = .SAMPLER_CREATE_INFO,
		magFilter        = .NEAREST if desc.mag_filter == .Nearest else .LINEAR,
		minFilter        = .NEAREST if desc.min_filter == .Nearest else .LINEAR,
		mipmapMode       = .NEAREST if desc.mip_filter == .Nearest else .LINEAR,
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
		defer if err != nil do free(object, device.allocator, loc)
		object.references = 1
		vk_check(vk.CreateSampler(device.device, &sampler_info, nil, &object.sampler), "vkCreateSampler (descriptor)", 0, loc) or_return
		get_info := vk.DescriptorGetInfoEXT{sType = .DESCRIPTOR_GET_INFO_EXT, type = .SAMPLER, data = {pSampler = &object.sampler}}
		vk.GetDescriptorEXT(device.device, &get_info, int(stride), slot_ptr)
		release_descriptor_object(device.device, device.allocator, heap.objects[index], loc)
		heap.objects[index] = object
		mem.copy_non_overlapping(rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(device.descriptor_offsets[2]) + u64(index) * stride)), slot_ptr, int(stride))
		return nil
	}

	destination := vk.HostAddressRangeEXT{address = slot_ptr, size = int(stride)}
	vk_check(vk.WriteSamplerDescriptorsEXT(device.device, 1, &sampler_info, &destination), "vkWriteSamplerDescriptorsEXT", 0, loc) or_return
	mem.copy_non_overlapping(rawptr(uintptr(heap.storage.range.cpu) + uintptr(u64(index) * stride)), slot_ptr, int(stride))
	return nil
}
