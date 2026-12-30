package wvk_tests

import "base:intrinsics"
import "base:runtime"
import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:testing"
import "core:thread"
import vk "vendor:vulkan"
import gpu ".."

@(private = "file") WVK_MINIMAL_PROFILE                 :: #config(WVK_MINIMAL_PROFILE, false)
@(private = "file") WVK_DISABLE_DESCRIPTOR_HEAP         :: #config(WVK_DISABLE_DESCRIPTOR_HEAP, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_DEVICE_ADDRESS_COMMANDS :: #config(WVK_DISABLE_DEVICE_ADDRESS_COMMANDS, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS   :: #config(WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_MULTI_QUEUE             :: #config(WVK_DISABLE_MULTI_QUEUE, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_DRAW_INDIRECT_COUNT     :: #config(WVK_DISABLE_DRAW_INDIRECT_COUNT, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_DEPTH_CLAMP             :: #config(WVK_DISABLE_DEPTH_CLAMP, WVK_MINIMAL_PROFILE)
@(private = "file") WVK_DISABLE_WIREFRAME               :: #config(WVK_DISABLE_WIREFRAME, WVK_MINIMAL_PROFILE)

@(private = "file") TEST_SHADER_PACKAGE_MAGIC   :: u32(0x534B5657) // "WVKS"
@(private = "file") TEST_SHADER_PACKAGE_VERSION :: u32(1)
@(private = "file") TEST_SPIRV_MAGIC            :: u32(0x07230203)

@(private = "file")
test_unpack_shader_package :: proc(data: []byte) -> (heap_spv: []byte, buffer_spv: []byte, is_package: bool, valid: bool) {
	HEADER_SIZE :: 4 * size_of(u32)
	if len(data) < HEADER_SIZE || uintptr(raw_data(data)) % align_of(u32) != 0 {
		return nil, nil, false, false
	}
	header := ([^]u32)(raw_data(data))
	if header[0] != TEST_SHADER_PACKAGE_MAGIC do return nil, nil, false, false
	version     := header[1]
	heap_size   := int(header[2])
	buffer_size := int(header[3])
	if version != TEST_SHADER_PACKAGE_VERSION do return nil, nil, true, false
	if (heap_size != 0 && heap_size < 20) || (buffer_size != 0 && buffer_size < 20) ||
	   ((heap_size | buffer_size) & 3) != 0 || (heap_size == 0 && buffer_size == 0) ||
	   HEADER_SIZE + heap_size + buffer_size != len(data) {
		return nil, nil, true, false
	}
	if heap_size > 0 {
		heap_spv = data[HEADER_SIZE : HEADER_SIZE + heap_size]
		if (^u32)(raw_data(heap_spv))^ != TEST_SPIRV_MAGIC do return nil, nil, true, false
	}
	if buffer_size > 0 {
		buffer_spv = data[HEADER_SIZE + heap_size : HEADER_SIZE + heap_size + buffer_size]
		if (^u32)(raw_data(buffer_spv))^ != TEST_SPIRV_MAGIC do return nil, nil, true, false
	}
	return heap_spv, buffer_spv, true, true
}

@(private = "file")
test_spirv_uses_descriptor_heap :: proc(code: []byte) -> bool {
	SPV_OP_EXTENSION :: u16(10)
	SPV_OP_FUNCTION  :: u16(54)
	if len(code) < 5 * size_of(u32) || (len(code) % size_of(u32)) != 0 || uintptr(raw_data(code)) % align_of(u32) != 0 {
		return false
	}
	words := ([^]u32)(raw_data(code))[:len(code) / size_of(u32)]
	if words[0] != TEST_SPIRV_MAGIC do return false
	for pos := 5; pos < len(words); {
		w0 := words[pos]
		wc := int(w0 >> 16)
		op := u16(w0 & 0xFFFF)
		if wc == 0 || pos + wc > len(words) || op == SPV_OP_FUNCTION do break
		if op == SPV_OP_EXTENSION && wc > 1 {
			name_bytes := ([^]byte)(&words[pos + 1])[:(wc - 1) * size_of(u32)]
			if string(cstring(raw_data(name_bytes))) == "SPV_EXT_descriptor_heap" do return true
		}
		pos += wc
	}
	return false
}

TEST_SHADER_CS_SPV_WORDS        :: #load("test_shader_cs.spv", []u32)
TEST_SHADER_VS_SPV_WORDS        :: #load("test_shader_vs.spv", []u32)
TEST_SHADER_POINTS_VS_SPV_WORDS :: #load("test_shader_points_vs.spv", []u32)
TEST_SHADER_FS_SPV_WORDS        :: #load("test_shader_fs.spv", []u32)

Test_Compute_Root :: struct {
	values:       rawptr,
	count:        u32,
	storage_slot: u32,
	width:        u32,
	height:       u32,
}

Test_Vertex :: struct {
	position: [4]f32,
	uv:       [2]f32,
}

Test_Graphics_Root :: struct {
	vertices:     rawptr,
	sampled_slot: u32,
	storage_slot: u32,
	sampler_slot: u32,
	_pad:         u32,
}

#assert(size_of(Test_Compute_Root) == 24)
#assert(size_of(Test_Vertex) == 24)
#assert(size_of(Test_Graphics_Root) == 24)

// Minimal test-local bump helper over `Mem_Ptr` (Phase 2 will add full Bump/Heap/Texture allocators).
@(private = "file")
Test_Linear_Cursor :: struct {
	mem:    gpu.Mem_Ptr,
	offset: u64,
}

@(private = "file")
test_align_up :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 do return value
	return (value + alignment - 1) & ~(alignment - 1)
}

@(private = "file")
test_alloc_ptr :: proc(cursor: ^Test_Linear_Cursor, $T: typeid, loc := #caller_location) -> gpu.Ptr(T) {
	align := max(u64(align_of(T)), 16)
	off := test_align_up(cursor.offset, align)
	cursor.offset = off + u64(size_of(T))
	return gpu.mem_as_ptr(cursor.mem, T, off, loc)
}

@(private = "file")
test_alloc_slice :: proc(cursor: ^Test_Linear_Cursor, $T: typeid, count: u64, loc := #caller_location) -> gpu.Slice(T) {
	align := max(u64(align_of(T)), 16)
	off := test_align_up(cursor.offset, align)
	cursor.offset = off + count * u64(size_of(T))
	return gpu.mem_as_slice(cursor.mem, T, count, off, loc)
}

@(private = "file")
Test_Texture_Cursor :: struct {
	device: ^gpu.Device,
	heap:   gpu.Texture_Heap,
	offset: u64,
}

@(private = "file")
test_place_texture :: proc(
	cursor: ^Test_Texture_Cursor,
	desc: gpu.Texture_Desc,
	loc := #caller_location,
) -> (tex: ^gpu.Texture, err: gpu.Error) {
	sa := gpu.get_texture_size_align(cursor.device, desc, loc) or_return
	off := test_align_up(cursor.offset, max(sa.align, 1))
	tex = gpu.create_texture(cursor.device, desc, cursor.heap, off, loc) or_return
	cursor.offset = off + sa.size
	return tex, nil
}

@(private = "file")
expect_ok :: proc(t: ^testing.T, err: gpu.Error, context_msg: string, loc := #caller_location) -> bool {
	if err == nil do return true
	buf: [512]byte
	msg := gpu.format_error(err, buf[:])
	testing.expect(t, false, fmt.tprintf("%s: %s", context_msg, msg), loc = loc)
	return false
}

@(test)
test_device_caps_and_memory_types :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	if !testing.expect(t, device != nil, "create_device returned nil device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	testing.expect(t, len(caps.device_name) > 0, "device_name should be non-empty")
	testing.expect(t, caps.copy_texture_granularity.x >= 1 && caps.copy_texture_granularity.y >= 1 && caps.copy_texture_granularity.z >= 1, "copy_texture_granularity should be >= {1,1,1}")
	testing.expect(t, caps.max_push_data_size >= size_of(u64), "max_push_data_size should hold a 64-bit GPU address")
	testing.expect(t, caps.max_sampled_descriptors > 0, "max_sampled_descriptors should be > 0")
	testing.expect(t, caps.max_storage_descriptors > 0, "max_storage_descriptors should be > 0")
	testing.expect(t, caps.max_sampler_descriptors > 0, "max_sampler_descriptors should be > 0")
	testing.expect(t, caps.texture_heap_alignment >= 16, "texture_heap_alignment should be at least 16")
	testing.expect(t, caps.texture_compression_bc || caps.texture_compression_astc, "BC or ASTC compression must be supported")

	when WVK_DISABLE_DESCRIPTOR_HEAP {
		testing.expect(t, caps.descriptor_buffer_fallback, "WVK_DISABLE_DESCRIPTOR_HEAP should force VK_EXT_descriptor_buffer fallback")
	}
	when WVK_DISABLE_DEVICE_ADDRESS_COMMANDS {
		testing.expect(t, device.buffer_map != nil, "WVK_DISABLE_DEVICE_ADDRESS_COMMANDS should force Buffer_Address_Map fallback")
	}
	when WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS {
		testing.expect(t, !caps.unified_image_layouts, "WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS should disable unified_image_layouts")
	}
	testing.expect(t, !caps.has_swapchain_maintenance, "headless device should report has_swapchain_maintenance == false")
	when WVK_DISABLE_MULTI_QUEUE {
		testing.expect(t, !caps.has_dedicated_compute_queue, "WVK_DISABLE_MULTI_QUEUE should disable dedicated compute queue")
		testing.expect(t, !caps.has_dedicated_transfer_queue, "WVK_DISABLE_MULTI_QUEUE should disable dedicated transfer queue")
		testing.expect_value(t, caps.copy_texture_granularity, [3]u32{1, 1, 1})
	}
	testing.expect_value(t, gpu.get_supported_present_modes(device), gpu.Present_Modes{})
	testing.expect_value(t, gpu.get_present_mode(device), gpu.Present_Mode.Fifo)

	// Verify Buffer_Address_Map 64-heap cap, overflow error (`Heap_Map_Full`), and slot reuse via public API.
	if device.buffer_map != nil {
		heaps: [64]gpu.Gpu_Heap
		created := 0
		defer for j in 0 ..< created {
			if heaps[j].owner != nil do gpu.destroy_gpu_heap(heaps[j])
		}
		for i in 0 ..< 64 {
			h, h_err := gpu.create_gpu_heap(device, 64, .Cpu_Visible)
			if !expect_ok(t, h_err, "create_gpu_heap (64-slot cap)") do return
			heaps[i] = h
			created = i + 1
		}
		_, full_err := gpu.create_gpu_heap(device, 64, .Cpu_Visible)
		alloc_e, is_alloc_e := full_err.(gpu.Allocation_Error)
		testing.expect(t, is_alloc_e && alloc_e.kind == .Heap_Map_Full, "65th live Gpu_Heap without device_address_commands must return Heap_Map_Full")

		gpu.destroy_gpu_heap(heaps[37])
		heaps[37] = {}
		reused, reuse_err := gpu.create_gpu_heap(device, 64, .Cpu_Visible)
		if !expect_ok(t, reuse_err, "create_gpu_heap (reuse freed slot)") do return
		heaps[37] = reused
	}

	// Verify create_gpu_heap + Mem_Ptr / Ptr(T) / Slice(T) helpers on .Cpu_Visible.
	gpu_heap, heap_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, heap_err, "create_gpu_heap (.Cpu_Visible)") do return
	testing.expect(t, gpu_heap.owner != nil, "gpu_heap.owner should be non-nil")
	testing.expect(t, gpu_heap.range.cpu != nil, "Cpu_Visible heap must have CPU mapping")
	testing.expect(t, gpu_heap.range.ptr != nil, "gpu_heap must have non-nil 64-bit BDA address")
	testing.expect_value(t, gpu_heap.range.size, u64(64 * 1024))
	testing.expect(t, (uintptr(gpu_heap.range.ptr) & 15) == 0, "gpu_heap BDA address should be 16-byte aligned")

	sub := gpu.mem_subrange(gpu_heap.range, 64, 512)
	testing.expect_value(t, sub.size, u64(512))
	testing.expect_value(t, uintptr(sub.ptr) - uintptr(gpu_heap.range.ptr), uintptr(64))
	testing.expect_value(t, uintptr(sub.cpu) - uintptr(gpu_heap.range.cpu), uintptr(64))

	adv := gpu.ptr_advance(sub, 32)
	testing.expect_value(t, adv.size, u64(480))
	testing.expect_value(t, uintptr(adv.ptr) - uintptr(sub.ptr), uintptr(32))

	p_u64 := gpu.mem_as_ptr(adv, u64, 0)
	p_u64.cpu^ = 0xCAFE_BABE_1234_5678
	testing.expect_value(t, p_u64.cpu^, u64(0xCAFE_BABE_1234_5678))
	testing.expect_value(t, p_u64.size, u64(size_of(u64)))
	testing.expect_value(t, p_u64.ptr, adv.ptr)

	s_u32 := gpu.mem_as_slice(adv, u32, 16, 16)
	testing.expect_value(t, gpu.slice_len(s_u32), 16)
	testing.expect_value(t, len(s_u32.cpu), 16)
	for i in 0 ..< 16 {
		s_u32.cpu[i] = u32(i * 10)
	}
	sub_s := gpu.subslice(s_u32, 4, 10)
	testing.expect_value(t, gpu.slice_len(sub_s), 6)
	testing.expect_value(t, len(sub_s.cpu), 6)
	testing.expect_value(t, sub_s.cpu[0], u32(40))
	testing.expect_value(t, sub_s.cpu[5], u32(90))
	testing.expect_value(t, uintptr(sub_s.ptr) - uintptr(s_u32.ptr), uintptr(4 * size_of(u32)))

	tail_s := gpu.subslice(s_u32, 12)
	testing.expect_value(t, gpu.slice_len(tail_s), 4)
	testing.expect_value(t, tail_s.cpu[0], u32(120))

	first_ptr := gpu.slice_to_ptr(sub_s)
	testing.expect_value(t, first_ptr.cpu^, u32(40))
	testing.expect_value(t, first_ptr.ptr, sub_s.ptr)
	testing.expect_value(t, first_ptr.size, u64(size_of(u32)))

	gpu.destroy_gpu_heap(gpu_heap)

	// Re-creating a Gpu_Heap should succeed cleanly after destruction.
	gpu_heap2, heap2_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, heap2_err, "second create_gpu_heap") do return
	defer gpu.destroy_gpu_heap(gpu_heap2)
	testing.expect(t, gpu_heap2.range.ptr != nil, "second gpu_heap should have valid BDA GPU address")

	// Verify .Gpu_Only heap with Slice(T) / subslice / slice_len / slice_to_ptr (cpu == nil).
	gpu_only, gpu_only_err := gpu.create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gpu_only_err, "create_gpu_heap (.Gpu_Only)") do return
	defer gpu.destroy_gpu_heap(gpu_only)
	testing.expect(t, gpu_only.range.cpu == nil, "Gpu_Only heap must have nil cpu pointer")
	testing.expect(t, gpu_only.range.ptr != nil, "Gpu_Only heap must have non-nil GPU address")

	gpu_slice := gpu.mem_as_slice(gpu_only.range, u32, 32, 64)
	testing.expect(t, gpu_slice.cpu == nil, "Gpu_Only Slice(T).cpu must be nil")
	testing.expect_value(t, gpu.slice_len(gpu_slice), 32)
	gpu_sub := gpu.subslice(gpu_slice, 8, 24)
	testing.expect(t, gpu_sub.cpu == nil, "Gpu_Only subslice.cpu must remain nil")
	testing.expect_value(t, gpu.slice_len(gpu_sub), 16)
	testing.expect_value(t, uintptr(gpu_sub.ptr) - uintptr(gpu_slice.ptr), uintptr(8 * size_of(u32)))
	gpu_elem := gpu.slice_to_ptr(gpu_sub)
	testing.expect(t, gpu_elem.cpu == nil, "Gpu_Only slice_to_ptr.cpu must be nil")
	testing.expect_value(t, gpu_elem.ptr, gpu_sub.ptr)
	testing.expect_value(t, gpu_elem.size, u64(size_of(u32)))

	// Verify create_texture_heap + get_texture_size_align + create_texture.
	tex_heap, tex_heap_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, tex_heap_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_desc := gpu.Texture_Desc{
		extent = {32, 32, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	}
	sa, sa_err := gpu.get_texture_size_align(device, tex_desc)
	if !expect_ok(t, sa_err, "get_texture_size_align") do return
	testing.expect(t, sa.size > 0 && sa.align > 0, "texture size and alignment should be > 0")

	tex, tex_err := gpu.create_texture(device, tex_desc, tex_heap, 0)
	if !expect_ok(t, tex_err, "create_texture") do return
	gpu.destroy_texture(tex)

	// Verify unified texture descriptor heap capacity.
	tex_desc_heap, desc_err := gpu.create_texture_descriptor_heap(device, 8)
	if !expect_ok(t, desc_err, "create_texture_descriptor_heap(8)") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)
	testing.expect_value(t, tex_desc_heap.capacity, u32(8))
}

@(test)
test_error_union_and_formatting :: proc(t: ^testing.T) {
	buf: [512]byte
	testing.expect_value(t, gpu.format_error(nil, buf[:]), "")

	// Synthetic formatting checks for Vulkan_Error and runtime.Allocator_Error.
	vk_err_msg := gpu.format_error(gpu.Vulkan_Error{
		result     = .ERROR_OUT_OF_DEVICE_MEMORY,
		operation  = "vkAllocateMemory",
		byte_count = 4 * 1024 * 1024,
		location   = #location(),
	}, buf[:])
	testing.expect(t, strings.contains(vk_err_msg, "vkAllocateMemory"), "Vulkan_Error format should contain operation")
	testing.expect(t, strings.contains(vk_err_msg, "4.00 MiB"), "Vulkan_Error format should contain MiB size")
	testing.expect(t, strings.contains(vk_err_msg, "wvk_test.odin"), "Vulkan_Error format should contain file path")

	alloc_err_msg := gpu.format_error(gpu.Error(runtime.Allocator_Error.Out_Of_Memory), buf[:])
	testing.expect(t, strings.contains(alloc_err_msg, "Out_Of_Memory"), "Allocator_Error format should contain variant")

	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)

	// 1. Zero-sized GPU heap -> Allocation_Error{.Zero_Size}.
	zero_gpu, zero_gpu_err := gpu.create_gpu_heap(device, 0, .Gpu_Only)
	testing.expect(t, zero_gpu.owner == nil, "zero-sized Gpu_Heap must return zero handle")
	alloc_e, is_alloc := zero_gpu_err.(gpu.Allocation_Error)
	testing.expect(t, is_alloc, "expected Allocation_Error for zero-sized Gpu_Heap")
	if is_alloc {
		testing.expect_value(t, alloc_e.kind, gpu.Allocation_Error_Kind.Zero_Size)
		testing.expect(t, strings.has_suffix(alloc_e.location.file_path, "wvk_test.odin"), "error location should point to caller")
		msg := gpu.format_error(zero_gpu_err, buf[:])
		testing.expect(t, strings.contains(msg, "Zero_Size") && strings.contains(msg, "wvk_test.odin"), "formatted Allocation_Error should include kind and file")
	}

	// 2. Zero-sized Texture heap -> Allocation_Error{.Zero_Size}.
	zero_tex, zero_tex_err := gpu.create_texture_heap(device, 0)
	testing.expect(t, zero_tex.owner == nil, "zero-sized Texture_Heap must return zero handle")
	alloc_e2, is_alloc2 := zero_tex_err.(gpu.Allocation_Error)
	testing.expect(t, is_alloc2 && alloc_e2.kind == .Zero_Size, "expected Allocation_Error{.Zero_Size} for zero-sized Texture_Heap")

	// 3. Oversized texture & sampler descriptor heaps -> Unsupported_Error{.Descriptor_Limit_Exceeded}.
	over_tex, over_tex_err := gpu.create_texture_descriptor_heap(device, caps.max_sampled_descriptors + 1)
	testing.expect(t, over_tex == nil, "oversized texture descriptor heap must return nil")
	unsup_tex, is_unsup_tex := over_tex_err.(gpu.Unsupported_Error)
	testing.expect(t, is_unsup_tex && unsup_tex.reason == .Descriptor_Limit_Exceeded, "expected Descriptor_Limit_Exceeded for texture descriptor heap")

	over_smp, over_smp_err := gpu.create_sampler_descriptor_heap(device, caps.max_sampler_descriptors + 1)
	testing.expect(t, over_smp == nil, "oversized sampler descriptor heap must return nil")
	unsup_smp, is_unsup_smp := over_smp_err.(gpu.Unsupported_Error)
	testing.expect(t, is_unsup_smp && unsup_smp.reason == .Descriptor_Limit_Exceeded, "expected Descriptor_Limit_Exceeded for sampler descriptor heap")

	// 4. Incompatible texture placement (out-of-bounds offset on tiny heap) -> Allocation_Error{.Incompatible_Placement}.
	tiny_tex_heap, tiny_err := gpu.create_texture_heap(device, 4096)
	if !expect_ok(t, tiny_err, "create_texture_heap (4 KiB)") do return
	defer gpu.destroy_texture_heap(tiny_tex_heap)

	bad_tex, bad_tex_err := gpu.create_texture(device, {
		extent = {256, 256, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled},
	}, tiny_tex_heap, 0)
	testing.expect(t, bad_tex == nil, "texture exceeding Texture_Heap bounds must fail")
	place_e, is_place := bad_tex_err.(gpu.Allocation_Error)
	testing.expect(t, is_place && place_e.kind == .Incompatible_Placement, "expected Allocation_Error{.Incompatible_Placement}")
	if is_place {
		testing.expect(t, place_e.requested_bytes > 4096, "requested_bytes should reflect image memory requirement")
	}

	// 5. Headless swapchain operations -> Unsupported_Error.
	pm_err := gpu.set_present_mode(device, .Fifo)
	pm_u, is_pm_u := pm_err.(gpu.Unsupported_Error)
	testing.expect(t, is_pm_u && pm_u.reason == .Present_Mode_Unsupported, "headless set_present_mode must return Present_Mode_Unsupported")
	if is_pm_u {
		msg := gpu.format_error(pm_err, buf[:])
		testing.expect(t, strings.contains(msg, "Present_Mode_Unsupported"), "formatted Unsupported_Error should include reason")
	}

	fmt_err := gpu.set_swapchain_format(device, .Bgra8_Srgb, .Srgb)
	fmt_u, is_fmt_u := fmt_err.(gpu.Unsupported_Error)
	testing.expect(t, is_fmt_u && fmt_u.reason == .Surface_Configuration, "headless set_swapchain_format must return Surface_Configuration")
}

@(test)
test_tracking_allocator_caller_location :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	tracked_alloc := mem.tracking_allocator(&track)

	{
		device, err := gpu.create_device({timestamp_query_count = 32}, allocator = tracked_alloc)
		if !expect_ok(t, err, "create_device (tracked)") do return
		defer gpu.destroy_device(device)

		// Verify live allocation carries exact user #caller_location (wvk_test.odin + exact line).
		sem_line := i32(#line + 1)
		sem, sem_err := gpu.create_timeline_semaphore(device)
		if !expect_ok(t, sem_err, "create_timeline_semaphore") do return

		heap_line := i32(#line + 1)
		gpu_heap, heap_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
		if !expect_ok(t, heap_err, "create_gpu_heap") do return

		found_sem_loc := false
		found_heap_loc := false
		for _, entry in track.allocation_map {
			if strings.has_suffix(entry.location.file_path, "wvk_test.odin") {
				if entry.location.line == sem_line do found_sem_loc = true
				if entry.location.line == heap_line do found_heap_loc = true
			}
		}
		testing.expect(t, found_sem_loc, "Tracking_Allocator should attribute Timeline_Semaphore allocation to wvk_test.odin caller line")
		testing.expect(t, found_heap_loc, "Tracking_Allocator should attribute Gpu_Heap allocation to wvk_test.odin caller line")

		tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
		if !expect_ok(t, th_err, "create_texture_heap") do return
		defer gpu.destroy_texture_heap(tex_heap)

		tex, tex_err := gpu.create_texture(device, {
			extent = {16, 16, 1},
			format = .Rgba8_Unorm,
			usage  = {.Color_Attachment, .Sampled},
		}, tex_heap, 0)
		if !expect_ok(t, tex_err, "create_texture") do return
		defer gpu.destroy_texture(tex)

		view, view_err := gpu.create_render_view(tex)
		if !expect_ok(t, view_err, "create_render_view") do return
		defer gpu.destroy_render_view(view)

		tdh, tdh_err := gpu.create_texture_descriptor_heap(device, 8)
		if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
		defer gpu.destroy_texture_descriptor_heap(tdh)

		sdh, sdh_err := gpu.create_sampler_descriptor_heap(device, 4)
		if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
		defer gpu.destroy_sampler_descriptor_heap(sdh)

		if !expect_ok(t, gpu.write_texture_descriptor(tdh, 0, tex, .Sampled), "write_texture_descriptor") do return
		if !expect_ok(t, gpu.write_sampler_descriptor(sdh, 0, {}), "write_sampler_descriptor") do return
		gpu.copy_texture_descriptors(tdh, 0, tdh, 1, 1)
		gpu.copy_sampler_descriptors(sdh, 0, sdh, 1, 1)
		if !expect_ok(t, gpu.write_texture_descriptor(tdh, 1, tex, .Sampled), "overwrite copied tex descriptor") do return
		if !expect_ok(t, gpu.write_sampler_descriptor(sdh, 1, {min_filter = .Nearest}), "overwrite copied smp descriptor") do return

		cpso, cpso_err := gpu.create_compute_pso(device, {
			code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
			entry_point = "computeMain",
		})
		if !expect_ok(t, cpso_err, "create_compute_pso") do return
		defer gpu.destroy_pso(cpso)

		gpso, gpso_err := gpu.create_graphics_pso(device, {
			vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
			fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
			color_targets = {{format = .Rgba8_Unorm}},
		})
		if !expect_ok(t, gpso_err, "create_graphics_pso") do return
		defer gpu.destroy_pso(gpso)

		pool, pool_err := gpu.create_command_pool(device, .Main, allocator = tracked_alloc)
		if !expect_ok(t, pool_err, "create_command_pool") do return
		defer gpu.destroy_command_pool(pool)

		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands") do return
		gpu.initialize_texture(cmd, tex)
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

		pt := gpu.Timeline_Point{semaphore = sem, value = 1}
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
		if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool") do return

		gpu.destroy_gpu_heap(gpu_heap)
		gpu.destroy_timeline_semaphore(sem)
	}

	if len(track.allocation_map) > 0 {
		for _, entry in track.allocation_map {
			fmt.eprintfln("LEAK: %d bytes at %v", entry.size, entry.location)
		}
	}
	if len(track.bad_free_array) > 0 {
		for entry in track.bad_free_array {
			fmt.eprintfln("BAD FREE: %p at %v", entry.memory, entry.location)
		}
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}

@(test)
test_vulkan13_bindless_compute_and_graphics_offscreen :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	compute_pso, cpso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	graphics_pso, gpso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(graphics_pso)

	data_heap, data_err := gpu.create_gpu_heap(device, 1024 * 1024, .Cpu_Visible)
	if !expect_ok(t, data_err, "create_gpu_heap (data)") do return
	defer gpu.destroy_gpu_heap(data_heap)

	readback_heap, rb_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback_heap)

	tex_heap, th_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_desc_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 8)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)

	smp_desc_heap, sdh_err := gpu.create_sampler_descriptor_heap(device, 4)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(smp_desc_heap)

	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	storage_tex, st_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage, .Sampled, .Transfer_Source},
	})
	if !expect_ok(t, st_err, "create storage_tex") do return
	defer gpu.destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer gpu.destroy_texture(sampled_tex)

	color_tex, col_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, col_err, "create color_tex") do return
	defer gpu.destroy_texture(color_tex)

	color_view, view_err := gpu.create_render_view(color_tex)
	if !expect_ok(t, view_err, "create_render_view") do return
	defer gpu.destroy_render_view(color_view)

	// Exercise write and slot overwrite (including .Storage -> .Sampled in the unified namespace).
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 0, storage_tex, .Storage), "write tex 0") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 1, storage_tex, .Storage), "write tex 1") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 2, sampled_tex, .Sampled), "write tex 2") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 3, storage_tex, .Sampled), "write tex 3") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 0, sampled_tex, .Sampled), "overwrite tex 0") do return

	if !expect_ok(t, gpu.write_sampler_descriptor(smp_desc_heap, 0, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
	}), "write smp 0") { return }
	if !expect_ok(t, gpu.write_sampler_descriptor(smp_desc_heap, 2, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
	}), "write smp 2") { return }
	if !expect_ok(t, gpu.write_sampler_descriptor(smp_desc_heap, 0, {min_filter = .Linear, mag_filter = .Linear}), "overwrite smp 0") do return

	// Prepare GPU buffers using Slice(T) and Ptr(T) directly.
	data_cursor := Test_Linear_Cursor{mem = data_heap.range}
	values := test_alloc_slice(&data_cursor, u32, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		values.cpu[i] = u32(i)
	}

	upload_pixels := test_alloc_slice(&data_cursor, [4]u8, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		upload_pixels.cpu[i] = {128, 64, 0, 255}
	}

	fullscreen_verts := [3]Test_Vertex{
		{position = {-1.0, -1.0, 0.0, 1.0}, uv = {0.0, 0.0}},
		{position = { 3.0, -1.0, 0.0, 1.0}, uv = {2.0, 0.0}},
		{position = {-1.0,  3.0, 0.0, 1.0}, uv = {0.0, 2.0}},
	}
	verts := test_alloc_slice(&data_cursor, Test_Vertex, 3)
	copy(verts.cpu, fullscreen_verts[:])

	index_slice := test_alloc_slice(&data_cursor, u16, 3)
	copy(index_slice.cpu, []u16{0, 1, 2})

	compute_root := test_alloc_ptr(&data_cursor, Test_Compute_Root)
	compute_root.cpu^ = {
		values       = values.ptr,
		count        = PIXEL_COUNT,
		storage_slot = 1,
		width        = TEX_W,
		height       = TEX_H,
	}

	gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
	gfx_root.cpu^ = {
		vertices     = verts.ptr,
		sampled_slot = 2,
		storage_slot = 3,
		sampler_slot = 2,
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_values := test_alloc_slice(&rb_cursor, u32, PIXEL_COUNT)

	// Record compute + offscreen graphics render pass + readback on .Main.
	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	gpu.initialize_texture(cmd, storage_tex)
	gpu.initialize_texture(cmd, sampled_tex)
	gpu.initialize_texture(cmd, color_tex)

	gpu.copy_memory_to_texture(cmd, upload_pixels, sampled_tex)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	gpu.set_texture_descriptor_heap(cmd, tex_desc_heap)
	gpu.bind_pso(cmd, compute_pso)
	gpu.dispatch(cmd, compute_root, {1, 1, 1})

	gpu.barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Transfer, .Host}, {.Shader_Read, .Transfer_Read, .Host_Read})
	gpu.copy_memory(cmd, values, rb_values)

	gpu.set_sampler_descriptor_heap(cmd, smp_desc_heap)
	gpu.begin_render_pass(cmd, {
		colors = {{
			render_view = color_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.0, 0.0, 0.0, 1.0},
		}},
	})
	gpu.bind_pso(cmd, graphics_pso)
	gpu.draw_indexed(cmd, gfx_root, index_slice)
	gpu.end_render_pass(cmd)

	gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, color_tex, rb_pixels)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

	point := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = point}, .Main), "submit") do return
	if !expect_ok(t, gpu.wait_timeline(point), "wait_timeline") do return

	// Validate compute buffer results (both direct and via typed copy_memory readback).
	for i in 0 ..< PIXEL_COUNT {
		expected := u32(i) * 2 + 7
		testing.expect_value(t, values.cpu[i], expected)
		testing.expect_value(t, rb_values.cpu[i], expected)
	}

	// Validate rendered pixels: sampled (128, 64, 0) + storage (64, 128, 191) = (192, 192, 191, 255).
	for i in 0 ..< PIXEL_COUNT {
		px := rb_pixels.cpu[i]
		testing.expect(t, px.r >= 190 && px.r <= 194, fmt.tprintf("pixel %d R=%d expected ~192", i, px.r))
		testing.expect(t, px.g >= 190 && px.g <= 194, fmt.tprintf("pixel %d G=%d expected ~192", i, px.g))
		testing.expect(t, px.b >= 189 && px.b <= 193, fmt.tprintf("pixel %d B=%d expected ~191", i, px.b))
		testing.expect_value(t, px.a, u8(255))
	}
}

@(test)
test_spirv_bda_mali_safety :: proc(t: ^testing.T) {
	SPV_MAGIC                               :: u32(0x07230203)
	SPV_OP_CAPABILITY                       :: u16(17)
	SPV_OP_TYPE_POINTER                     :: u16(32)
	SPV_OP_TYPE_FORWARD_POINTER             :: u16(39)
	SPV_OP_PTR_ACCESS_CHAIN                 :: u16(67)
	SPV_OP_DECORATE                         :: u16(71)
	SPV_CAP_INT64                           :: u32(11)
	SPV_CAP_PHYSICAL_STORAGE_BUFFER_ADDRESS :: u32(5347)
	SPV_STORAGE_CLASS_PHYSICAL_STORAGE_BUF  :: u32(5349)
	SPV_DECORATION_ARRAY_STRIDE             :: u32(6)

	shaders := [4][]u32{
		TEST_SHADER_CS_SPV_WORDS,
		TEST_SHADER_VS_SPV_WORDS,
		TEST_SHADER_POINTS_VS_SPV_WORDS,
		TEST_SHADER_FS_SPV_WORDS,
	}
	for pkg_words, shader_idx in shaders {
		heap_spv, buffer_spv, is_pkg, valid := test_unpack_shader_package(slice.to_bytes(pkg_words))
		testing.expect(t, is_pkg && valid && len(heap_spv) > 0 && len(buffer_spv) > 0, "valid dual-backend WVKS shader package")
		if !valid do continue
		testing.expect(t, !test_spirv_uses_descriptor_heap(buffer_spv), "descriptor_buffer variant must not use SPV_EXT_descriptor_heap")
		if shader_idx == 0 || shader_idx == 3 {
			testing.expect(t, test_spirv_uses_descriptor_heap(heap_spv), "compute/fragment heap variant must use SPV_EXT_descriptor_heap")
		}
		variants := [2][]byte{heap_spv, buffer_spv}
		for spv_bytes in variants {
			words := slice.reinterpret([]u32, spv_bytes)
			testing.expect(t, len(words) >= 5 && words[0] == SPV_MAGIC, "valid SPIR-V header")
			psb_cap_count := 0
			int64_cap_count := 0
			psb_ptr_count := 0
			fwd_ptr_count := 0
			ptr_access_chain_count := 0
			ptr_array_stride_count := 0

			pointer_ids: [dynamic]u32
			defer delete(pointer_ids)
			for pos := 5; pos < len(words); {
				w0 := words[pos]
				wc := int(w0 >> 16)
				op := u16(w0 & 0xFFFF)
				testing.expect(t, wc > 0 && pos + wc <= len(words), "valid SPIR-V instruction bounds")
				if wc == 0 || pos + wc > len(words) do break
				if op == SPV_OP_CAPABILITY && wc >= 2 {
					if words[pos + 1] == SPV_CAP_PHYSICAL_STORAGE_BUFFER_ADDRESS do psb_cap_count += 1
					if words[pos + 1] == SPV_CAP_INT64 do int64_cap_count += 1
				} else if op == SPV_OP_TYPE_POINTER && wc >= 4 {
					append(&pointer_ids, words[pos + 1])
					if words[pos + 2] == SPV_STORAGE_CLASS_PHYSICAL_STORAGE_BUF {
						psb_ptr_count += 1
					}
				} else if op == SPV_OP_TYPE_FORWARD_POINTER {
					fwd_ptr_count += 1
				} else if op == SPV_OP_PTR_ACCESS_CHAIN {
					ptr_access_chain_count += 1
				}
				pos += wc
			}

			for pos := 5; pos < len(words); {
				w0 := words[pos]
				wc := int(w0 >> 16)
				op := u16(w0 & 0xFFFF)
				if wc == 0 || pos + wc > len(words) do break
				if op == SPV_OP_DECORATE && wc >= 3 && words[pos + 2] == SPV_DECORATION_ARRAY_STRIDE {
					target := words[pos + 1]
					for pid in pointer_ids {
						if pid == target {
							ptr_array_stride_count += 1
							break
						}
					}
				}
				pos += wc
			}

			testing.expect_value(t, psb_cap_count, 1)
			testing.expect_value(t, int64_cap_count, 1)
			testing.expect(t, psb_ptr_count > 0, "BDA shader should declare PhysicalStorageBuffer pointers")
			testing.expect_value(t, fwd_ptr_count, 0)
			testing.expect_value(t, ptr_access_chain_count, 0)
			testing.expect_value(t, ptr_array_stride_count, 0)
		}
	}
}

@(private = "file")
g_worker_errors: i32

@(private = "file")
record_worker_error :: proc(err: gpu.Error) {
	if err == nil do return
	intrinsics.atomic_add(&g_worker_errors, 1)
	buf: [512]byte
	fmt.eprintfln("[wvk worker error] %s", gpu.format_error(err, buf[:]))
}

@(private = "file")
Descriptor_Worker_Args :: struct {
	tex_heap:     ^gpu.Texture_Descriptor_Heap,
	smp_heap:     ^gpu.Sampler_Descriptor_Heap,
	storage_tex:  ^gpu.Texture,
	sampled_tex:  ^gpu.Texture,
	tex_base:     u32,
	smp_base:     u32,
	write_target: bool,
}

@(private = "file")
descriptor_writer_worker :: proc(args: Descriptor_Worker_Args) {
	for iter in 0 ..< 16 {
		for offset: u32 = 0; offset < 4; offset += 1 {
			tex := args.sampled_tex
			kind := gpu.Texture_Descriptor_Type.Sampled
			if args.write_target && offset == 2 {
				tex = args.storage_tex
				kind = .Storage
			}
			record_worker_error(gpu.write_texture_descriptor(args.tex_heap, args.tex_base + offset, tex, kind))
			record_worker_error(gpu.write_sampler_descriptor(args.smp_heap, args.smp_base + (offset & 1), {
				min_filter = .Nearest if (iter & 1) == 0 else .Linear,
				mag_filter = .Nearest if (iter & 1) == 0 else .Linear,
			}))
		}
	}
}

@(private = "file")
Concurrent_Submit_Args :: struct {
	device:   ^gpu.Device,
	queue:    gpu.Queue,
	timeline: ^gpu.Timeline_Semaphore,
	base_val: u64,
}

@(private = "file")
concurrent_submit_worker :: proc(args: Concurrent_Submit_Args) {
	pool, err := gpu.create_command_pool(args.device, args.queue)
	if err != nil {
		record_worker_error(err)
		return
	}
	defer gpu.destroy_command_pool(pool)

	for iter: u64 = 0; iter < 8; iter += 1 {
		cmd, b_err := gpu.begin_commands(pool)
		if b_err != nil {
			record_worker_error(b_err)
			return
		}
		if e_err := gpu.end_commands(cmd); e_err != nil {
			record_worker_error(e_err)
			return
		}
		pt := gpu.Timeline_Point{semaphore = args.timeline, value = args.base_val + iter}
		if s_err := gpu.submit(args.device, {commands = {cmd}, completion = pt}, args.queue); s_err != nil {
			record_worker_error(s_err)
			return
		}
		if w_err := gpu.wait_timeline(pt); w_err != nil {
			record_worker_error(w_err)
			return
		}
		if r_err := gpu.reset_command_pool(pool); r_err != nil {
			record_worker_error(r_err)
			return
		}
	}
}

@(test)
test_queues_and_cross_queue_timeline :: proc(t: ^testing.T) {
	intrinsics.atomic_store(&g_worker_errors, 0)

	device, err := gpu.create_device({timestamp_query_count = 64})
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	testing.expect(t, len(caps.device_name) > 0, "device_name should be non-empty")
	when WVK_DISABLE_MULTI_QUEUE {
		testing.expect(t, !caps.has_dedicated_compute_queue, "WVK_DISABLE_MULTI_QUEUE must disable dedicated compute queue")
		testing.expect(t, !caps.has_dedicated_transfer_queue, "WVK_DISABLE_MULTI_QUEUE must disable dedicated transfer queue")
		testing.expect_value(t, caps.copy_texture_granularity, [3]u32{1, 1, 1})
	}

	compute_pso, cpso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	staging_heap, sh_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (staging)") do return
	defer gpu.destroy_gpu_heap(staging_heap)

	gpu_heap, gh_err := gpu.create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (gpu_only)") do return
	defer gpu.destroy_gpu_heap(gpu_heap)

	readback_heap, rb_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback_heap)

	tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	storage_tex, st_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage, .Transfer_Source},
	})
	if !expect_ok(t, st_err, "create storage_tex") do return
	defer gpu.destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer gpu.destroy_texture(sampled_tex)

	tex_desc_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 16)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)

	smp_desc_heap, sdh_err := gpu.create_sampler_descriptor_heap(device, 8)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(smp_desc_heap)

	// Verify concurrent writes targeting disjoint slots on the same descriptor heaps.
	t0 := thread.create_and_start_with_poly_data(Descriptor_Worker_Args{
		tex_heap     = tex_desc_heap,
		smp_heap     = smp_desc_heap,
		storage_tex  = storage_tex,
		sampled_tex  = sampled_tex,
		tex_base     = 0,
		smp_base     = 0,
		write_target = true,
	}, descriptor_writer_worker)
	t1 := thread.create_and_start_with_poly_data(Descriptor_Worker_Args{
		tex_heap     = tex_desc_heap,
		smp_heap     = smp_desc_heap,
		storage_tex  = storage_tex,
		sampled_tex  = sampled_tex,
		tex_base     = 8,
		smp_base     = 4,
		write_target = false,
	}, descriptor_writer_worker)
	thread.join_multiple(t0, t1)
	thread.destroy(t0)
	thread.destroy(t1)
	testing.expect_value(t, intrinsics.atomic_load(&g_worker_errors), i32(0))

	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	transfer_pool, tp_err := gpu.create_command_pool(device, .Transfer)
	if !expect_ok(t, tp_err, "create_command_pool (.Transfer)") do return
	defer gpu.destroy_command_pool(transfer_pool)

	compute_pool, cp_err := gpu.create_command_pool(device, .Compute)
	if !expect_ok(t, cp_err, "create_command_pool (.Compute)") do return
	defer gpu.destroy_command_pool(compute_pool)

	staging_cursor := Test_Linear_Cursor{mem = staging_heap.range}
	src_values := test_alloc_slice(&staging_cursor, u32, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		src_values.cpu[i] = u32(i) + 10
	}

	gpu_cursor := Test_Linear_Cursor{mem = gpu_heap.range}
	gpu_values := test_alloc_slice(&gpu_cursor, u32, PIXEL_COUNT)

	compute_root := test_alloc_ptr(&staging_cursor, Test_Compute_Root)
	compute_root.cpu^ = {
		values       = gpu_values.ptr,
		count        = PIXEL_COUNT,
		storage_slot = 2, // Written by worker thread t0.
		width        = TEX_W,
		height       = TEX_H,
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_values := test_alloc_slice(&rb_cursor, u32, PIXEL_COUNT)
	rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)

	// Stage 1 (.Transfer): upload staging -> Gpu_Only buffer and initialize storage_tex.
	cmd_upload, u_err := gpu.begin_commands(transfer_pool)
	if !expect_ok(t, u_err, "begin_commands (upload)") do return
	gpu.initialize_texture(cmd_upload, storage_tex)
	gpu.copy_memory(cmd_upload, src_values, gpu_values)
	if !expect_ok(t, gpu.end_commands(cmd_upload), "end_commands (upload)") do return
	if !expect_ok(t, gpu.submit(device, {
		commands   = {cmd_upload},
		completion = {semaphore = timeline, value = 1},
	}, .Transfer), "submit (.Transfer upload)") { return }

	// Stage 2 (.Compute): wait for upload, run compute shader on Gpu_Only buffer & storage_tex.
	cmd_compute, c_err := gpu.begin_commands(compute_pool)
	if !expect_ok(t, c_err, "begin_commands (compute)") do return
	gpu.set_texture_descriptor_heap(cmd_compute, tex_desc_heap)
	gpu.bind_pso(cmd_compute, compute_pso)
	gpu.dispatch(cmd_compute, compute_root.gpu, {1, 1, 1})
	if !expect_ok(t, gpu.end_commands(cmd_compute), "end_commands (compute)") do return
	if !expect_ok(t, gpu.submit(device, {
		commands   = {cmd_compute},
		waits      = {{semaphore = timeline, value = 1}},
		completion = {semaphore = timeline, value = 2},
	}, .Compute), "submit (.Compute)") { return }

	// Stage 3 (.Transfer): wait for compute, copy both buffer and whole-mip texture to Readback heap.
	cmd_readback, r_err := gpu.begin_commands(transfer_pool)
	if !expect_ok(t, r_err, "begin_commands (readback)") do return
	gpu.copy_memory(cmd_readback, gpu_values, rb_values)
	gpu.copy_texture_to_memory(cmd_readback, storage_tex, rb_pixels.gpu)
	gpu.barrier(cmd_readback, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, gpu.end_commands(cmd_readback), "end_commands (readback)") do return
	if !expect_ok(t, gpu.submit(device, {
		commands   = {cmd_readback},
		waits      = {{semaphore = timeline, value = 2}},
		completion = {semaphore = timeline, value = 3},
	}, .Transfer), "submit (.Transfer readback)") { return }

	if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = 3}), "wait_timeline") do return

	for i in 0 ..< PIXEL_COUNT {
		expected := (u32(i) + 10) * 2 + 7
		testing.expect_value(t, rb_values.cpu[i], expected)
	}
	for i in 0 ..< PIXEL_COUNT {
		px := rb_pixels.cpu[i]
		testing.expect(t, px.r >= 63 && px.r <= 65, fmt.tprintf("pixel %d R=%d expected ~64", i, px.r))
		testing.expect(t, px.g >= 127 && px.g <= 129, fmt.tprintf("pixel %d G=%d expected ~128", i, px.g))
		testing.expect(t, px.b >= 190 && px.b <= 192, fmt.tprintf("pixel %d B=%d expected ~191", i, px.b))
		testing.expect_value(t, px.a, u8(255))
	}

	// Verify concurrent submissions to .Main, .Compute, and .Transfer are safe even when aliased to .Main.
	sem_a, sa_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, sa_err, "create_timeline_semaphore (a)") do return
	defer gpu.destroy_timeline_semaphore(sem_a)
	sem_b, sb_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, sb_err, "create_timeline_semaphore (b)") do return
	defer gpu.destroy_timeline_semaphore(sem_b)

	sub_t0 := thread.create_and_start_with_poly_data(Concurrent_Submit_Args{
		device   = device,
		queue    = .Main,
		timeline = sem_a,
		base_val = 1,
	}, concurrent_submit_worker)
	sub_t1 := thread.create_and_start_with_poly_data(Concurrent_Submit_Args{
		device   = device,
		queue    = .Transfer,
		timeline = sem_b,
		base_val = 1,
	}, concurrent_submit_worker)
	thread.join_multiple(sub_t0, sub_t1)
	thread.destroy(sub_t0)
	thread.destroy(sub_t1)
	testing.expect_value(t, intrinsics.atomic_load(&g_worker_errors), i32(0))
}

@(private = "file")
Heap_Churn_Worker_Args :: struct {
	device: ^gpu.Device,
}

@(private = "file")
heap_churn_worker :: proc(args: Heap_Churn_Worker_Args) {
	for _ in 0 ..< 32 {
		h, err := gpu.create_gpu_heap(args.device, 4096, .Cpu_Visible)
		if err != nil {
			record_worker_error(err)
			continue
		}
		gpu.destroy_gpu_heap(h)
	}
}

@(test)
test_audit_compliance_and_concurrency :: proc(t: ^testing.T) {
	intrinsics.atomic_store(&g_worker_errors, 0)

	device, err := gpu.create_device({timestamp_query_count = 32})
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	compute_pso, cpso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	graphics_pso, gpso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(graphics_pso)

	data_heap, dh_err := gpu.create_gpu_heap(device, 128 * 1024, .Cpu_Visible)
	if !expect_ok(t, dh_err, "create_gpu_heap (data)") do return
	defer gpu.destroy_gpu_heap(data_heap)

	readback_heap, rb_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback_heap)

	tex_heap, th_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	storage_tex, st_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage, .Sampled, .Transfer_Source},
	})
	if !expect_ok(t, st_err, "create storage_tex") do return
	defer gpu.destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer gpu.destroy_texture(sampled_tex)

	color_tex, col_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, col_err, "create color_tex") do return
	defer gpu.destroy_texture(color_tex)

	color_view, view_err := gpu.create_render_view(color_tex)
	if !expect_ok(t, view_err, "create_render_view") do return
	defer gpu.destroy_render_view(color_view)

	// Unified texture descriptor namespace: verify overwrite (.Storage -> .Sampled at slot 0) and distinct slots.
	tex_desc_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 8)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 0, storage_tex, .Storage), "write storage 0") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 0, sampled_tex, .Sampled), "overwrite slot 0 with sampled") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 1, storage_tex, .Storage), "write storage 1") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 2, storage_tex, .Sampled), "write storage sampled 2") do return

	// Anisotropic sampler clamped to device maxSamplerAnisotropy.
	smp_desc_heap, sdh_err := gpu.create_sampler_descriptor_heap(device, 4)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(smp_desc_heap)
	if !expect_ok(t, gpu.write_sampler_descriptor(smp_desc_heap, 0, {
		min_filter  = .Linear,
		mag_filter  = .Linear,
		anisotropic = true,
	}), "write sampler 0") { return }

	data_cursor := Test_Linear_Cursor{mem = data_heap.range}
	values := test_alloc_slice(&data_cursor, u32, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		values.cpu[i] = u32(i)
	}
	upload_pixels := test_alloc_slice(&data_cursor, [4]u8, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		upload_pixels.cpu[i] = {128, 64, 0, 255}
	}
	fullscreen_verts := [3]Test_Vertex{
		{position = {-1.0, -1.0, 0.0, 1.0}, uv = {0.0, 0.0}},
		{position = { 3.0, -1.0, 0.0, 1.0}, uv = {2.0, 0.0}},
		{position = {-1.0,  3.0, 0.0, 1.0}, uv = {0.0, 2.0}},
	}
	verts := test_alloc_slice(&data_cursor, Test_Vertex, 3)
	copy(verts.cpu, fullscreen_verts[:])
	index_slice := test_alloc_slice(&data_cursor, u16, 3)
	copy(index_slice.cpu, []u16{0, 1, 2})

	compute_root := test_alloc_ptr(&data_cursor, Test_Compute_Root)
	compute_root.cpu^ = {
		values       = values.ptr,
		count        = PIXEL_COUNT,
		storage_slot = 1,
		width        = TEX_W,
		height       = TEX_H,
	}
	gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
	gfx_root.cpu^ = {
		vertices     = verts.ptr,
		sampled_slot = 0,
		storage_slot = 2,
		sampler_slot = 0,
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_values := test_alloc_slice(&rb_cursor, u32, PIXEL_COUNT)

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	// Exercise concurrent create/destroy_gpu_heap while recording buffer_map_resolve commands.
	churn_thread := thread.create_and_start_with_poly_data(Heap_Churn_Worker_Args{device = device}, heap_churn_worker)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return
	ts_start, ts_end: u64
	gpu.write_timestamp(cmd, &ts_start)
	gpu.initialize_texture(cmd, storage_tex)
	gpu.initialize_texture(cmd, sampled_tex)
	gpu.initialize_texture(cmd, color_tex)
	gpu.copy_memory_to_texture(cmd, upload_pixels.gpu, sampled_tex)
	gpu.barrier(cmd, {.Host}, {.Host_Write}, {.Dispatch_Indirect, .Compute}, {.Indirect_Read, .Descriptor_Read})
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	gpu.set_texture_descriptor_heap(cmd, tex_desc_heap)
	gpu.set_sampler_descriptor_heap(cmd, smp_desc_heap)
	gpu.bind_pso(cmd, compute_pso)
	gpu.dispatch(cmd, compute_root.gpu, {1, 1, 1})

	gpu.barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Transfer}, {.Shader_Read, .Transfer_Read})
	for _ in 0 ..< 16 {
		gpu.copy_memory(cmd, values, rb_values)
	}

	gpu.begin_render_pass(cmd, {
		colors = {{
			render_view = color_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.0, 0.0, 0.0, 1.0},
		}},
	})
	gpu.bind_pso(cmd, graphics_pso)
	gpu.draw_indexed(cmd, gfx_root.gpu, index_slice)
	gpu.end_render_pass(cmd)

	gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, color_tex, rb_pixels.gpu)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	gpu.write_timestamp(cmd, &ts_end)
	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

	thread.join(churn_thread)
	thread.destroy(churn_thread)
	testing.expect_value(t, intrinsics.atomic_load(&g_worker_errors), i32(0))

	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = {semaphore = timeline, value = 1}}, .Main), "submit") do return
	if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = 1}), "wait_timeline") do return
	if !expect_ok(t, gpu.read_timestamps(pool), "read_timestamps") do return

	for i in 0 ..< PIXEL_COUNT {
		px := rb_pixels.cpu[i]
		testing.expect(t, px.r >= 190 && px.r <= 194, fmt.tprintf("pixel %d R=%d expected ~192", i, px.r))
		testing.expect(t, px.g >= 190 && px.g <= 194, fmt.tprintf("pixel %d G=%d expected ~192", i, px.g))
		testing.expect(t, px.b >= 189 && px.b <= 193, fmt.tprintf("pixel %d B=%d expected ~191", i, px.b))
		testing.expect_value(t, px.a, u8(255))
	}
}

@(test)
test_copy_texture_and_subregion :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	upload_heap, uh_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, uh_err, "create_gpu_heap (upload)") do return
	defer gpu.destroy_gpu_heap(upload_heap)

	readback_heap, rb_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback_heap)

	tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	src_tex, s_err := test_place_texture(&tex_cursor, {
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, s_err, "create src_tex") do return
	defer gpu.destroy_texture(src_tex)

	dst_tex, d_err := test_place_texture(&tex_cursor, {
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, d_err, "create dst_tex") do return
	defer gpu.destroy_texture(dst_tex)

	sub_tex, sub_err := test_place_texture(&tex_cursor, {
		extent = {2, 2, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, sub_err, "create sub_tex") do return
	defer gpu.destroy_texture(sub_tex)

	up_cursor := Test_Linear_Cursor{mem = upload_heap.range}
	src_pixels := test_alloc_slice(&up_cursor, [4]u8, 16)
	for y in 0 ..< 4 {
		for x in 0 ..< 4 {
			src_pixels.cpu[y * 4 + x] = {u8(x * 60), u8(y * 60), u8(100 + y * 4 + x), 255}
		}
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_full := test_alloc_slice(&rb_cursor, [4]u8, 16)
	rb_sub := test_alloc_slice(&rb_cursor, [4]u8, 4)

	// Run texture-to-texture copies on .Transfer queue (valid on both dedicated transfer and .Main fallback).
	pool, pool_err := gpu.create_command_pool(device, .Transfer)
	if !expect_ok(t, pool_err, "create_command_pool (.Transfer)") do return
	defer gpu.destroy_command_pool(pool)

	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	gpu.initialize_texture(cmd, src_tex)
	gpu.initialize_texture(cmd, dst_tex)
	gpu.initialize_texture(cmd, sub_tex)

	gpu.copy_memory_to_texture(cmd, src_pixels, src_tex)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})

	// Full copy src_tex -> dst_tex, plus 2x2 subregion copy from (2, 1) -> sub_tex (0, 0).
	gpu.copy_texture(cmd, src_tex, dst_tex)
	gpu.copy_texture(cmd, src_tex, sub_tex, {
		src_offset = {2, 1, 0},
		extent     = {2, 2, 1},
	})
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})

	gpu.copy_texture_to_memory(cmd, dst_tex, rb_full)
	gpu.copy_texture_to_memory(cmd, sub_tex, rb_sub)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return
	pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Transfer), "submit (.Transfer)") do return
	if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

	for i in 0 ..< 16 {
		testing.expect_value(t, rb_full.cpu[i], src_pixels.cpu[i])
	}
	for sy in 0 ..< 2 {
		for sx in 0 ..< 2 {
			expected := src_pixels.cpu[(1 + sy) * 4 + (2 + sx)]
			testing.expect_value(t, rb_sub.cpu[sy * 2 + sx], expected)
		}
	}
}

@(test)
test_rasterization_options_and_indirect_count :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	when WVK_DISABLE_DRAW_INDIRECT_COUNT {
		testing.expect(t, !caps.draw_indirect_count, "WVK_DISABLE_DRAW_INDIRECT_COUNT should disable draw_indirect_count")
	}
	when WVK_DISABLE_DEPTH_CLAMP {
		testing.expect(t, !caps.depth_clamp, "WVK_DISABLE_DEPTH_CLAMP should disable depth_clamp")
	}
	when WVK_DISABLE_WIREFRAME {
		testing.expect(t, !caps.fill_mode_non_solid, "WVK_DISABLE_WIREFRAME should disable fill_mode_non_solid")
	}

	// 1. Primitive_Topology (.Lines, .Points) — always Vulkan 1.3 core.
	lines_pso, lines_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {topology = .Lines, cull = .None},
	})
	if !expect_ok(t, lines_err, "create_graphics_pso (.Lines)") do return
	gpu.destroy_pso(lines_pso)

	points_pso, points_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_POINTS_VS_SPV_WORDS), entry_point = "pointVertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {topology = .Points, cull = .None},
	})
	if !expect_ok(t, points_err, "create_graphics_pso (.Points)") do return
	gpu.destroy_pso(points_pso)

	// 2. Fill_Mode.Wireframe and depth_clamp: succeed when supported, return Unsupported_Error{.Feature_Unsupported} otherwise.
	wire_pso, wire_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {fill_mode = .Wireframe, cull = .None},
	})
	if caps.fill_mode_non_solid {
		if !expect_ok(t, wire_err, "create_graphics_pso (.Wireframe)") do return
		gpu.destroy_pso(wire_pso)
	} else {
		testing.expect(t, wire_pso == nil, "Wireframe PSO must fail when fill_mode_non_solid == false")
		ue, is_u := wire_err.(gpu.Unsupported_Error)
		testing.expect(t, is_u && ue.reason == .Feature_Unsupported, "expected Unsupported_Error{.Feature_Unsupported} for Wireframe")
	}

	clamp_pso, clamp_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {depth_clamp = true, cull = .None},
	})
	if caps.depth_clamp {
		if !expect_ok(t, clamp_err, "create_graphics_pso (depth_clamp)") do return
		gpu.destroy_pso(clamp_pso)
	} else {
		testing.expect(t, clamp_pso == nil, "depth_clamp PSO must fail when depth_clamp == false")
		ue, is_u := clamp_err.(gpu.Unsupported_Error)
		testing.expect(t, is_u && ue.reason == .Feature_Unsupported, "expected Unsupported_Error{.Feature_Unsupported} for depth_clamp")
	}

	// 3. draw_indirect_count & draw_indexed_indirect_count (non-zero count draws, zero count skips).
	if !caps.draw_indirect_count {
		return
	}

	compute_pso, cpso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	graphics_pso, gpso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(graphics_pso)

	data_heap, dh_err := gpu.create_gpu_heap(device, 256 * 1024, .Cpu_Visible)
	if !expect_ok(t, dh_err, "create_gpu_heap (data)") do return
	defer gpu.destroy_gpu_heap(data_heap)

	rb_heap, rbh_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rbh_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(rb_heap)

	tex_heap, th_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	storage_tex, st_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage, .Sampled},
	})
	if !expect_ok(t, st_err, "create storage_tex") do return
	defer gpu.destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer gpu.destroy_texture(sampled_tex)

	color_non_idx, c0_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c0_err, "create color_non_idx") do return
	defer gpu.destroy_texture(color_non_idx)

	color_idx, c1_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c1_err, "create color_idx") do return
	defer gpu.destroy_texture(color_idx)

	color_zero, c2_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c2_err, "create color_zero") do return
	defer gpu.destroy_texture(color_zero)

	view_non_idx, v0_err := gpu.create_render_view(color_non_idx)
	if !expect_ok(t, v0_err, "create_render_view (non_idx)") do return
	defer gpu.destroy_render_view(view_non_idx)

	view_idx, v1_err := gpu.create_render_view(color_idx)
	if !expect_ok(t, v1_err, "create_render_view (idx)") do return
	defer gpu.destroy_render_view(view_idx)

	view_zero, v2_err := gpu.create_render_view(color_zero)
	if !expect_ok(t, v2_err, "create_render_view (zero)") do return
	defer gpu.destroy_render_view(view_zero)

	tdh, tdh_err := gpu.create_texture_descriptor_heap(device, 4)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tdh)
	if !expect_ok(t, gpu.write_texture_descriptor(tdh, 0, sampled_tex, .Sampled), "write sampled 0") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tdh, 1, storage_tex, .Storage), "write storage 1") do return
	if !expect_ok(t, gpu.write_texture_descriptor(tdh, 2, storage_tex, .Sampled), "write storage sampled 2") do return

	sdh, sdh_err := gpu.create_sampler_descriptor_heap(device, 2)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(sdh)
	if !expect_ok(t, gpu.write_sampler_descriptor(sdh, 0, {min_filter = .Nearest, mag_filter = .Nearest}), "write sampler 0") do return

	data_cursor := Test_Linear_Cursor{mem = data_heap.range}
	values := test_alloc_slice(&data_cursor, u32, PIXEL_COUNT)
	upload_pixels := test_alloc_slice(&data_cursor, [4]u8, PIXEL_COUNT)
	for i in 0 ..< PIXEL_COUNT {
		values.cpu[i] = u32(i)
		upload_pixels.cpu[i] = {128, 64, 0, 255}
	}
	fullscreen_verts := [3]Test_Vertex{
		{position = {-1.0, -1.0, 0.0, 1.0}, uv = {0.0, 0.0}},
		{position = { 3.0, -1.0, 0.0, 1.0}, uv = {2.0, 0.0}},
		{position = {-1.0,  3.0, 0.0, 1.0}, uv = {0.0, 2.0}},
	}
	verts := test_alloc_slice(&data_cursor, Test_Vertex, 3)
	copy(verts.cpu, fullscreen_verts[:])
	index_slice := test_alloc_slice(&data_cursor, u16, 3)
	copy(index_slice.cpu, []u16{0, 1, 2})

	compute_root := test_alloc_ptr(&data_cursor, Test_Compute_Root)
	compute_root.cpu^ = {
		values       = values.ptr,
		count        = PIXEL_COUNT,
		storage_slot = 1,
		width        = TEX_W,
		height       = TEX_H,
	}
	gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
	gfx_root.cpu^ = {
		vertices     = verts.ptr,
		sampled_slot = 0,
		storage_slot = 2,
		sampler_slot = 0,
	}

	draw_cmds := test_alloc_slice(&data_cursor, vk.DrawIndirectCommand, 2)
	draw_cmds.cpu[0] = {vertexCount = 3, instanceCount = 1}
	draw_cmds.cpu[1] = {vertexCount = 3, instanceCount = 1}

	idx_cmds := test_alloc_slice(&data_cursor, vk.DrawIndexedIndirectCommand, 2)
	idx_cmds.cpu[0] = {indexCount = 3, instanceCount = 1}
	idx_cmds.cpu[1] = {indexCount = 3, instanceCount = 1}

	count_one := test_alloc_ptr(&data_cursor, u32)
	count_one.cpu^ = 1
	count_zero := test_alloc_ptr(&data_cursor, u32)
	count_zero.cpu^ = 0

	rb_cursor := Test_Linear_Cursor{mem = rb_heap.range}
	rb_non_idx := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_idx := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_zero := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	gpu.initialize_texture(cmd, storage_tex)
	gpu.initialize_texture(cmd, sampled_tex)
	gpu.initialize_texture(cmd, color_non_idx)
	gpu.initialize_texture(cmd, color_idx)
	gpu.initialize_texture(cmd, color_zero)

	gpu.copy_memory_to_texture(cmd, upload_pixels, sampled_tex)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	gpu.set_texture_descriptor_heap(cmd, tdh)
	gpu.set_sampler_descriptor_heap(cmd, sdh)
	gpu.bind_pso(cmd, compute_pso)
	gpu.dispatch(cmd, compute_root, {1, 1, 1})
	gpu.barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Indirect}, {.Shader_Read, .Indirect_Read})

	// Pass A: non-indexed draw_indirect_count with count = 1.
	gpu.begin_render_pass(cmd, {
		colors = {{render_view = view_non_idx, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	gpu.bind_pso(cmd, graphics_pso)
	gpu.draw_indirect_count(cmd, gfx_root, draw_cmds, count_one, 2)
	gpu.end_render_pass(cmd)

	// Pass B: indexed draw_indexed_indirect_count (Slice overload) with count = 1.
	gpu.begin_render_pass(cmd, {
		colors = {{render_view = view_idx, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	gpu.bind_pso(cmd, graphics_pso)
	gpu.draw_indexed_indirect_count(cmd, gfx_root, index_slice, idx_cmds, count_one, 2)
	gpu.end_render_pass(cmd)

	// Pass C: draw_indexed_indirect_count with count = 0 -> must leave clear color untouched.
	gpu.begin_render_pass(cmd, {
		colors = {{render_view = view_zero, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	gpu.bind_pso(cmd, graphics_pso)
	gpu.draw_indexed_indirect_count(cmd, gfx_root, index_slice, idx_cmds, count_zero, 2)
	gpu.end_render_pass(cmd)

	gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, color_non_idx, rb_non_idx)
	gpu.copy_texture_to_memory(cmd, color_idx, rb_idx)
	gpu.copy_texture_to_memory(cmd, color_zero, rb_zero)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return
	pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

	for i in 0 ..< PIXEL_COUNT {
		p0 := rb_non_idx.cpu[i]
		testing.expect(t, p0.r >= 190 && p0.r <= 194, fmt.tprintf("non_idx pixel %d R=%d expected ~192", i, p0.r))
		testing.expect(t, p0.g >= 190 && p0.g <= 194, fmt.tprintf("non_idx pixel %d G=%d expected ~192", i, p0.g))
		testing.expect(t, p0.b >= 189 && p0.b <= 193, fmt.tprintf("non_idx pixel %d B=%d expected ~191", i, p0.b))
		testing.expect_value(t, p0.a, u8(255))

		p1 := rb_idx.cpu[i]
		testing.expect(t, p1.r >= 190 && p1.r <= 194, fmt.tprintf("idx pixel %d R=%d expected ~192", i, p1.r))
		testing.expect(t, p1.g >= 190 && p1.g <= 194, fmt.tprintf("idx pixel %d G=%d expected ~192", i, p1.g))
		testing.expect(t, p1.b >= 189 && p1.b <= 193, fmt.tprintf("idx pixel %d B=%d expected ~191", i, p1.b))
		testing.expect_value(t, p1.a, u8(255))

		p2 := rb_zero.cpu[i]
		testing.expect_value(t, p2, [4]u8{0, 0, 0, 255})
	}
}

@(private = "file")
Bump_Atomic_Worker_Args :: struct {
	bump:        ^gpu.Bump_Allocator,
	worker_id:   u32,
	alloc_count: int,
	succeeded:   ^i32,
	out_offsets: []uintptr,
}

@(private = "file")
bump_atomic_worker :: proc(args: Bump_Atomic_Worker_Args) {
	base := uintptr(args.bump.range.ptr)
	for i in 0 ..< args.alloc_count {
		s, err := gpu.bump_allocate_atomic(args.bump, u32, 4)
		if err != nil {
			record_worker_error(err)
			return
		}
		for j in 0 ..< 4 {
			s.cpu[j] = args.worker_id * 1000 + u32(i * 4 + j)
		}
		args.out_offsets[i] = uintptr(s.ptr) - base
		intrinsics.atomic_add(args.succeeded, 1)
	}
}

@(test)
test_bump_allocator_typed_and_atomic :: proc(t: ^testing.T) {
	intrinsics.atomic_store(&g_worker_errors, 0)

	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	// 1. Typed single Ptr, Slice, raw Mem_Ptr, alignment, error handling, reset.
	cpu_heap, ch_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
	if !expect_ok(t, ch_err, "create_gpu_heap (.Cpu_Visible)") do return
	defer gpu.destroy_gpu_heap(cpu_heap)

	bump := gpu.Bump_Allocator{range = cpu_heap.range}

	raw_m, raw_err := gpu.bump_allocate(&bump, 20)
	if !expect_ok(t, raw_err, "bump_allocate (bytes)") do return
	testing.expect_value(t, raw_m.size, u64(20))
	testing.expect_value(t, bump.offset, u64(32)) // 16-byte aligned

	p, p_err := gpu.bump_allocate(&bump, Test_Compute_Root)
	if !expect_ok(t, p_err, "bump_allocate (Ptr)") do return
	testing.expect_value(t, uintptr(p.ptr) - uintptr(cpu_heap.range.ptr), uintptr(32))
	testing.expect_value(t, p.size, u64(size_of(Test_Compute_Root)))
	p.cpu^ = {count = 42, width = 8, height = 8}
	testing.expect_value(t, p.cpu.count, u32(42))

	s, s_err := gpu.bump_allocate(&bump, u32, 8)
	if !expect_ok(t, s_err, "bump_allocate (Slice)") do return
	testing.expect_value(t, gpu.slice_len(s), 8)
	testing.expect_value(t, len(s.cpu), 8)
	for i in 0 ..< 8 do s.cpu[i] = u32(i + 1)

	// Zero-size & Out_Of_Space errors must return Allocation_Error without mutating offset.
	saved_offset := bump.offset
	_, z1_err := gpu.bump_allocate(&bump, 0)
	ze1, is_ze1 := z1_err.(gpu.Allocation_Error)
	testing.expect(t, is_ze1 && ze1.kind == .Zero_Size, "bump_allocate(0) must return Allocation_Error{.Zero_Size}")

	_, z2_err := gpu.bump_allocate(&bump, u32, 0)
	ze2, is_ze2 := z2_err.(gpu.Allocation_Error)
	testing.expect(t, is_ze2 && ze2.kind == .Zero_Size, "bump_allocate(u32, 0) must return Allocation_Error{.Zero_Size}")

	_, oom_err := gpu.bump_allocate(&bump, 8192)
	oe, is_oe := oom_err.(gpu.Allocation_Error)
	testing.expect(t, is_oe && oe.kind == .Out_Of_Space, "oversized bump_allocate must return Allocation_Error{.Out_Of_Space}")
	testing.expect_value(t, bump.offset, saved_offset)

	// Reset reclaims entire range.
	gpu.bump_reset(&bump)
	testing.expect_value(t, bump.offset, u64(0))
	full_m, full_err := gpu.bump_allocate(&bump, 4096)
	if !expect_ok(t, full_err, "bump_allocate (full after reset)") do return
	testing.expect_value(t, full_m.size, u64(4096))

	// 2. .Gpu_Only Bump_Allocator (cpu == nil, slice_len works).
	gpu_heap, gh_err := gpu.create_gpu_heap(device, 4096, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (.Gpu_Only)") do return
	defer gpu.destroy_gpu_heap(gpu_heap)

	gpu_bump := gpu.Bump_Allocator{range = gpu_heap.range}
	gs, gs_err := gpu.bump_allocate(&gpu_bump, u32, 16)
	if !expect_ok(t, gs_err, "bump_allocate (.Gpu_Only slice)") do return
	testing.expect(t, gs.cpu == nil, "Gpu_Only bump slice cpu must be nil")
	testing.expect_value(t, gpu.slice_len(gs), 16)

	// 3. Multi-threaded lock-free bump_allocate_atomic: 4 workers x 32 slices of 16 bytes = 2048 bytes.
	gpu.bump_reset(&bump)
	WORKERS :: 4
	PER_WORKER :: 32
	offsets: [WORKERS][PER_WORKER]uintptr
	succeeded: i32 = 0
	threads: [WORKERS]^thread.Thread
	for w in 0 ..< WORKERS {
		threads[w] = thread.create_and_start_with_poly_data(Bump_Atomic_Worker_Args{
			bump        = &bump,
			worker_id   = u32(w),
			alloc_count = PER_WORKER,
			succeeded   = &succeeded,
			out_offsets = offsets[w][:],
		}, bump_atomic_worker)
	}
	for w in 0 ..< WORKERS {
		thread.join(threads[w])
		thread.destroy(threads[w])
	}
	testing.expect_value(t, intrinsics.atomic_load(&g_worker_errors), i32(0))
	testing.expect_value(t, succeeded, i32(WORKERS * PER_WORKER))
	testing.expect_value(t, bump.offset, u64(WORKERS * PER_WORKER * 16))

	// Every returned offset must be unique and 16-byte aligned in [0 .. 2048).
	seen: [WORKERS * PER_WORKER]bool
	for w in 0 ..< WORKERS {
		for i in 0 ..< PER_WORKER {
			off := offsets[w][i]
			testing.expect(t, off % 16 == 0, "atomic bump offset must be 16-byte aligned")
			slot := int(off / 16)
			testing.expect(t, slot >= 0 && slot < len(seen) && !seen[slot], "atomic bump offsets must be disjoint")
			if slot >= 0 && slot < len(seen) do seen[slot] = true
		}
	}
}

@(test)
test_heap_allocator_coalescing_and_gpu_use :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	tracked_alloc := mem.tracking_allocator(&track)

	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	// 1. Coalescing, error reporting, safe free, reset, and Tracking_Allocator caller location.
	small_heap, sh_err := gpu.create_gpu_heap(device, 1024, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (1 KiB)") do return
	defer gpu.destroy_gpu_heap(small_heap)

	{
		init_line := i32(#line + 1)
		halloc, init_err := gpu.heap_allocator_init(small_heap.range, 16, allocator = tracked_alloc)
		if !expect_ok(t, init_err, "heap_allocator_init") do return
		defer gpu.heap_allocator_destroy(&halloc)

		found_loc := false
		for _, entry in track.allocation_map {
			if strings.has_suffix(entry.location.file_path, "wvk_test.odin") && entry.location.line == init_line {
				found_loc = true
				break
			}
		}
		testing.expect(t, found_loc, "Tracking_Allocator should attribute Heap_Allocator metadata to caller line")

		a, a_err := gpu.heap_allocate(&halloc, 256)
		b, b_err := gpu.heap_allocate(&halloc, 512)
		c, c_err := gpu.heap_allocate(&halloc, 256)
		if !expect_ok(t, a_err, "heap_allocate A") do return
		if !expect_ok(t, b_err, "heap_allocate B") do return
		if !expect_ok(t, c_err, "heap_allocate C") do return

		// Heap is now 100% full (256 + 512 + 256 == 1024).
		d, d_err := gpu.heap_allocate(&halloc, 16)
		de, is_de := d_err.(gpu.Allocation_Error)
		testing.expect(t, is_de && de.kind == .Out_Of_Space, "full Heap_Allocator must return Allocation_Error{.Out_Of_Space}")
		testing.expect_value(t, d.token, gpu.HEAP_ALLOCATION_INVALID_TOKEN)

		// Safe no-op free on failed and zero-initialized handles.
		gpu.heap_free(&halloc, &d)
		zero_ptr: gpu.Heap_Ptr(u32)
		gpu.heap_free(&halloc, &zero_ptr)

		// Free A, C, then B -> must coalesce all three into a single 1024-byte free block.
		gpu.heap_free(&halloc, &a)
		gpu.heap_free(&halloc, &a) // idempotent double-free guard
		gpu.heap_free(&halloc, &c)
		gpu.heap_free(&halloc, &b)

		whole, w_err := gpu.heap_allocate(&halloc, 1024)
		if !expect_ok(t, w_err, "heap_allocate (full coalesced 1024 bytes)") do return
		testing.expect_value(t, whole.size, u64(1024))
		gpu.heap_free(&halloc, &whole)

		// Zero-size error checks.
		_, zb_err := gpu.heap_allocate(&halloc, 0)
		zbe, is_zbe := zb_err.(gpu.Allocation_Error)
		testing.expect(t, is_zbe && zbe.kind == .Zero_Size, "heap_allocate(0) must return Allocation_Error{.Zero_Size}")

		_, zs_err := gpu.heap_allocate(&halloc, u32, 0)
		zse, is_zse := zs_err.(gpu.Allocation_Error)
		testing.expect(t, is_zse && zse.kind == .Zero_Size, "heap_allocate(u32, 0) must return Allocation_Error{.Zero_Size}")

		// heap_reset reclaims everything cleanly.
		p1, p1_err := gpu.heap_allocate(&halloc, u64)
		if !expect_ok(t, p1_err, "heap_allocate (u64)") do return
		p1.cpu^ = 0x11223344
		gpu.heap_reset(&halloc)
		p2, p2_err := gpu.heap_allocate(&halloc, 1024)
		if !expect_ok(t, p2_err, "heap_allocate (1024 after reset)") do return
		gpu.heap_free(&halloc, &p2)
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)

	// 2. End-to-end GPU copy using Heap_Slice(u32) on .Cpu_Visible, .Gpu_Only, and .Readback.
	cpu_heap, ch_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, ch_err, "create_gpu_heap (cpu)") do return
	defer gpu.destroy_gpu_heap(cpu_heap)
	gpu_heap, gh_err := gpu.create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (gpu)") do return
	defer gpu.destroy_gpu_heap(gpu_heap)
	rb_heap, rbh_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rbh_err, "create_gpu_heap (rb)") do return
	defer gpu.destroy_gpu_heap(rb_heap)

	cpu_alloc, ca_err := gpu.heap_allocator_init(cpu_heap.range, 32)
	if !expect_ok(t, ca_err, "heap_allocator_init (cpu)") do return
	defer gpu.heap_allocator_destroy(&cpu_alloc)
	gpu_alloc, ga_err := gpu.heap_allocator_init(gpu_heap.range, 32)
	if !expect_ok(t, ga_err, "heap_allocator_init (gpu)") do return
	defer gpu.heap_allocator_destroy(&gpu_alloc)
	rb_alloc, ra_err := gpu.heap_allocator_init(rb_heap.range, 32)
	if !expect_ok(t, ra_err, "heap_allocator_init (rb)") do return
	defer gpu.heap_allocator_destroy(&rb_alloc)

	src, src_err := gpu.heap_allocate(&cpu_alloc, u32, 32)
	if !expect_ok(t, src_err, "heap_allocate (src)") do return
	defer gpu.heap_free(&cpu_alloc, &src)

	mid, mid_err := gpu.heap_allocate(&gpu_alloc, u32, 32)
	if !expect_ok(t, mid_err, "heap_allocate (mid)") do return
	defer gpu.heap_free(&gpu_alloc, &mid)
	testing.expect(t, mid.cpu == nil, "Gpu_Only Heap_Slice cpu must be nil")
	testing.expect_value(t, gpu.slice_len(mid.data), 32)

	dst, dst_err := gpu.heap_allocate(&rb_alloc, u32, 32)
	if !expect_ok(t, dst_err, "heap_allocate (dst)") do return
	defer gpu.heap_free(&rb_alloc, &dst)

	for i in 0 ..< 32 do src.cpu[i] = u32(i * 3 + 5)

	pool, pool_err := gpu.create_command_pool(device, .Transfer)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return
	gpu.copy_memory(cmd, src.data, mid.data)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_memory(cmd, mid.data, dst.data)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

	pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Transfer), "submit") do return
	if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

	for i in 0 ..< 32 {
		testing.expect_value(t, dst.cpu[i], u32(i * 3 + 5))
	}
}

@(test)
test_texture_allocator_and_tracking :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	tracked_alloc := mem.tracking_allocator(&track)

	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)

	// 1. Reject a Texture_Heap smaller than texture_heap_alignment with Incompatible_Placement.
	if caps.texture_heap_alignment > 16 {
		tiny_heap, th_err := gpu.create_texture_heap(device, 16)
		if !expect_ok(t, th_err, "create_texture_heap (16 B)") do return
		defer gpu.destroy_texture_heap(tiny_heap)

		_, bad_init_err := gpu.texture_allocator_init(device, tiny_heap, 4)
		ae, is_ae := bad_init_err.(gpu.Allocation_Error)
		testing.expect(t, is_ae && ae.kind == .Incompatible_Placement, "tiny Texture_Heap should return Allocation_Error{.Incompatible_Placement}")
	}

	// 2. Slot exhaustion, free, reuse, Tracking_Allocator caller location, and GPU copy round-trip.
	tex_heap, tex_heap_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, tex_heap_err, "create_texture_heap (8 MiB)") do return
	defer gpu.destroy_texture_heap(tex_heap)

	{
		init_line := i32(#line + 1)
		tex_alloc, ta_err := gpu.texture_allocator_init(device, tex_heap, 2, allocator = tracked_alloc)
		if !expect_ok(t, ta_err, "texture_allocator_init") do return
		defer gpu.texture_allocator_destroy(&tex_alloc)

		found_loc := false
		for _, entry in track.allocation_map {
			if strings.has_suffix(entry.location.file_path, "wvk_test.odin") && entry.location.line == init_line {
				found_loc = true
				break
			}
		}
		testing.expect(t, found_loc, "Tracking_Allocator should attribute Texture_Allocator metadata to caller line")

		desc := gpu.Texture_Desc{
			extent = {4, 4, 1},
			format = .Rgba8_Unorm,
			usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
		}
		t0, t0_err := gpu.texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t0_err, "texture_allocate (0)") do return
		defer gpu.texture_free(&tex_alloc, &t0)

		t1, t1_err := gpu.texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t1_err, "texture_allocate (1)") do return
		defer gpu.texture_free(&tex_alloc, &t1)

		// 3rd live texture exceeds max_textures == 2 -> Allocation_Error{.Out_Of_Space}.
		t2, t2_err := gpu.texture_allocate(&tex_alloc, desc)
		ae2, is_ae2 := t2_err.(gpu.Allocation_Error)
		testing.expect(t, is_ae2 && ae2.kind == .Out_Of_Space && t2.texture == nil, "exceeding max_textures must return Allocation_Error{.Out_Of_Space}")
		gpu.texture_free(&tex_alloc, &t2) // safe no-op

		// Free t1 and reallocate -> must succeed cleanly.
		gpu.texture_free(&tex_alloc, &t1)
		gpu.texture_free(&tex_alloc, &t1) // idempotent double-free guard
		t1, t1_err = gpu.texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t1_err, "texture_allocate (reused slot)") do return

		// Quick GPU upload -> copy_texture -> readback proving placed textures are valid and disjoint.
		up_heap, uh_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
		if !expect_ok(t, uh_err, "create_gpu_heap (up)") do return
		defer gpu.destroy_gpu_heap(up_heap)
		rb_heap, rbh_err := gpu.create_gpu_heap(device, 4096, .Readback)
		if !expect_ok(t, rbh_err, "create_gpu_heap (rb)") do return
		defer gpu.destroy_gpu_heap(rb_heap)

		up_bump := gpu.Bump_Allocator{range = up_heap.range}
		src_px, sp_err := gpu.bump_allocate(&up_bump, [4]u8, 16)
		if !expect_ok(t, sp_err, "bump_allocate (src_px)") do return
		for i in 0 ..< 16 do src_px.cpu[i] = {u8(i * 15), 80, 200, 255}

		rb_bump := gpu.Bump_Allocator{range = rb_heap.range}
		dst_px, dp_err := gpu.bump_allocate(&rb_bump, [4]u8, 16)
		if !expect_ok(t, dp_err, "bump_allocate (dst_px)") do return

		pool, pool_err := gpu.create_command_pool(device, .Main)
		if !expect_ok(t, pool_err, "create_command_pool") do return
		defer gpu.destroy_command_pool(pool)
		timeline, tl_err := gpu.create_timeline_semaphore(device)
		if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
		defer gpu.destroy_timeline_semaphore(timeline)

		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands") do return
		gpu.initialize_texture(cmd, t0.texture)
		gpu.initialize_texture(cmd, t1.texture)
		gpu.copy_memory_to_texture(cmd, src_px, t0.texture)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
		gpu.copy_texture(cmd, t0.texture, t1.texture)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
		gpu.copy_texture_to_memory(cmd, t1.texture, dst_px)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

		pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
		if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

		for i in 0 ..< 16 {
			testing.expect_value(t, dst_px.cpu[i], src_px.cpu[i])
		}
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}

@(test)
test_barrier_batching_and_texture_aliasing :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	// Place two textures at the EXACT same offset (0) in one Texture_Heap to exercise aliased reinitialization.
	desc_a := gpu.Texture_Desc{
		extent = {8, 8, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
	}
	desc_b := gpu.Texture_Desc{
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
	}
	tex_a, ta_err := gpu.create_texture(device, desc_a, tex_heap, 0)
	if !expect_ok(t, ta_err, "create_texture (alias A)") do return
	defer gpu.destroy_texture(tex_a)

	tex_b, tb_err := gpu.create_texture(device, desc_b, tex_heap, 0)
	if !expect_ok(t, tb_err, "create_texture (alias B)") do return
	defer gpu.destroy_texture(tex_b)

	staging, sh_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (staging)") do return
	defer gpu.destroy_gpu_heap(staging)

	readback, rh_err := gpu.create_gpu_heap(device, 4096, .Readback)
	if !expect_ok(t, rh_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback)

	up_bump := gpu.Bump_Allocator{range = staging.range}
	src_a, sa_err := gpu.bump_allocate(&up_bump, [4]u8, 64)
	if !expect_ok(t, sa_err, "bump_allocate (src_a)") do return
	src_b, sb_err := gpu.bump_allocate(&up_bump, [4]u8, 16)
	if !expect_ok(t, sb_err, "bump_allocate (src_b)") do return
	for i in 0 ..< 64 do src_a.cpu[i] = {10, 20, 30, 255}
	for i in 0 ..< 16 do src_b.cpu[i] = {200, 150, 90, 255}

	rb_bump := gpu.Bump_Allocator{range = readback.range}
	dst_a, da_err := gpu.bump_allocate(&rb_bump, [4]u8, 64)
	if !expect_ok(t, da_err, "bump_allocate (dst_a)") do return
	dst_b, db_err := gpu.bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, db_err, "bump_allocate (dst_b)") do return

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	// 1. Initialize alias A, upload, test consecutive batched barriers before readback.
	gpu.initialize_texture(cmd, tex_a)
	gpu.copy_memory_to_texture(cmd, src_a, tex_a)
	// Consecutive barrier() calls must merge into one VkMemoryBarrier2 before copy_texture_to_memory.
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute}, {.Shader_Read})
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	testing.expect(t, cmd.pending_barrier.sType == .MEMORY_BARRIER_2, "barriers should remain batched until an action command")
	gpu.copy_texture_to_memory(cmd, tex_a, dst_a)
	testing.expect(t, cmd.pending_barrier.sType == nil, "copy_texture_to_memory must flush pending barriers")

	// 2. Synchronize prior reads/writes of alias A, then reinitialize aliased memory as tex_b.
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Read, .Transfer_Write}, {.All_Commands}, {.Transfer_Write})
	gpu.initialize_texture(cmd, tex_b)
	testing.expect(t, cmd.pending_barrier.sType == nil, "initialize_texture must flush pending barriers before metadata init")
	gpu.copy_memory_to_texture(cmd, src_b, tex_b)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, tex_b, dst_b)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return
	testing.expect(t, cmd.pending_barrier.sType == nil, "end_commands must flush trailing barriers")

	pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

	for i in 0 ..< 64 {
		testing.expect_value(t, dst_a.cpu[i], [4]u8{10, 20, 30, 255})
	}
	for i in 0 ..< 16 {
		testing.expect_value(t, dst_b.cpu[i], [4]u8{200, 150, 90, 255})
	}
}

@(test)
test_srgb_views_and_render_view_format :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	usage := gpu.Texture_Usage{.Sampled, .Color_Attachment, .Transfer_Source}
	if gpu.supports_texture_format(device, .Rgba8_Unorm, usage + {.Storage}) {
		// Combining .Storage + .Color_Attachment with an sRGB render view requires VkImageViewUsageCreateInfo.
		usage += {.Storage}
	}

	tex, tex_err := gpu.create_texture(device, {
		extent     = {4, 4, 1},
		format     = .Rgba8_Unorm,
		srgb_views = true,
		usage      = usage,
	}, tex_heap, 0)
	if !expect_ok(t, tex_err, "create_texture (srgb_views)") do return
	defer gpu.destroy_texture(tex)

	srgb_view, sv_err := gpu.create_render_view(tex, {format = .Rgba8_Srgb})
	if !expect_ok(t, sv_err, "create_render_view (.Rgba8_Srgb)") do return
	defer gpu.destroy_render_view(srgb_view)

	unorm_view, uv_err := gpu.create_render_view(tex)
	if !expect_ok(t, uv_err, "create_render_view (default .Rgba8_Unorm)") do return
	defer gpu.destroy_render_view(unorm_view)

	readback, rh_err := gpu.create_gpu_heap(device, 4096, .Readback)
	if !expect_ok(t, rh_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback)

	rb_bump := gpu.Bump_Allocator{range = readback.range}
	srgb_px, sp_err := gpu.bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, sp_err, "bump_allocate (srgb_px)") do return
	unorm_px, up_err := gpu.bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, up_err, "bump_allocate (unorm_px)") do return

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	gpu.initialize_texture(cmd, tex)

	// Pass 1: clear linear {0.5, 0.25, 0.0, 1.0} through sRGB view -> GPU encodes sRGB (~188, ~137, 0, 255).
	gpu.begin_render_pass(cmd, {
		colors = {{
			render_view = srgb_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.5, 0.25, 0.0, 1.0},
		}},
	})
	gpu.end_render_pass(cmd)
	gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, tex, srgb_px)

	// Pass 2: clear linear {0.5, 0.25, 0.0, 1.0} through UNORM view -> raw bytes (~128, ~64, 0, 255).
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Read}, {.Color_Output}, {.Color_Write})
	gpu.begin_render_pass(cmd, {
		colors = {{
			render_view = unorm_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.5, 0.25, 0.0, 1.0},
		}},
	})
	gpu.end_render_pass(cmd)
	gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	gpu.copy_texture_to_memory(cmd, tex, unorm_px)
	gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

	pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

	// Expected sRGB encoding of (0.5, 0.25, 0.0, 1.0) is (~188, ~137, 0, 255).
	for px in srgb_px.cpu {
		testing.expect(t, abs(int(px.r) - 188) <= 2, fmt.tprintf("expected sRGB R ~188, got %d", px.r))
		testing.expect(t, abs(int(px.g) - 137) <= 2, fmt.tprintf("expected sRGB G ~137, got %d", px.g))
		testing.expect_value(t, px.b, u8(0))
		testing.expect_value(t, px.a, u8(255))
	}
	// Expected UNORM encoding of (0.5, 0.25, 0.0, 1.0) is (~128, ~64, 0, 255).
	for px in unorm_px.cpu {
		testing.expect(t, abs(int(px.r) - 128) <= 1, fmt.tprintf("expected UNORM R ~128, got %d", px.r))
		testing.expect(t, abs(int(px.g) - 64) <= 1, fmt.tprintf("expected UNORM G ~64, got %d", px.g))
		testing.expect_value(t, px.b, u8(0))
		testing.expect_value(t, px.a, u8(255))
	}
}

@(test)
test_delete_queue_lifecycle_and_deferred_free :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	desc := gpu.Texture_Desc{
		extent = {32, 32, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Color_Attachment, .Transfer_Destination},
	}
	sa, sa_err := gpu.get_texture_size_align(device, desc)
	if !expect_ok(t, sa_err, "get_texture_size_align") do return
	elem_size := gpu.get_device_caps(device).texture_heap_alignment
	heap_size := ((sa.size + elem_size - 1) / elem_size) * elem_size

	tex_heap, th_err := gpu.create_texture_heap(device, heap_size)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_alloc, ta_err := gpu.texture_allocator_init(device, tex_heap, 1)
	if !expect_ok(t, ta_err, "texture_allocator_init") do return
	defer gpu.texture_allocator_destroy(&tex_alloc)

	placed, pl_err := gpu.texture_allocate(&tex_alloc, desc)
	if !expect_ok(t, pl_err, "texture_allocate") do return
	view, rv_err := gpu.create_render_view(placed.texture)
	if !expect_ok(t, rv_err, "create_render_view") do return

	tmp_heap, tmp_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
	if !expect_ok(t, tmp_err, "create_gpu_heap (tmp)") do return

	sub_backing, sb_err := gpu.create_gpu_heap(device, 1024, .Cpu_Visible)
	if !expect_ok(t, sb_err, "create_gpu_heap (sub)") do return
	defer gpu.destroy_gpu_heap(sub_backing)
	heap_alloc, ha_err := gpu.heap_allocator_init(sub_backing.range, 8)
	if !expect_ok(t, ha_err, "heap_allocator_init") do return
	defer gpu.heap_allocator_destroy(&heap_alloc)

	h_mem, hm_err := gpu.heap_allocate(&heap_alloc, 256)
	if !expect_ok(t, hm_err, "heap_allocate (bytes)") do return
	h_ptr, hp_err := gpu.heap_allocate(&heap_alloc, [4]u32)
	if !expect_ok(t, hp_err, "heap_allocate (ptr)") do return
	h_slice, hs_err := gpu.heap_allocate(&heap_alloc, u32, 64)
	if !expect_ok(t, hs_err, "heap_allocate (slice)") do return

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	cmd, cmd_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return
	gpu.initialize_texture(cmd, placed.texture)

	dq, dq_err := gpu.delete_queue_init(timeline, 8)
	if !expect_ok(t, dq_err, "delete_queue_init") do return
	defer gpu.delete_queue_destroy(&dq)

	Deferred_Count :: struct {
		counter:   ^u32,
		increment: u32,
	}
	callback_count: u32 = 0

	// Enqueue render view before texture so destruction order is valid when collected.
	gpu.delete_queue_defer(&dq, 1, view)
	gpu.delete_queue_defer(&dq, 1, &tex_alloc, &placed)
	testing.expect(t, placed.texture == nil, "defer placed texture must zero caller handle immediately")
	gpu.delete_queue_defer(&dq, 1, &tmp_heap)
	testing.expect(t, tmp_heap.owner == nil, "defer gpu heap must zero caller handle immediately")
	gpu.delete_queue_defer(&dq, 1, &heap_alloc, &h_mem)
	gpu.delete_queue_defer(&dq, 1, &heap_alloc, &h_ptr)
	gpu.delete_queue_defer(&dq, 1, &heap_alloc, &h_slice)
	gpu.delete_queue_defer(&dq, max(u64), Deferred_Count{counter = &callback_count, increment = 1}, proc(d: ^Deferred_Count) {
		d.counter^ += d.increment
	})
	testing.expect_value(t, gpu.delete_queue_pending_count(&dq), u32(7))

	// Before GPU submits value 1, tick() must not release anything.
	if !expect_ok(t, gpu.delete_queue_tick(&dq), "delete_queue_tick (before submit)") do return
	_, exhaust_err := gpu.texture_allocate(&tex_alloc, desc)
	testing.expect(t, exhaust_err != nil, "texture_allocator must still be full before retirement")

	if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return
	if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = {semaphore = timeline, value = 1}}, .Main), "submit 1") do return
	if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = 1}), "wait_timeline 1") do return
	if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool 1") do return

	// Even after GPU completes, resources stay held until tick() runs.
	_, still_full_err := gpu.texture_allocate(&tex_alloc, desc)
	testing.expect(t, still_full_err != nil, "deferred texture stays allocated until delete_queue_tick")

	if !expect_ok(t, gpu.delete_queue_tick(&dq), "delete_queue_tick (after 1)") do return
	testing.expect_value(t, gpu.delete_queue_pending_count(&dq), u32(1))
	testing.expect_value(t, callback_count, u32(0))

	// All 6 value-1 items were freed: both Texture_Allocator and Heap_Allocator have full space again.
	reallocated, ra_err := gpu.texture_allocate(&tex_alloc, desc)
	if !expect_ok(t, ra_err, "texture_allocate (after tick)") do return
	full_mem, fm_err := gpu.heap_allocate(&heap_alloc, 1024)
	if !expect_ok(t, fm_err, "heap_allocate (full after tick)") do return
	gpu.heap_free(&heap_alloc, &full_mem)

	cmd2, cmd2_err := gpu.begin_commands(pool)
	if !expect_ok(t, cmd2_err, "begin_commands 2") do return
	gpu.initialize_texture(cmd2, reallocated.texture)
	if !expect_ok(t, gpu.end_commands(cmd2), "end_commands 2") do return
	if !expect_ok(t, gpu.submit(device, {commands = {cmd2}, completion = {semaphore = timeline, value = 2}}, .Main), "submit 2") do return
	if !expect_ok(t, gpu.wait_idle(device), "wait_idle") do return
	if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool 2") do return

	// drain() runs the max(u64) callback immediately after wait_idle.
	gpu.delete_queue_drain(&dq)
	testing.expect_value(t, gpu.delete_queue_pending_count(&dq), u32(0))
	testing.expect_value(t, callback_count, u32(1))

	// Reuse queue after drain with typed + raw callbacks at already-completed value 2.
	gpu.delete_queue_defer(&dq, 2, Deferred_Count{counter = &callback_count, increment = 1}, proc(d: ^Deferred_Count) {
		d.counter^ += d.increment
	})
	gpu.delete_queue_defer(&dq, 2, rawptr(&callback_count), proc(raw: rawptr) {
		(^u32)(raw)^ += 1
	})
	if !expect_ok(t, gpu.delete_queue_tick(&dq), "delete_queue_tick (after reuse)") do return
	testing.expect_value(t, callback_count, u32(3))
	testing.expect_value(t, gpu.delete_queue_pending_count(&dq), u32(0))

	gpu.texture_free(&tex_alloc, &reallocated)
}

@(test)
test_upload_queue_buffers_textures_and_tiling :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	BUFFER_BYTES   :: 20 * 1024
	READBACK_BYTES :: 128 * 1024
	GUARD_BYTES    :: 32
	TEX_COUNT      :: 6

	Texture_Case :: struct {
		texture: u32,
		mip:     u32,
		face:    u32,
		bytes:   u32,
		offset:  u64,
	}

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)
	completion := gpu.Timeline_Point{semaphore = timeline}

	gpu_buf, gb_err := gpu.create_gpu_heap(device, BUFFER_BYTES, .Gpu_Only)
	if !expect_ok(t, gb_err, "create_gpu_heap (gpu_only)") do return
	defer gpu.destroy_gpu_heap(gpu_buf)

	readback, rb_err := gpu.create_gpu_heap(device, READBACK_BYTES, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback)

	caps := gpu.get_device_caps(device)
	bc_format: gpu.Format = .Bc6h_Ufloat if caps.texture_compression_bc else .Rgba8_Unorm
	descriptions := [TEX_COUNT]gpu.Texture_Desc{
		{type = .Three_D,     extent = {37, 23, 11}, format = .R8_Unorm,   usage = {.Transfer_Source, .Transfer_Destination}},
		{type = .Two_D_Array, extent = {519, 7, 1},  layer_count = 5, format = .R8_Unorm, usage = {.Transfer_Source, .Transfer_Destination}},
		{type = .Two_D,       extent = {137, 9, 1},  mip_levels = 8, format = bc_format, usage = {.Transfer_Source, .Transfer_Destination}},
		{type = .Cube,        extent = {9, 9, 1},    mip_levels = 4, layer_count = 6, format = bc_format, usage = {.Transfer_Source, .Transfer_Destination}},
		{type = .Two_D,       extent = {7, 5, 1},    format = .Rgba8_Unorm, usage = {.Color_Attachment, .Transfer_Source, .Transfer_Destination}},
		{type = .Two_D,       extent = {7, 5, 1},    format = .D32_Float,   usage = {.Depth_Stencil_Attachment, .Transfer_Source, .Transfer_Destination}},
	}

	heap_bytes: u64 = 0
	offsets: [TEX_COUNT]u64
	for i in 0 ..< TEX_COUNT {
		if !gpu.supports_texture_format(device, descriptions[i].format, descriptions[i].usage) {
			return
		}
		sa, sa_err := gpu.get_texture_size_align(device, descriptions[i])
		if !expect_ok(t, sa_err, "get_texture_size_align") do return
		offsets[i] = test_align_up(heap_bytes, max(sa.align, 1))
		heap_bytes = offsets[i] + sa.size
	}

	tex_heap, th_err := gpu.create_texture_heap(device, heap_bytes)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	textures: [TEX_COUNT]^gpu.Texture
	defer for tex in textures do gpu.destroy_texture(tex)

	init_cmd, ic_err := gpu.begin_commands(pool)
	if !expect_ok(t, ic_err, "begin_commands (init)") do return
	for i in 0 ..< TEX_COUNT {
		tex, tex_err := gpu.create_texture(device, descriptions[i], tex_heap, offsets[i])
		if !expect_ok(t, tex_err, "create_texture") do return
		textures[i] = tex
		gpu.initialize_texture(init_cmd, tex)
	}
	if !expect_ok(t, gpu.end_commands(init_cmd), "end_commands (init)") do return
	completion.value += 1
	if !expect_ok(t, gpu.submit(device, {commands = {init_cmd}, completion = completion}, .Main), "submit (init)") do return
	if !expect_ok(t, gpu.wait_timeline(completion), "wait_timeline (init)") do return
	if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool (init)") do return

	color_view, cv_err := gpu.create_render_view(textures[4])
	if !expect_ok(t, cv_err, "create_render_view (color)") do return
	defer gpu.destroy_render_view(color_view)
	depth_view, dv_err := gpu.create_render_view(textures[5])
	if !expect_ok(t, dv_err, "create_render_view (depth)") do return
	defer gpu.destroy_render_view(depth_view)

	expected := make([]u8, READBACK_BYTES)
	defer delete(expected)
	mem.set(raw_data(expected), 0xa5, READBACK_BYTES)

	cases: [64]Texture_Case
	case_count: u32 = 0
	output: u64 = BUFFER_BYTES + GUARD_BYTES * 2
	for i: u32 = 0; i < TEX_COUNT; i += 1 {
		d := descriptions[i]
		info := gpu.get_texture_format_info(d.format)
		faces: u32 = 6 if d.type == .Cube else 1
		mips: u32 = max(d.mip_levels, 1)
		for face: u32 = 0; face < faces; face += 1 {
			for mip: u32 = 0; mip < mips; mip += 1 {
				w := max(d.extent.x >> mip, 1)
				h := max(d.extent.y >> mip, 1)
				dp := max(d.extent.z >> mip, 1)
				bytes := ((w + info.block_extent.x - 1) / info.block_extent.x) *
					((h + info.block_extent.y - 1) / info.block_extent.y) *
					info.bytes_per_block * dp
				if d.type == .Two_D_Array do bytes *= d.layer_count
				output = test_align_up(output, 16)
				cases[case_count] = {texture = i, mip = mip, face = face, bytes = bytes, offset = output}
				case_count += 1
				for b: u32 = 0; b < bytes; b += 1 {
					expected[output + u64(b)] = u8(b * 37 + (b >> 7) * 19 + i * 23 + face * 53 + mip * 11)
				}
				if i == 5 {
					for px: u32 = 0; px < bytes / size_of(f32); px += 1 {
						val := f32(px + 1) / 64.0
						mem.copy(&expected[output + u64(px * size_of(f32))], &val, size_of(f32))
					}
				}
				output += u64(bytes) + GUARD_BYTES
			}
		}
	}
	testing.expect(t, output < READBACK_BYTES, "expected layout fits inside readback buffer")

	verify_readback :: proc(
		t: ^testing.T,
		device: ^gpu.Device,
		pool: ^gpu.Command_Pool,
		completion: ^gpu.Timeline_Point,
		ring: ^gpu.Upload_Queue,
		gpu_buf: gpu.Gpu_Heap,
		readback: gpu.Gpu_Heap,
		textures: []^gpu.Texture,
		cases: []Texture_Case,
		expected: []u8,
		label: string,
	) -> bool {
		uploaded, fl_err := gpu.upload_queue_flush(ring)
		if !expect_ok(t, fl_err, "upload_queue_flush") do return false
		if !expect_ok(t, gpu.upload_queue_wait(ring), "upload_queue_wait") do return false

		mem.set(readback.range.cpu, 0xa5, READBACK_BYTES)
		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands (readback)") do return false
		gpu.copy_memory_raw(cmd, gpu_buf.range.gpu, {
			ptr  = rawptr(uintptr(readback.range.gpu.ptr) + GUARD_BYTES),
			size = BUFFER_BYTES,
		}, BUFFER_BYTES)
		for item in cases {
			gpu.copy_texture_to_memory(cmd, textures[item.texture], {
				ptr  = rawptr(uintptr(readback.range.gpu.ptr) + uintptr(item.offset)),
				size = u64(item.bytes),
			}, {
				mip_level   = item.mip,
				base_slice  = item.face,
				slice_count = 1 if item.texture == 3 else 0,
			})
		}
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands (readback)") do return false

		completion.value += 1
		waits := [1]gpu.Timeline_Point{uploaded}
		wait_slice := waits[:] if uploaded.semaphore != nil else nil
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, waits = wait_slice, completion = completion^}, .Main), "submit (readback)") do return false
		if !expect_ok(t, gpu.wait_timeline(completion^), "wait_timeline (readback)") do return false
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool (readback)") do return false

		rb_bytes := ([^]u8)(readback.range.cpu)[:READBACK_BYTES]
		match := mem.compare(expected, rb_bytes) == 0
		testing.expect(t, match, fmt.tprintf("%s: all buffer/texture bytes and readback sentinels must match", label))
		return match
	}

	// 1. Small 256-byte ring: oversized buffer, repeated small flushes, oversized multi-format/multi-mip textures & sub-regions.
	ring, rq_err := gpu.upload_queue_init(device, 256)
	if !expect_ok(t, rq_err, "upload_queue_init (256)") do return
	defer gpu.upload_queue_destroy(&ring)

	if !expect_ok(t, gpu.upload_queue_buffer(&ring, gpu_buf.range.gpu, expected[GUARD_BYTES : GUARD_BYTES + BUFFER_BYTES]), "upload_queue_buffer (20 KiB)") do return
	if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush 1") do return

	scratch: [4096]u8
	for iter: u32 = 0; iter < 64; iter += 1 {
		for idx: u32 = 0; idx < 128; idx += 1 do scratch[idx] = u8(iter * 31 + idx * 7)
		dst_off := u64(4096 + iter * 128)
		copy(expected[GUARD_BYTES + dst_off : GUARD_BYTES + dst_off + 128], scratch[:128])
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {
			ptr  = rawptr(uintptr(gpu_buf.range.gpu.ptr) + uintptr(dst_off)),
			size = 128,
		}, scratch[:128]), "upload_queue_buffer (128B)") { return }
	}
	for idx: u32 = 0; idx < len(scratch); idx += 1 do scratch[idx] = u8(idx * 43 + (idx >> 8) * 17)
	copy(expected[GUARD_BYTES + 512 : GUARD_BYTES + 512 + 256], scratch[:256])
	if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = rawptr(uintptr(gpu_buf.range.gpu.ptr) + 512), size = 256}, scratch[:256]), "upload 256") do return
	copy(expected[GUARD_BYTES + 12288 : GUARD_BYTES + 12288 + len(scratch)], scratch[:])
	if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = rawptr(uintptr(gpu_buf.range.gpu.ptr) + 12288), size = len(scratch)}, scratch[:]), "upload 4096") do return
	if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush 2") do return

	for iter: u32 = 0; iter < 64; iter += 1 {
		val := u32(0x91a60f23) * (iter + 1)
		off := u64(256 + iter * size_of(u32))
		mem.copy(&expected[GUARD_BYTES + off], &val, size_of(u32))
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {
			ptr  = rawptr(uintptr(gpu_buf.range.gpu.ptr) + uintptr(off)),
			size = size_of(u32),
		}, mem.ptr_to_bytes(&val)), "upload 4B") { return }
		if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush 4B") do return
		testing.expect(t, gpu.upload_queue_stats(&ring).pending_batches <= 2, "pending_batches must respect max_pending_batches")
	}

	for item in cases[:case_count] {
		if !expect_ok(t, gpu.upload_queue_texture(&ring, textures[item.texture], expected[item.offset : item.offset + u64(item.bytes)], {
			mip_level   = item.mip,
			base_slice  = item.face,
			slice_count = 1 if item.texture == 3 else 0,
		}), "upload_queue_texture (tiled)") { return }
	}
	if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush textures") do return

	// Sub-region 3D and 2D-array tiled uploads.
	for i: u32 = 0; i < 252; i += 1 do scratch[i] = u8(173 + i * 13)
	if !expect_ok(t, gpu.upload_queue_texture(&ring, textures[0], scratch[:252], {
		offset = {3, 5, 2},
		extent = {7, 9, 4},
	}), "upload_queue_texture (3D sub-region)") { return }
	for z: u32 = 0; z < 4; z += 1 {
		for y: u32 = 0; y < 9; y += 1 {
			dst_off := cases[0].offset + u64(((z + 2) * 23 + y + 5) * 37 + 3)
			src_off := (z * 9 + y) * 7
			copy(expected[dst_off : dst_off + 7], scratch[src_off : src_off + 7])
		}
	}
	if !expect_ok(t, gpu.upload_queue_texture(&ring, textures[1], scratch[:24], {
		base_slice  = 2,
		slice_count = 2,
		offset      = {5, 1, 0},
		extent      = {3, 4, 1},
	}), "upload_queue_texture (2D array sub-region)") { return }
	for z: u32 = 0; z < 2; z += 1 {
		for y: u32 = 0; y < 4; y += 1 {
			dst_off := cases[1].offset + u64(((z + 2) * 7 + y + 1) * 519 + 5)
			src_off := (z * 4 + y) * 3
			copy(expected[dst_off : dst_off + 3], scratch[src_off : src_off + 3])
		}
	}

	if !verify_readback(t, device, pool, &completion, &ring, gpu_buf, readback, textures[:], cases[:case_count], expected, "small_ring") do return
	stats := gpu.upload_queue_stats(&ring)
	testing.expect_value(t, stats.capacity, u64(256))
	testing.expect(t, stats.peak_bytes <= 256, "peak_bytes must stay bounded by capacity")
	testing.expect_value(t, stats.bytes_in_use, u64(0))
	testing.expect_value(t, stats.pending_batches, u32(0))
	testing.expect_value(t, stats.pending_operations, u32(0))

	// 2. Pitched texture upload (7x5 RGBA8 with row_pitch_bytes = 32, slice_pitch_bytes = 160).
	pitched: [160]u8
	mem.set(&pitched[0], 0xd7, len(pitched))
	for row: u32 = 0; row < 5; row += 1 {
		for col: u32 = 0; col < 28; col += 1 {
			pitched[row * 32 + col] = u8(row * 53 + col * 19)
		}
	}
	for item in cases[:case_count] {
		if item.texture == 4 {
			for row: u32 = 0; row < 5; row += 1 {
				copy(expected[item.offset + u64(row * 28) : item.offset + u64((row + 1) * 28)], pitched[row * 32 : row * 32 + 28])
			}
		}
	}
	if !expect_ok(t, gpu.upload_queue_texture(&ring, textures[4], pitched[:], {row_pitch_bytes = 32, slice_pitch_bytes = 160}), "upload_queue_texture (pitched)") do return
	if !verify_readback(t, device, pool, &completion, &ring, gpu_buf, readback, textures[:], cases[:case_count], expected, "pitched") do return

	// 3. Attachment consumer ordering: upload color & depth, flush, touch via render pass (.Load/.Store), readback.
	for item in cases[:case_count] {
		if item.texture < 4 do continue
		if item.texture == 4 {
			for b: u32 = 0; b < item.bytes; b += 1 do expected[item.offset + u64(b)] ~= 0x5a
		} else {
			for px: u32 = 0; px < item.bytes / size_of(f32); px += 1 {
				d := f32(64 - px) / 128.0
				mem.copy(&expected[item.offset + u64(px * size_of(f32))], &d, size_of(f32))
			}
		}
		if !expect_ok(t, gpu.upload_queue_texture(&ring, textures[item.texture], expected[item.offset : item.offset + u64(item.bytes)]), "upload attachment") do return
	}
	if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush attachments") do return
	rp_cmd, rpc_err := gpu.begin_commands(pool)
	if !expect_ok(t, rpc_err, "begin_commands (rp)") do return
	gpu.begin_render_pass(rp_cmd, {
		colors = {{render_view = color_view, load = .Load, store = .Store}},
		depth  = {render_view = depth_view, load = .Load, store = .Store},
	})
	gpu.end_render_pass(rp_cmd)
	gpu.barrier(rp_cmd, {.Color_Output, .Depth_Stencil_Tests}, {.Color_Write, .Depth_Stencil_Write}, {.Transfer}, {.Transfer_Read})
	if !expect_ok(t, gpu.end_commands(rp_cmd), "end_commands (rp)") do return
	completion.value += 1
	if !expect_ok(t, gpu.submit(device, {commands = {rp_cmd}, completion = completion}, .Main), "submit (rp)") do return
	if !expect_ok(t, gpu.wait_timeline(completion), "wait_timeline (rp)") do return
	if !expect_ok(t, gpu.reset_command_pool(pool), "reset_command_pool (rp)") do return
	if !verify_readback(t, device, pool, &completion, &ring, gpu_buf, readback, textures[:], cases[:case_count], expected, "attachments") do return

	// 4. Non-power-of-two capacity (272 bytes) with max_pending_batches = 1, 2, 3.
	gpu.upload_queue_destroy(&ring)
	for max_batches in ([3]u32{1, 2, 3}) {
		ring, rq_err = gpu.upload_queue_init(device, 272, .Main, max_batches)
		if !expect_ok(t, rq_err, "upload_queue_init (272)") do return
		np2_buf: [272]u8
		buf_off: u64 = 1024
		sizes := [3]u32{272, 4, 20}
		for iter: u32 = 0; iter < 8; iter += 1 {
			for sz in sizes {
				for i: u32 = 0; i < sz; i += 1 do np2_buf[i] = u8(iter * 71 + sz * 3 + i * 19)
				copy(expected[GUARD_BYTES + buf_off : GUARD_BYTES + buf_off + u64(sz)], np2_buf[:sz])
				if !expect_ok(t, gpu.upload_queue_buffer(&ring, {
					ptr  = rawptr(uintptr(gpu_buf.range.gpu.ptr) + uintptr(buf_off)),
					size = u64(sz),
				}, np2_buf[:sz]), "upload np2") { return }
				buf_off += u64(sz)
			}
		}
		if !verify_readback(t, device, pool, &completion, &ring, gpu_buf, readback, textures[:], cases[:case_count], expected, "non_pow2") do return
		np2_stats := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, np2_stats.capacity, u64(272))
		testing.expect_value(t, np2_stats.peak_bytes, u64(272))
		testing.expect_value(t, np2_stats.bytes_in_use, u64(0))
		gpu.upload_queue_destroy(&ring)
	}
}

@(test)
test_upload_queue_reclaim_operation_limit_timestamps_and_handoff :: proc(t: ^testing.T) {
	device, err := gpu.create_device({timestamp_query_count = 16})
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	BUF_BYTES :: 32 * 1024
	gpu_buf, gb_err := gpu.create_gpu_heap(device, BUF_BYTES, .Gpu_Only)
	if !expect_ok(t, gb_err, "create_gpu_heap (gpu_only)") do return
	defer gpu.destroy_gpu_heap(gpu_buf)

	readback, rb_err := gpu.create_gpu_heap(device, BUF_BYTES, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback)

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)
	tl_val: u64 = 0

	// 1. Reclaim completed batch before flushing pending copies.
	{
		ring, rq_err := gpu.upload_queue_init(device, 256)
		if !expect_ok(t, rq_err, "upload_queue_init (reclaim)") do return
		defer gpu.upload_queue_destroy(&ring)

		data: [320]u8
		for i in 0 ..< len(data) do data[i] = u8(i * 53 + 17)
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_buf.range.gpu.ptr, size = 128}, data[:128]), "upload 128") do return
		if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush 128") do return
		if !expect_ok(t, gpu.wait_idle(device), "wait_idle") do return

		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = rawptr(uintptr(gpu_buf.range.gpu.ptr) + 128), size = 64}, data[128:192]), "upload 64") do return
		s1 := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, s1.bytes_in_use, u64(192))
		testing.expect_value(t, s1.pending_batches, u32(1))

		subs_before := s1.submissions
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = rawptr(uintptr(gpu_buf.range.gpu.ptr) + 192), size = 128}, data[192:320]), "upload 128 (reclaim)") do return
		s2 := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, s2.submissions, subs_before)
		testing.expect_value(t, s2.pending_operations, u32(2))
		if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait (reclaim)") do return
	}

	// 2. Operation limit flushes automatically at UPLOAD_QUEUE_OPERATION_LIMIT.
	{
		ring, rq_err := gpu.upload_queue_init(device, 128 * 1024)
		if !expect_ok(t, rq_err, "upload_queue_init (op_limit)") do return
		defer gpu.upload_queue_destroy(&ring)

		subs_before := gpu.upload_queue_stats(&ring).submissions
		for i: u32 = 0; i < gpu.UPLOAD_QUEUE_OPERATION_LIMIT + 1; i += 1 {
			val := u32(0xde817f03) * (i + 1)
			if !expect_ok(t, gpu.upload_queue_buffer(&ring, {
				ptr  = rawptr(uintptr(gpu_buf.range.gpu.ptr) + uintptr(u64(i) * size_of(u32))),
				size = size_of(u32),
			}, mem.ptr_to_bytes(&val)), "upload op_limit") { return }
		}
		s := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, s.submissions, subs_before + 1)
		testing.expect_value(t, s.pending_operations, u32(1))
		if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait (op_limit)") do return

		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands (op_limit rb)") do return
		copy_bytes := u64(gpu.UPLOAD_QUEUE_OPERATION_LIMIT + 1) * size_of(u32)
		gpu.copy_memory_raw(cmd, gpu_buf.range.gpu, readback.range.gpu, copy_bytes)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands (op_limit rb)") do return
		tl_val += 1
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = {semaphore = timeline, value = tl_val}}, .Main), "submit (op_limit rb)") do return
		if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait (op_limit rb)") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset (op_limit rb)") do return

		rb_u32 := ([^]u32)(readback.range.cpu)[:gpu.UPLOAD_QUEUE_OPERATION_LIMIT + 1]
		for i: u32 = 0; i < gpu.UPLOAD_QUEUE_OPERATION_LIMIT + 1; i += 1 {
			testing.expect_value(t, rb_u32[i], u32(0xde817f03) * (i + 1))
		}
	}

	// 3. Timestamp-only batches + timestamp retrieval on destroy.
	if pool.timestamps {
		ring, rq_err := gpu.upload_queue_init(device, 256)
		if !expect_ok(t, rq_err, "upload_queue_init (timestamps)") do return

		SENTINEL :: u64(0xa5a5a5a5a5a5a5a5)
		timestamps: [8]u64
		for &ts in timestamps do ts = SENTINEL

		last_pt: gpu.Timeline_Point
		for b in 0 ..< 4 {
			if !expect_ok(t, gpu.upload_queue_write_timestamp(&ring, &timestamps[b * 2]), "write_timestamp 0") do return
			if !expect_ok(t, gpu.upload_queue_write_timestamp(&ring, &timestamps[b * 2 + 1]), "write_timestamp 1") do return
			pt, fl_err := gpu.upload_queue_flush(&ring)
			if !expect_ok(t, fl_err, "flush (timestamps)") do return
			last_pt = pt
		}
		if !expect_ok(t, gpu.wait_timeline(last_pt), "wait_timeline (timestamps)") do return
		testing.expect_value(t, timestamps[6], SENTINEL)
		waits_before := gpu.upload_queue_stats(&ring).waits
		if !expect_ok(t, gpu.upload_queue_reclaim(&ring), "reclaim (timestamps)") do return
		testing.expect_value(t, gpu.upload_queue_stats(&ring).waits, waits_before)
		ts_stats := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, ts_stats.submissions, u64(4))
		testing.expect_value(t, ts_stats.bytes_in_use, u64(0))
		testing.expect_value(t, ts_stats.pending_batches, u32(0))
		for b in 0 ..< 4 {
			testing.expect(t, timestamps[b * 2] != SENTINEL && timestamps[b * 2 + 1] != SENTINEL, "timestamps retrieved")
			testing.expect(t, timestamps[b * 2] <= timestamps[b * 2 + 1], "timestamps ordered")
		}

		// Destroy must flush pending upload and retrieve its timestamps before freeing pools.
		destroy_ts := [2]u64{SENTINEL, SENTINEL}
		payload: [64]u8
		for i in 0 ..< len(payload) do payload[i] = u8(i * 29 + 67)
		if !expect_ok(t, gpu.upload_queue_write_timestamp(&ring, &destroy_ts[0]), "write_timestamp (destroy 0)") do return
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_buf.range.gpu.ptr, size = len(payload)}, payload[:]), "upload (destroy)") do return
		if !expect_ok(t, gpu.upload_queue_write_timestamp(&ring, &destroy_ts[1]), "write_timestamp (destroy 1)") do return
		testing.expect_value(t, gpu.upload_queue_stats(&ring).pending_operations, u32(1))
		gpu.upload_queue_destroy(&ring)
		testing.expect(t, destroy_ts[0] != SENTINEL && destroy_ts[1] != SENTINEL && destroy_ts[0] <= destroy_ts[1], "destroy retrieved timestamps")
		testing.expect_value(t, gpu.upload_queue_stats(&ring).capacity, u64(0))
	}

	// 4. Custom submission handoff callback.
	{
		ring, rq_err := gpu.upload_queue_init(device, 256)
		if !expect_ok(t, rq_err, "upload_queue_init (handoff)") do return
		defer gpu.upload_queue_destroy(&ring)

		callback_submissions: u32 = 0
		handoff_proc :: proc(
			userdata:   rawptr,
			device:     ^gpu.Device,
			commands:   ^gpu.Command_Buffer,
			completion: gpu.Timeline_Point,
			queue:      gpu.Queue,
			loc := #caller_location,
		) -> gpu.Error {
			(^u32)(userdata)^ += 1
			return gpu.submit(device, {commands = {commands}, completion = completion}, queue, loc)
		}

		gpu.upload_queue_set_submit_callback(&ring, handoff_proc, &callback_submissions)
		bytes: [1024]u8
		for i in 0 ..< len(bytes) do bytes[i] = u8(i * 17)
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_buf.range.gpu.ptr, size = len(bytes)}, bytes[:]), "upload (handoff)") do return
		if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait (handoff)") do return
		testing.expect_value(t, callback_submissions, u32(4))
		testing.expect_value(t, gpu.upload_queue_stats(&ring).submissions, u64(4))

		gpu.upload_queue_set_submit_callback(&ring, nil)
		bytes[0] = 123
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_buf.range.gpu.ptr, size = 4}, bytes[:4]), "upload (default)") do return
		if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait (default)") do return
		testing.expect_value(t, callback_submissions, u32(4))
		testing.expect_value(t, gpu.upload_queue_stats(&ring).submissions, u64(5))
	}
}

@(test)
test_upload_queue_compute_and_multi_queue :: proc(t: ^testing.T) {
	device, err := gpu.create_device()
	if !expect_ok(t, err, "create_device") do return
	defer gpu.destroy_device(device)

	compute_pso, cpso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_heap, th_err := gpu.create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	storage_tex, st_err := gpu.create_texture(device, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage, .Transfer_Source, .Transfer_Destination},
	}, tex_heap, 0)
	if !expect_ok(t, st_err, "create_texture (storage)") do return
	defer gpu.destroy_texture(storage_tex)

	tex_desc_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 4)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)
	if !expect_ok(t, gpu.write_texture_descriptor(tex_desc_heap, 1, storage_tex, .Storage), "write storage descriptor") do return

	gpu_buf, gb_err := gpu.create_gpu_heap(device, 4096, .Gpu_Only)
	if !expect_ok(t, gb_err, "create_gpu_heap (gpu_only)") do return
	defer gpu.destroy_gpu_heap(gpu_buf)

	readback, rb_err := gpu.create_gpu_heap(device, 4096, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback)

	pool, pool_err := gpu.create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(pool)
	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)
	tl_val: u64 = 0

	// Initialize storage texture on .Main before compute uploads.
	{
		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands (init tex)") do return
		gpu.initialize_texture(cmd, storage_tex)
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands (init tex)") do return
		tl_val += 1
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = {semaphore = timeline, value = tl_val}}, .Main), "submit (init tex)") do return
		if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait (init tex)") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset (init tex)") do return
	}

	// 1. Transfer -> Compute (begin_compute/end_compute) -> Compute (with_compute) -> Transfer in one batch.
	{
		ring, rq_err := gpu.upload_queue_init(device, 1024, .Main)
		if !expect_ok(t, rq_err, "upload_queue_init (compute)") do return
		defer gpu.upload_queue_destroy(&ring)

		initial: [PIXEL_COUNT]u32
		for i in 0 ..< PIXEL_COUNT do initial[i] = u32(i)
		gpu_values := gpu.mem_as_slice(gpu_buf.range, u32, PIXEL_COUNT)
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, gpu_values, initial[:]), "upload initial values") do return

		// First compute pass via begin_compute / end_compute (TEST_SHADER_CS computes v = v * 2 + 7).
		cmd, staging, bc_err := gpu.upload_queue_begin_compute(&ring, size_of(Test_Compute_Root))
		if !expect_ok(t, bc_err, "upload_queue_begin_compute") do return
		testing.expect(t, uintptr(staging.gpu.ptr) % gpu.UPLOAD_QUEUE_ALIGNMENT == 0, "compute staging aligned to 16 bytes")
		root := gpu.mem_as_ptr(staging, Test_Compute_Root)
		root.cpu^ = {
			values       = gpu_values.ptr,
			count        = PIXEL_COUNT,
			storage_slot = 1,
			width        = TEX_W,
			height       = TEX_H,
		}
		gpu.set_texture_descriptor_heap(cmd, tex_desc_heap)
		gpu.bind_pso(cmd, compute_pso)
		gpu.dispatch(cmd, root, {1, 1, 1})
		gpu.upload_queue_end_compute(&ring)

		// Second compute pass via upload_queue_with_compute (computes v = (v * 2 + 7) * 2 + 7 = i * 4 + 21).
		Compute_Ctx :: struct {
			pso:      ^gpu.PSO,
			desc:     ^gpu.Texture_Descriptor_Heap,
			values:   rawptr,
			executed: u32,
		}
		ctx := Compute_Ctx{pso = compute_pso, desc = tex_desc_heap, values = gpu_values.ptr}
		if !expect_ok(t, gpu.upload_queue_with_compute(&ring, size_of(Test_Compute_Root), &ctx, proc(c: ^gpu.Command_Buffer, st: gpu.Mem_Ptr, u: ^Compute_Ctx) {
			u.executed += 1
			r := gpu.mem_as_ptr(st, Test_Compute_Root)
			r.cpu^ = {
				values       = u.values,
				count        = PIXEL_COUNT,
				storage_slot = 1,
				width        = TEX_W,
				height       = TEX_H,
			}
			gpu.set_texture_descriptor_heap(c, u.desc)
			gpu.bind_pso(c, u.pso)
			gpu.dispatch(c, r, {1, 1, 1})
		}), "upload_queue_with_compute") { return }
		testing.expect_value(t, ctx.executed, u32(1))

		// Trailing transfer overwrite of first 4 elements inside the same batch.
		replacement := [4]u32{0x12345678, 0x9abcdef0, 0x31415926, 0x27182818}
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_values.ptr, size = size_of(replacement)}, slice.to_bytes(replacement[:])), "upload replacement") do return
		s := gpu.upload_queue_stats(&ring)
		testing.expect_value(t, s.submissions, u64(0))
		testing.expect_value(t, s.pending_operations, u32(4))

		uploaded, fl_err := gpu.upload_queue_flush(&ring)
		if !expect_ok(t, fl_err, "flush (compute)") do return

		rb_cmd, rc_err := gpu.begin_commands(pool)
		if !expect_ok(t, rc_err, "begin_commands (compute rb)") do return
		rb_vals := gpu.mem_as_slice(readback.range, u32, PIXEL_COUNT)
		gpu.copy_memory(rb_cmd, gpu_values, rb_vals)
		gpu.barrier(rb_cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(rb_cmd), "end_commands (compute rb)") do return
		tl_val += 1
		if !expect_ok(t, gpu.submit(device, {commands = {rb_cmd}, waits = {uploaded}, completion = {semaphore = timeline, value = tl_val}}, .Main), "submit (compute rb)") do return
		if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait (compute rb)") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset (compute rb)") do return
		if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait ring (compute)") do return

		for i in 0 ..< 4 {
			testing.expect_value(t, rb_vals.cpu[i], replacement[i])
		}
		for i in 4 ..< PIXEL_COUNT {
			testing.expect_value(t, rb_vals.cpu[i], u32(i) * 4 + 21)
		}

		// Tight-ring compute wrap check: 5 reservations on a 64-byte ring must auto-flush and stay bounded.
		wrap_ring, wr_err := gpu.upload_queue_init(device, 64, .Main)
		if !expect_ok(t, wr_err, "upload_queue_init (compute wrap)") do return
		defer gpu.upload_queue_destroy(&wrap_ring)
		for i in 0 ..< PIXEL_COUNT do initial[i] = u32(i)
		if !expect_ok(t, gpu.upload_queue_buffer(&wrap_ring, gpu_values, initial[:]), "upload wrap initial") do return
		for _ in 0 ..< 3 {
			if !expect_ok(t, gpu.upload_queue_with_compute(&wrap_ring, 64, &ctx, proc(c: ^gpu.Command_Buffer, st: gpu.Mem_Ptr, u: ^Compute_Ctx) {
				u.executed += 1
				r := gpu.mem_as_ptr(st, Test_Compute_Root)
				r.cpu^ = {
					values       = u.values,
					count        = PIXEL_COUNT,
					storage_slot = 1,
					width        = TEX_W,
					height       = TEX_H,
				}
				gpu.set_texture_descriptor_heap(c, u.desc)
				gpu.bind_pso(c, u.pso)
				gpu.dispatch(c, r, {1, 1, 1})
			}), "upload_queue_with_compute (wrap)") { return }
		}
		if !expect_ok(t, gpu.upload_queue_wait(&wrap_ring), "wait wrap_ring") do return
		ws := gpu.upload_queue_stats(&wrap_ring)
		testing.expect(t, ws.peak_bytes <= 64 && ws.submissions >= 4, "tight-ring compute wraps stay bounded")
		testing.expect_value(t, ctx.executed, u32(4))

		rb_cmd2, rc2_err := gpu.begin_commands(pool)
		if !expect_ok(t, rc2_err, "begin_commands (wrap rb)") do return
		gpu.copy_memory(rb_cmd2, gpu_values, rb_vals)
		gpu.barrier(rb_cmd2, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(rb_cmd2), "end_commands (wrap rb)") do return
		tl_val += 1
		if !expect_ok(t, gpu.submit(device, {commands = {rb_cmd2}, completion = {semaphore = timeline, value = tl_val}}, .Main), "submit (wrap rb)") do return
		if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait (wrap rb)") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset (wrap rb)") do return
		for i in 0 ..< PIXEL_COUNT {
			// 3 passes of v = v * 2 + 7 => 8*i + 49.
			testing.expect_value(t, rb_vals.cpu[i], u32(i) * 8 + 49)
		}
	}

	// 2. Cross-queue uploads on .Compute and .Transfer consumed on .Main via Submit_Desc.waits.
	for role in ([2]gpu.Queue{.Compute, .Transfer}) {
		ring, rq_err := gpu.upload_queue_init(device, 256, role, 3)
		if !expect_ok(t, rq_err, "upload_queue_init (cross-queue)") do return

		values: [64]u32
		for i in 0 ..< len(values) do values[i] = u32(i) * 0x91a60723 + u32(role) * 13 + 11
		expected_bytes := slice.to_bytes(values[:])
		if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = gpu_buf.range.gpu.ptr, size = u64(len(expected_bytes))}, expected_bytes), "upload cross-queue buf") do return

		tex_pixels: [PIXEL_COUNT][4]u8
		for i in 0 ..< PIXEL_COUNT do tex_pixels[i] = {u8(i * 11 + int(role)), u8(i * 7 + 3), u8(200 - i), 255}
		if !expect_ok(t, gpu.upload_queue_texture(&ring, storage_tex, slice.to_bytes(tex_pixels[:])), "upload cross-queue tex") do return

		uploaded, fl_err := gpu.upload_queue_flush(&ring)
		if !expect_ok(t, fl_err, "flush cross-queue") do return
		empty_fl, efl_err := gpu.upload_queue_flush(&ring)
		if !expect_ok(t, efl_err, "empty flush") do return
		testing.expect_value(t, empty_fl, uploaded)

		rb_cmd, rc_err := gpu.begin_commands(pool)
		if !expect_ok(t, rc_err, "begin_commands (cross-queue rb)") do return
		rb_vals := gpu.mem_as_slice(readback.range, u32, len(values), 0)
		rb_px   := gpu.mem_as_slice(readback.range, [4]u8, PIXEL_COUNT, 1024)
		gpu.copy_memory_raw(rb_cmd, gpu_buf.range.gpu, rb_vals.gpu, u64(len(expected_bytes)))
		gpu.copy_texture_to_memory(rb_cmd, storage_tex, rb_px.gpu)
		gpu.barrier(rb_cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(rb_cmd), "end_commands (cross-queue rb)") do return

		tl_val += 1
		if !expect_ok(t, gpu.submit(device, {commands = {rb_cmd}, waits = {uploaded}, completion = {semaphore = timeline, value = tl_val}}, .Main), "submit (cross-queue rb)") do return
		if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait (cross-queue rb)") do return
		if !expect_ok(t, gpu.reset_command_pool(pool), "reset (cross-queue rb)") do return
		gpu.upload_queue_destroy(&ring)

		for i in 0 ..< len(values) do testing.expect_value(t, rb_vals.cpu[i], values[i])
		for i in 0 ..< PIXEL_COUNT do testing.expect_value(t, rb_px.cpu[i], tex_pixels[i])
	}

	// 3. Gated max_pending_batches check when a second independent hardware queue exists.
	caps := gpu.get_device_caps(device)
	if caps.has_dedicated_compute_queue || caps.has_dedicated_transfer_queue {
		unblock_queue: gpu.Queue = .Compute if caps.has_dedicated_compute_queue else .Transfer
		for max_batches in ([3]u32{1, 2, 3}) {
			ring, rq_err := gpu.upload_queue_init(device, 1024, .Main, max_batches)
			if !expect_ok(t, rq_err, "upload_queue_init (gated)") do return
			gate, g_err := gpu.create_timeline_semaphore(device)
			if !expect_ok(t, g_err, "create_timeline_semaphore (gate)") do return

			blocked_cmd, bc_err := gpu.begin_commands(pool)
			if !expect_ok(t, bc_err, "begin_commands (blocked)") do return
			if !expect_ok(t, gpu.end_commands(blocked_cmd), "end_commands (blocked)") do return
			tl_val += 1
			if !expect_ok(t, gpu.submit(device, {
				commands   = {blocked_cmd},
				waits      = {{semaphore = gate, value = 1}},
				completion = {semaphore = timeline, value = tl_val},
			}, .Main), "submit (blocked)") { return }

			for b: u32 = 0; b < max_batches; b += 1 {
				v := u32(0xcafe0000) + b
				if !expect_ok(t, gpu.upload_queue_buffer(&ring, {
					ptr  = rawptr(uintptr(gpu_buf.range.gpu.ptr) + uintptr(u64(b) * size_of(u32))),
					size = size_of(u32),
				}, mem.ptr_to_bytes(&v)), "upload gated") { return }
				if _, err = gpu.upload_queue_flush(&ring); !expect_ok(t, err, "flush gated") do return
			}
			gs := gpu.upload_queue_stats(&ring)
			testing.expect_value(t, gs.pending_batches, max_batches)
			testing.expect_value(t, gs.waits, u64(0))

			// Signal gate from the independent queue, then enqueue one more upload which must reuse a slot.
			if !expect_ok(t, gpu.submit(device, {completion = {semaphore = gate, value = 1}}, unblock_queue), "signal gate") do return
			final_v := u32(0x1973abcd)
			if !expect_ok(t, gpu.upload_queue_buffer(&ring, {ptr = rawptr(uintptr(gpu_buf.range.gpu.ptr) + 256), size = size_of(u32)}, mem.ptr_to_bytes(&final_v)), "upload after gate") do return
			after_s := gpu.upload_queue_stats(&ring)
			testing.expect(t, after_s.pending_batches < max_batches && after_s.pending_operations == 1, "completed slot reused after gate")

			if !expect_ok(t, gpu.upload_queue_wait(&ring), "wait gated") do return
			if !expect_ok(t, gpu.wait_timeline({semaphore = timeline, value = tl_val}), "wait blocked") do return
			if !expect_ok(t, gpu.reset_command_pool(pool), "reset blocked") do return
			gpu.destroy_timeline_semaphore(gate)
			gpu.upload_queue_destroy(&ring)
		}
	}
}

@(test)
test_descriptor_heap_copy_and_shader_package :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	tracked_alloc := mem.tracking_allocator(&track)

	{
		device, err := gpu.create_device(allocator = tracked_alloc)
		if !expect_ok(t, err, "create_device") do return
		defer gpu.destroy_device(device)

		// 1. Validate shader package error handling through the public PSO API (invalid header, heap-only vs fallback mismatch).
		caps := gpu.get_device_caps(device)
		bad_pkg := [4]u32{TEST_SHADER_PACKAGE_MAGIC, 99, 20, 0}
		bad_pso, bad_err := gpu.create_graphics_pso(device, {
			vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
			fragment      = {code = slice.to_bytes(bad_pkg[:]), entry_point = "fragmentMain"},
			color_targets = {{format = .Rgba8_Unorm}},
		})
		if bad_pso != nil do gpu.destroy_pso(bad_pso)
		_, is_bad_unsup := bad_err.(gpu.Unsupported_Error)
		testing.expect(t, is_bad_unsup, "corrupt WVKS package must return Unsupported_Error")

		heap_spv, buffer_spv, is_pkg, valid := test_unpack_shader_package(slice.to_bytes(TEST_SHADER_FS_SPV_WORDS))
		testing.expect(t, is_pkg && valid && len(heap_spv) > 0 && len(buffer_spv) > 0, "valid TEST_SHADER_FS package")

		// Build a 4-byte aligned heap-only WVKS package and verify fallback rejects it while native accepts it.
		heap_only_words := make([]u32, 4 + len(heap_spv) / size_of(u32), context.temp_allocator)
		defer delete(heap_only_words, context.temp_allocator)
		heap_only_words[0] = TEST_SHADER_PACKAGE_MAGIC
		heap_only_words[1] = TEST_SHADER_PACKAGE_VERSION
		heap_only_words[2] = u32(len(heap_spv))
		heap_only_words[3] = 0
		mem.copy(&heap_only_words[4], raw_data(heap_spv), len(heap_spv))
		heap_only_pkg := slice.to_bytes(heap_only_words)

		ho_pso, ho_err := gpu.create_graphics_pso(device, {
			vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
			fragment      = {code = heap_only_pkg, entry_point = "fragmentMain"},
			color_targets = {{format = .Rgba8_Unorm}},
		})
		if ho_pso != nil do gpu.destroy_pso(ho_pso)
		if !caps.descriptor_buffer_fallback {
			testing.expect(t, ho_err == nil, "native descriptor_heap should accept heap-only WVKS package")
		} else {
			_, is_ho_unsup := ho_err.(gpu.Unsupported_Error)
			testing.expect(t, is_ho_unsup, "descriptor_buffer fallback must reject heap-only WVKS package")
			raw_pso, raw_heap_err := gpu.create_graphics_pso(device, {
				vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
				fragment      = {code = heap_spv, entry_point = "fragmentMain"},
				color_targets = {{format = .Rgba8_Unorm}},
			})
			if raw_pso != nil do gpu.destroy_pso(raw_pso)
			_, is_raw_unsup := raw_heap_err.(gpu.Unsupported_Error)
			testing.expect(t, is_raw_unsup, "descriptor_buffer fallback must reject raw descriptor-heap SPIR-V")
		}

		// 2. Exercise copy_texture_descriptors & copy_sampler_descriptors (cross-heap + overlapping intra-heap).
		compute_pso, cpso_err := gpu.create_compute_pso(device, {
			code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
			entry_point = "computeMain",
		})
		if !expect_ok(t, cpso_err, "create_compute_pso") do return
		defer gpu.destroy_pso(compute_pso)

		graphics_pso, gpso_err := gpu.create_graphics_pso(device, {
			vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
			fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
			color_targets = {{format = .Rgba8_Unorm}},
			rasterization = {cull = .None},
		})
		if !expect_ok(t, gpso_err, "create_graphics_pso") do return
		defer gpu.destroy_pso(graphics_pso)

		data_heap, dh_err := gpu.create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
		if !expect_ok(t, dh_err, "create_gpu_heap (data)") do return
		defer gpu.destroy_gpu_heap(data_heap)

		rb_heap, rb_err := gpu.create_gpu_heap(device, 64 * 1024, .Readback)
		if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
		defer gpu.destroy_gpu_heap(rb_heap)

		tex_heap, th_err := gpu.create_texture_heap(device, 8 * 1024 * 1024)
		if !expect_ok(t, th_err, "create_texture_heap") do return
		defer gpu.destroy_texture_heap(tex_heap)

		TEX_W :: 4
		TEX_H :: 4
		PIXEL_COUNT :: TEX_W * TEX_H

		tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
		storage_tex, st_err := test_place_texture(&tex_cursor, {
			extent = {TEX_W, TEX_H, 1},
			format = .Rgba8_Unorm,
			usage  = {.Storage, .Sampled, .Transfer_Source},
		})
		if !expect_ok(t, st_err, "create storage_tex") do return
		defer gpu.destroy_texture(storage_tex)

		sampled_tex, smp_err := test_place_texture(&tex_cursor, {
			extent = {TEX_W, TEX_H, 1},
			format = .Rgba8_Unorm,
			usage  = {.Sampled, .Transfer_Destination},
		})
		if !expect_ok(t, smp_err, "create sampled_tex") do return
		defer gpu.destroy_texture(sampled_tex)

		color_tex, col_err := test_place_texture(&tex_cursor, {
			extent = {TEX_W, TEX_H, 1},
			format = .Rgba8_Unorm,
			usage  = {.Color_Attachment, .Transfer_Source},
		})
		if !expect_ok(t, col_err, "create color_tex") do return
		defer gpu.destroy_texture(color_tex)

		color_view, view_err := gpu.create_render_view(color_tex)
		if !expect_ok(t, view_err, "create_render_view") do return
		defer gpu.destroy_render_view(color_view)

		src_tex_heap, sth_err := gpu.create_texture_descriptor_heap(device, 8)
		if !expect_ok(t, sth_err, "create src texture descriptor heap") do return
		dst_tex_heap, dth_err := gpu.create_texture_descriptor_heap(device, 12)
		if !expect_ok(t, dth_err, "create dst texture descriptor heap") do return
		defer gpu.destroy_texture_descriptor_heap(dst_tex_heap)

		src_smp_heap, ssh_err := gpu.create_sampler_descriptor_heap(device, 4)
		if !expect_ok(t, ssh_err, "create src sampler descriptor heap") do return
		dst_smp_heap, dsh_err := gpu.create_sampler_descriptor_heap(device, 6)
		if !expect_ok(t, dsh_err, "create dst sampler descriptor heap") do return
		defer gpu.destroy_sampler_descriptor_heap(dst_smp_heap)

		// Populate source heaps: [0]=storage(.Storage), [1]=sampled(.Sampled), [2]=storage(.Sampled).
		if !expect_ok(t, gpu.write_texture_descriptor(src_tex_heap, 0, storage_tex, .Storage), "write src tex 0") do return
		if !expect_ok(t, gpu.write_texture_descriptor(src_tex_heap, 1, sampled_tex, .Sampled), "write src tex 1") do return
		if !expect_ok(t, gpu.write_texture_descriptor(src_tex_heap, 2, storage_tex, .Sampled), "write src tex 2") do return
		if !expect_ok(t, gpu.write_sampler_descriptor(src_smp_heap, 0, {
			min_filter = .Nearest,
			mag_filter = .Nearest,
			address_u  = .Clamp_To_Edge,
			address_v  = .Clamp_To_Edge,
		}), "write src smp 0") { return }

		// Copy to destination heaps at offset 3 and 2, then destroy source heaps immediately (tests refcounting!).
		gpu.copy_texture_descriptors(src_tex_heap, 0, dst_tex_heap, 3, 3)
		gpu.copy_sampler_descriptors(src_smp_heap, 0, dst_smp_heap, 2, 1)
		gpu.destroy_texture_descriptor_heap(src_tex_heap)
		gpu.destroy_sampler_descriptor_heap(src_smp_heap)

		// Overlapping intra-heap shifts (forward then backward): final live slots at [4]=storage, [5]=sampled, [6]=storage_sampled, smp=[3].
		gpu.copy_texture_descriptors(dst_tex_heap, 3, dst_tex_heap, 5, 3) // [3..5] -> [5..7] (overlap!)
		gpu.copy_texture_descriptors(dst_tex_heap, 5, dst_tex_heap, 4, 3) // [5..7] -> [4..6] (overlap!)
		gpu.copy_sampler_descriptors(dst_smp_heap, 2, dst_smp_heap, 3, 1)

		data_cursor := Test_Linear_Cursor{mem = data_heap.range}
		values := test_alloc_slice(&data_cursor, u32, PIXEL_COUNT)
		upload_pixels := test_alloc_slice(&data_cursor, [4]u8, PIXEL_COUNT)
		for i in 0 ..< PIXEL_COUNT {
			values.cpu[i] = u32(i)
			upload_pixels.cpu[i] = {128, 64, 0, 255}
		}
		verts := test_alloc_slice(&data_cursor, Test_Vertex, 3)
		copy(verts.cpu, []Test_Vertex{
			{position = {-1.0, -1.0, 0.0, 1.0}, uv = {0.0, 0.0}},
			{position = { 3.0, -1.0, 0.0, 1.0}, uv = {2.0, 0.0}},
			{position = {-1.0,  3.0, 0.0, 1.0}, uv = {0.0, 2.0}},
		})
		compute_root := test_alloc_ptr(&data_cursor, Test_Compute_Root)
		compute_root.cpu^ = {
			values       = values.ptr,
			count        = PIXEL_COUNT,
			storage_slot = 4,
			width        = TEX_W,
			height       = TEX_H,
		}
		gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
		gfx_root.cpu^ = {
			vertices     = verts.ptr,
			sampled_slot = 5,
			storage_slot = 6,
			sampler_slot = 3,
		}
		rb_cursor := Test_Linear_Cursor{mem = rb_heap.range}
		rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)

		pool, pool_err := gpu.create_command_pool(device, .Main, allocator = tracked_alloc)
		if !expect_ok(t, pool_err, "create_command_pool") do return
		defer gpu.destroy_command_pool(pool)
		timeline, tl_err := gpu.create_timeline_semaphore(device)
		if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
		defer gpu.destroy_timeline_semaphore(timeline)

		cmd, cmd_err := gpu.begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands") do return
		gpu.initialize_texture(cmd, storage_tex)
		gpu.initialize_texture(cmd, sampled_tex)
		gpu.initialize_texture(cmd, color_tex)
		gpu.copy_memory_to_texture(cmd, upload_pixels, sampled_tex)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

		gpu.set_texture_descriptor_heap(cmd, dst_tex_heap)
		gpu.set_sampler_descriptor_heap(cmd, dst_smp_heap)
		gpu.bind_pso(cmd, compute_pso)
		gpu.dispatch(cmd, compute_root, {1, 1, 1})

		gpu.barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment}, {.Shader_Read})
		gpu.begin_render_pass(cmd, {
			colors = {{
				render_view = color_view,
				load        = .Clear,
				store       = .Store,
				clear       = {0.0, 0.0, 0.0, 1.0},
			}},
		})
		gpu.bind_pso(cmd, graphics_pso)
		gpu.draw(cmd, gfx_root, 3)
		gpu.end_render_pass(cmd)

		gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
		gpu.copy_texture_to_memory(cmd, color_tex, rb_pixels)
		gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, gpu.end_commands(cmd), "end_commands") do return

		pt := gpu.Timeline_Point{semaphore = timeline, value = 1}
		if !expect_ok(t, gpu.submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
		if !expect_ok(t, gpu.wait_timeline(pt), "wait_timeline") do return

		for i in 0 ..< PIXEL_COUNT {
			px := rb_pixels.cpu[i]
			testing.expect(t, px.r >= 190 && px.r <= 194, fmt.tprintf("copied descriptor pixel %d R=%d expected ~192", i, px.r))
			testing.expect(t, px.g >= 190 && px.g <= 194, fmt.tprintf("copied descriptor pixel %d G=%d expected ~192", i, px.g))
			testing.expect(t, px.b >= 189 && px.b <= 193, fmt.tprintf("copied descriptor pixel %d B=%d expected ~191", i, px.b))
			testing.expect_value(t, px.a, u8(255))
		}
	}

	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}
