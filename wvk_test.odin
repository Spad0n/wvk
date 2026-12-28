package wvk

import "base:intrinsics"
import "base:runtime"
import "core:container/queue"
import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:testing"
import "core:thread"
import vk "vendor:vulkan"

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
	mem:    Mem_Ptr,
	offset: u64,
}

@(private = "file")
test_align_up :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 do return value
	return (value + alignment - 1) & ~(alignment - 1)
}

@(private = "file")
test_alloc_ptr :: proc(cursor: ^Test_Linear_Cursor, $T: typeid, loc := #caller_location) -> Ptr(T) {
	align := max(u64(align_of(T)), 16)
	off := test_align_up(cursor.offset, align)
	cursor.offset = off + u64(size_of(T))
	return mem_as_ptr(cursor.mem, T, off, loc)
}

@(private = "file")
test_alloc_slice :: proc(cursor: ^Test_Linear_Cursor, $T: typeid, count: u64, loc := #caller_location) -> Slice(T) {
	align := max(u64(align_of(T)), 16)
	off := test_align_up(cursor.offset, align)
	cursor.offset = off + count * u64(size_of(T))
	return mem_as_slice(cursor.mem, T, count, off, loc)
}

@(private = "file")
Test_Texture_Cursor :: struct {
	device: ^Device,
	heap:   Texture_Heap,
	offset: u64,
}

@(private = "file")
test_place_texture :: proc(
	cursor: ^Test_Texture_Cursor,
	desc: Texture_Desc,
	loc := #caller_location,
) -> (tex: ^Texture, err: Error) {
	sa := get_texture_size_align(cursor.device, desc, loc) or_return
	off := test_align_up(cursor.offset, max(sa.align, 1))
	tex = create_texture(cursor.device, desc, cursor.heap, off, loc) or_return
	cursor.offset = off + sa.size
	return tex, nil
}

@(private = "file")
expect_ok :: proc(t: ^testing.T, err: Error, context_msg: string, loc := #caller_location) -> bool {
	if err == nil do return true
	buf: [512]byte
	msg := format_error(err, buf[:])
	testing.expect(t, false, fmt.tprintf("%s: %s", context_msg, msg), loc = loc)
	return false
}

@(test)
test_device_caps_and_memory_types :: proc(t: ^testing.T) {
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	if !testing.expect(t, device != nil, "create_device returned nil device") do return
	defer destroy_device(device)

	caps := get_device_caps(device)
	testing.expect(t, len(caps.device_name) > 0, "device_name should be non-empty")
	testing.expect(t, caps.copy_texture_granularity.x >= 1 && caps.copy_texture_granularity.y >= 1 && caps.copy_texture_granularity.z >= 1, "copy_texture_granularity should be >= {1,1,1}")
	testing.expect(t, caps.max_push_data_size >= size_of(u64), "max_push_data_size should hold a 64-bit GPU address")
	testing.expect(t, caps.max_sampled_descriptors > 0, "max_sampled_descriptors should be > 0")
	testing.expect(t, caps.max_storage_descriptors > 0, "max_storage_descriptors should be > 0")
	testing.expect(t, caps.max_sampler_descriptors > 0, "max_sampler_descriptors should be > 0")
	testing.expect(t, caps.texture_heap_alignment >= 16, "texture_heap_alignment should be at least 16")
	testing.expect(t, caps.texture_compression_bc || caps.texture_compression_astc, "BC or ASTC compression must be supported")

	when WVK_DISABLE_DEVICE_ADDRESS_COMMANDS {
		testing.expect(t, device.buffer_map != nil, "WVK_DISABLE_DEVICE_ADDRESS_COMMANDS should force Buffer_Address_Map fallback")
	}
	when WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS {
		testing.expect(t, !caps.unified_image_layouts, "WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS should disable unified_image_layouts")
	}
	testing.expect(t, !caps.has_swapchain_maintenance, "headless device should report has_swapchain_maintenance == false")
	testing.expect_value(t, to_vk_stage({.Dispatch_Indirect}), vk.PipelineStageFlags2{.DRAW_INDIRECT})
	testing.expect_value(t, to_vk_access({.Host_Write}), vk.AccessFlags2{.HOST_WRITE})
	when WVK_DISABLE_MULTI_QUEUE {
		testing.expect(t, !caps.has_dedicated_compute_queue, "WVK_DISABLE_MULTI_QUEUE should disable dedicated compute queue")
		testing.expect(t, !caps.has_dedicated_transfer_queue, "WVK_DISABLE_MULTI_QUEUE should disable dedicated transfer queue")
		testing.expect_value(t, caps.copy_texture_granularity, [3]u32{1, 1, 1})
	}
	testing.expect_value(t, get_supported_present_modes(device), Present_Modes{})
	testing.expect_value(t, get_present_mode(device), Present_Mode.Fifo)

	// Verify Buffer_Address_Map lock-free insert/resolve/remove/full-overflow/reuse directly.
	{
		test_map: Buffer_Address_Map
		recs: [64]^Buffer_Record
		for i in 0 ..< 64 {
			base := u64(0x1000_0000) + u64(i) * 0x10000
			recs[i] = buffer_map_insert(&test_map, base, 0x8000, u64(i + 1))
			testing.expect(t, recs[i] != nil, "buffer_map_insert should succeed up to 64 live heaps")
		}
		testing.expect(t, buffer_map_insert(&test_map, 0x9000_0000, 0x1000, 99) == nil, "65th buffer_map_insert should return nil")
		buf, off := buffer_map_resolve(&test_map, Gpu_Ptr{ptr = rawptr(uintptr(0x1000_0000 + 37 * 0x10000 + 0x1230)), size = 64})
		testing.expect_value(t, u64(buf), u64(38))
		testing.expect_value(t, off, u64(0x1230))
		buffer_map_remove(&test_map, recs[37])
		reused := buffer_map_insert(&test_map, 0x9000_0000, 0x1000, 99)
		testing.expect(t, reused != nil, "buffer_map_insert should reuse freed slot")
		buf2, off2 := buffer_map_resolve(&test_map, Gpu_Ptr{ptr = rawptr(uintptr(0x9000_0100)), size = 16})
		testing.expect_value(t, u64(buf2), u64(99))
		testing.expect_value(t, off2, u64(0x100))
		buffer_map_remove(&test_map, reused)
		for i in 0 ..< 64 {
			if i != 37 do buffer_map_remove(&test_map, recs[i])
		}
		testing.expect_value(t, test_map.count, u64(0))
	}

	// Verify create_gpu_heap + Mem_Ptr / Ptr(T) / Slice(T) helpers on .Cpu_Visible.
	gpu_heap, heap_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, heap_err, "create_gpu_heap (.Cpu_Visible)") do return
	testing.expect(t, gpu_heap.owner != nil, "gpu_heap.owner should be non-nil")
	testing.expect(t, gpu_heap.range.cpu != nil, "Cpu_Visible heap must have CPU mapping")
	testing.expect(t, gpu_heap.range.ptr != nil, "gpu_heap must have non-nil 64-bit BDA address")
	testing.expect_value(t, gpu_heap.range.size, u64(64 * 1024))
	testing.expect(t, (uintptr(gpu_heap.range.ptr) & 15) == 0, "gpu_heap BDA address should be 16-byte aligned")

	sub := mem_subrange(gpu_heap.range, 64, 512)
	testing.expect_value(t, sub.size, u64(512))
	testing.expect_value(t, uintptr(sub.ptr) - uintptr(gpu_heap.range.ptr), uintptr(64))
	testing.expect_value(t, uintptr(sub.cpu) - uintptr(gpu_heap.range.cpu), uintptr(64))

	adv := ptr_advance(sub, 32)
	testing.expect_value(t, adv.size, u64(480))
	testing.expect_value(t, uintptr(adv.ptr) - uintptr(sub.ptr), uintptr(32))

	p_u64 := mem_as_ptr(adv, u64, 0)
	p_u64.cpu^ = 0xCAFE_BABE_1234_5678
	testing.expect_value(t, p_u64.cpu^, u64(0xCAFE_BABE_1234_5678))
	testing.expect_value(t, p_u64.size, u64(size_of(u64)))
	testing.expect_value(t, p_u64.ptr, adv.ptr)

	s_u32 := mem_as_slice(adv, u32, 16, 16)
	testing.expect_value(t, slice_len(s_u32), 16)
	testing.expect_value(t, len(s_u32.cpu), 16)
	for i in 0 ..< 16 {
		s_u32.cpu[i] = u32(i * 10)
	}
	sub_s := subslice(s_u32, 4, 10)
	testing.expect_value(t, slice_len(sub_s), 6)
	testing.expect_value(t, len(sub_s.cpu), 6)
	testing.expect_value(t, sub_s.cpu[0], u32(40))
	testing.expect_value(t, sub_s.cpu[5], u32(90))
	testing.expect_value(t, uintptr(sub_s.ptr) - uintptr(s_u32.ptr), uintptr(4 * size_of(u32)))

	tail_s := subslice(s_u32, 12)
	testing.expect_value(t, slice_len(tail_s), 4)
	testing.expect_value(t, tail_s.cpu[0], u32(120))

	first_ptr := slice_to_ptr(sub_s)
	testing.expect_value(t, first_ptr.cpu^, u32(40))
	testing.expect_value(t, first_ptr.ptr, sub_s.ptr)
	testing.expect_value(t, first_ptr.size, u64(size_of(u32)))

	destroy_gpu_heap(gpu_heap)

	// Re-creating a Gpu_Heap should succeed cleanly after destruction.
	gpu_heap2, heap2_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, heap2_err, "second create_gpu_heap") do return
	defer destroy_gpu_heap(gpu_heap2)
	testing.expect(t, gpu_heap2.range.ptr != nil, "second gpu_heap should have valid BDA GPU address")

	// Verify .Gpu_Only heap with Slice(T) / subslice / slice_len / slice_to_ptr (cpu == nil).
	gpu_only, gpu_only_err := create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gpu_only_err, "create_gpu_heap (.Gpu_Only)") do return
	defer destroy_gpu_heap(gpu_only)
	testing.expect(t, gpu_only.range.cpu == nil, "Gpu_Only heap must have nil cpu pointer")
	testing.expect(t, gpu_only.range.ptr != nil, "Gpu_Only heap must have non-nil GPU address")

	gpu_slice := mem_as_slice(gpu_only.range, u32, 32, 64)
	testing.expect(t, gpu_slice.cpu == nil, "Gpu_Only Slice(T).cpu must be nil")
	testing.expect_value(t, slice_len(gpu_slice), 32)
	gpu_sub := subslice(gpu_slice, 8, 24)
	testing.expect(t, gpu_sub.cpu == nil, "Gpu_Only subslice.cpu must remain nil")
	testing.expect_value(t, slice_len(gpu_sub), 16)
	testing.expect_value(t, uintptr(gpu_sub.ptr) - uintptr(gpu_slice.ptr), uintptr(8 * size_of(u32)))
	gpu_elem := slice_to_ptr(gpu_sub)
	testing.expect(t, gpu_elem.cpu == nil, "Gpu_Only slice_to_ptr.cpu must be nil")
	testing.expect_value(t, gpu_elem.ptr, gpu_sub.ptr)
	testing.expect_value(t, gpu_elem.size, u64(size_of(u32)))

	// Verify create_texture_heap + get_texture_size_align + create_texture.
	tex_heap, tex_heap_err := create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, tex_heap_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	tex_desc := Texture_Desc{
		extent = {32, 32, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	}
	sa, sa_err := get_texture_size_align(device, tex_desc)
	if !expect_ok(t, sa_err, "get_texture_size_align") do return
	testing.expect(t, sa.size > 0 && sa.align > 0, "texture size and alignment should be > 0")

	tex, tex_err := create_texture(device, tex_desc, tex_heap, 0)
	if !expect_ok(t, tex_err, "create_texture") do return
	destroy_texture(tex)

	// Verify decoupled storage_capacity parameter.
	split_tex_heap, desc_err := create_texture_descriptor_heap(device, 8, 2)
	if !expect_ok(t, desc_err, "create_texture_descriptor_heap(8, 2)") do return
	defer destroy_texture_descriptor_heap(split_tex_heap)
	testing.expect_value(t, split_tex_heap.capacity, u32(8))
	testing.expect_value(t, split_tex_heap.storage_capacity, u32(2))
}

@(test)
test_error_union_and_formatting :: proc(t: ^testing.T) {
	buf: [512]byte
	testing.expect_value(t, format_error(nil, buf[:]), "")

	// Synthetic formatting checks for Vulkan_Error and runtime.Allocator_Error.
	vk_err_msg := format_error(Vulkan_Error{
		result     = .ERROR_OUT_OF_DEVICE_MEMORY,
		operation  = "vkAllocateMemory",
		byte_count = 4 * 1024 * 1024,
		location   = #location(),
	}, buf[:])
	testing.expect(t, strings.contains(vk_err_msg, "vkAllocateMemory"), "Vulkan_Error format should contain operation")
	testing.expect(t, strings.contains(vk_err_msg, "4.00 MiB"), "Vulkan_Error format should contain MiB size")
	testing.expect(t, strings.contains(vk_err_msg, "wvk_test.odin"), "Vulkan_Error format should contain file path")

	alloc_err_msg := format_error(Error(runtime.Allocator_Error.Out_Of_Memory), buf[:])
	testing.expect(t, strings.contains(alloc_err_msg, "Out_Of_Memory"), "Allocator_Error format should contain variant")

	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	caps := get_device_caps(device)

	// 1. Zero-sized GPU heap -> Allocation_Error{.Zero_Size}.
	zero_gpu, zero_gpu_err := create_gpu_heap(device, 0, .Gpu_Only)
	testing.expect(t, zero_gpu.owner == nil, "zero-sized Gpu_Heap must return zero handle")
	alloc_e, is_alloc := zero_gpu_err.(Allocation_Error)
	testing.expect(t, is_alloc, "expected Allocation_Error for zero-sized Gpu_Heap")
	if is_alloc {
		testing.expect_value(t, alloc_e.kind, Allocation_Error_Kind.Zero_Size)
		testing.expect(t, strings.has_suffix(alloc_e.location.file_path, "wvk_test.odin"), "error location should point to caller")
		msg := format_error(zero_gpu_err, buf[:])
		testing.expect(t, strings.contains(msg, "Zero_Size") && strings.contains(msg, "wvk_test.odin"), "formatted Allocation_Error should include kind and file")
	}

	// 2. Zero-sized Texture heap -> Allocation_Error{.Zero_Size}.
	zero_tex, zero_tex_err := create_texture_heap(device, 0)
	testing.expect(t, zero_tex.owner == nil, "zero-sized Texture_Heap must return zero handle")
	alloc_e2, is_alloc2 := zero_tex_err.(Allocation_Error)
	testing.expect(t, is_alloc2 && alloc_e2.kind == .Zero_Size, "expected Allocation_Error{.Zero_Size} for zero-sized Texture_Heap")

	// 3. Oversized texture & sampler descriptor heaps -> Unsupported_Error{.Descriptor_Limit_Exceeded}.
	over_tex, over_tex_err := create_texture_descriptor_heap(device, caps.max_sampled_descriptors + 1)
	testing.expect(t, over_tex == nil, "oversized texture descriptor heap must return nil")
	unsup_tex, is_unsup_tex := over_tex_err.(Unsupported_Error)
	testing.expect(t, is_unsup_tex && unsup_tex.reason == .Descriptor_Limit_Exceeded, "expected Descriptor_Limit_Exceeded for texture descriptor heap")

	over_smp, over_smp_err := create_sampler_descriptor_heap(device, caps.max_sampler_descriptors + 1)
	testing.expect(t, over_smp == nil, "oversized sampler descriptor heap must return nil")
	unsup_smp, is_unsup_smp := over_smp_err.(Unsupported_Error)
	testing.expect(t, is_unsup_smp && unsup_smp.reason == .Descriptor_Limit_Exceeded, "expected Descriptor_Limit_Exceeded for sampler descriptor heap")

	// 4. Incompatible texture placement (out-of-bounds offset on tiny heap) -> Allocation_Error{.Incompatible_Placement}.
	tiny_tex_heap, tiny_err := create_texture_heap(device, 4096)
	if !expect_ok(t, tiny_err, "create_texture_heap (4 KiB)") do return
	defer destroy_texture_heap(tiny_tex_heap)

	bad_tex, bad_tex_err := create_texture(device, {
		extent = {256, 256, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled},
	}, tiny_tex_heap, 0)
	testing.expect(t, bad_tex == nil, "texture exceeding Texture_Heap bounds must fail")
	place_e, is_place := bad_tex_err.(Allocation_Error)
	testing.expect(t, is_place && place_e.kind == .Incompatible_Placement, "expected Allocation_Error{.Incompatible_Placement}")
	if is_place {
		testing.expect(t, place_e.requested_bytes > 4096, "requested_bytes should reflect image memory requirement")
	}

	// 5. Headless swapchain operations -> Unsupported_Error.
	pm_err := set_present_mode(device, .Fifo)
	pm_u, is_pm_u := pm_err.(Unsupported_Error)
	testing.expect(t, is_pm_u && pm_u.reason == .Present_Mode_Unsupported, "headless set_present_mode must return Present_Mode_Unsupported")
	if is_pm_u {
		msg := format_error(pm_err, buf[:])
		testing.expect(t, strings.contains(msg, "Present_Mode_Unsupported"), "formatted Unsupported_Error should include reason")
	}

	fmt_err := set_swapchain_format(device, .Bgra8_Srgb, .Srgb)
	fmt_u, is_fmt_u := fmt_err.(Unsupported_Error)
	testing.expect(t, is_fmt_u && fmt_u.reason == .Surface_Configuration, "headless set_swapchain_format must return Surface_Configuration")

	// 6. Verify swapchain_delete_queue_push returns nil (never Error(Allocator_Error.None)).
	{
		dq: Swapchain_Delete_Queue
		init_err := queue.init(&dq, 0)
		testing.expect_value(t, init_err, runtime.Allocator_Error.None)
		defer queue.destroy(&dq)
		push_err := swapchain_delete_queue_push(&dq, 1, vk.SwapchainKHR(1), vk.ImageView(1))
		testing.expect(t, push_err == nil, "swapchain_delete_queue_push must return nil Error on success")
	}
}

@(test)
test_tracking_allocator_caller_location :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	tracked_alloc := mem.tracking_allocator(&track)

	{
		device, err := create_device({timestamp_query_count = 32}, allocator = tracked_alloc)
		if !expect_ok(t, err, "create_device (tracked)") do return
		defer destroy_device(device)

		// Verify live allocation carries exact user #caller_location (wvk_test.odin + exact line).
		sem_line := i32(#line + 1)
		sem, sem_err := create_timeline_semaphore(device)
		if !expect_ok(t, sem_err, "create_timeline_semaphore") do return

		heap_line := i32(#line + 1)
		gpu_heap, heap_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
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

		tex_heap, th_err := create_texture_heap(device, 4 * 1024 * 1024)
		if !expect_ok(t, th_err, "create_texture_heap") do return
		defer destroy_texture_heap(tex_heap)

		tex, tex_err := create_texture(device, {
			extent = {16, 16, 1},
			format = .Rgba8_Unorm,
			usage  = {.Color_Attachment, .Sampled},
		}, tex_heap, 0)
		if !expect_ok(t, tex_err, "create_texture") do return
		defer destroy_texture(tex)

		view, view_err := create_render_view(tex)
		if !expect_ok(t, view_err, "create_render_view") do return
		defer destroy_render_view(view)

		tdh, tdh_err := create_texture_descriptor_heap(device, 8, 4)
		if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
		defer destroy_texture_descriptor_heap(tdh)

		sdh, sdh_err := create_sampler_descriptor_heap(device, 4)
		if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
		defer destroy_sampler_descriptor_heap(sdh)

		if !expect_ok(t, write_texture_descriptor(tdh, 0, tex, .Sampled), "write_texture_descriptor") do return
		if !expect_ok(t, write_sampler_descriptor(sdh, 0, {}), "write_sampler_descriptor") do return

		cpso, cpso_err := create_compute_pso(device, {
			code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
			entry_point = "computeMain",
		})
		if !expect_ok(t, cpso_err, "create_compute_pso") do return
		defer destroy_pso(cpso)

		gpso, gpso_err := create_graphics_pso(device, {
			vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
			fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
			color_targets = {{format = .Rgba8_Unorm}},
		})
		if !expect_ok(t, gpso_err, "create_graphics_pso") do return
		defer destroy_pso(gpso)

		pool, pool_err := create_command_pool(device, .Main, allocator = tracked_alloc)
		if !expect_ok(t, pool_err, "create_command_pool") do return
		defer destroy_command_pool(pool)

		cmd, cmd_err := begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands") do return
		initialize_texture(cmd, tex)
		if !expect_ok(t, end_commands(cmd), "end_commands") do return

		pt := Timeline_Point{semaphore = sem, value = 1}
		if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
		if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return
		if !expect_ok(t, reset_command_pool(pool), "reset_command_pool") do return

		destroy_gpu_heap(gpu_heap)
		destroy_timeline_semaphore(sem)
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
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	compute_pso, cpso_err := create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer destroy_pso(compute_pso)

	graphics_pso, gpso_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer destroy_pso(graphics_pso)

	data_heap, data_err := create_gpu_heap(device, 1024 * 1024, .Cpu_Visible)
	if !expect_ok(t, data_err, "create_gpu_heap (data)") do return
	defer destroy_gpu_heap(data_heap)

	readback_heap, rb_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback_heap)

	tex_heap, th_err := create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	tex_desc_heap, tdh_err := create_texture_descriptor_heap(device, 8)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer destroy_texture_descriptor_heap(tex_desc_heap)

	smp_desc_heap, sdh_err := create_sampler_descriptor_heap(device, 4)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer destroy_sampler_descriptor_heap(smp_desc_heap)

	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	pool, pool_err := create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)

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
	defer destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer destroy_texture(sampled_tex)

	color_tex, col_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, col_err, "create color_tex") do return
	defer destroy_texture(color_tex)

	color_view, view_err := create_render_view(color_tex)
	if !expect_ok(t, view_err, "create_render_view") do return
	defer destroy_render_view(color_view)

	// Exercise write and slot overwrite for both texture and sampler heaps.
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 0, storage_tex, .Storage), "write tex 0") do return
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 1, storage_tex, .Storage), "write tex 1") do return
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 2, sampled_tex, .Sampled), "write tex 2") do return
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 0, sampled_tex, .Sampled), "overwrite tex 0") do return

	if !expect_ok(t, write_sampler_descriptor(smp_desc_heap, 0, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
	}), "write smp 0") { return }
	if !expect_ok(t, write_sampler_descriptor(smp_desc_heap, 2, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
	}), "write smp 2") { return }
	if !expect_ok(t, write_sampler_descriptor(smp_desc_heap, 0, {min_filter = .Linear, mag_filter = .Linear}), "overwrite smp 0") do return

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
		storage_slot = 1,
		sampler_slot = 2,
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_values := test_alloc_slice(&rb_cursor, u32, PIXEL_COUNT)

	// Record compute + offscreen graphics render pass + readback on .Main.
	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	initialize_texture(cmd, storage_tex)
	initialize_texture(cmd, sampled_tex)
	initialize_texture(cmd, color_tex)

	copy_memory_to_texture(cmd, upload_pixels, sampled_tex)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	set_texture_descriptor_heap(cmd, tex_desc_heap)
	bind_pso(cmd, compute_pso)
	dispatch(cmd, compute_root, {1, 1, 1})

	barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Transfer, .Host}, {.Shader_Read, .Transfer_Read, .Host_Read})
	copy_memory(cmd, values, rb_values)

	set_sampler_descriptor_heap(cmd, smp_desc_heap)
	begin_render_pass(cmd, {
		colors = {{
			render_view = color_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.0, 0.0, 0.0, 1.0},
		}},
	})
	bind_pso(cmd, graphics_pso)
	draw_indexed(cmd, gfx_root, index_slice)
	end_render_pass(cmd)

	barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, color_tex, rb_pixels)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, end_commands(cmd), "end_commands") do return

	point := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = point}, .Main), "submit") do return
	if !expect_ok(t, wait_timeline(point), "wait_timeline") do return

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
	for words in shaders {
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

@(private = "file")
g_worker_errors: i32

@(private = "file")
record_worker_error :: proc(err: Error) {
	if err == nil do return
	intrinsics.atomic_add(&g_worker_errors, 1)
	buf: [512]byte
	fmt.eprintfln("[wvk worker error] %s", format_error(err, buf[:]))
}

@(private = "file")
Descriptor_Worker_Args :: struct {
	tex_heap:     ^Texture_Descriptor_Heap,
	smp_heap:     ^Sampler_Descriptor_Heap,
	storage_tex:  ^Texture,
	sampled_tex:  ^Texture,
	tex_base:     u32,
	smp_base:     u32,
	write_target: bool,
}

@(private = "file")
descriptor_writer_worker :: proc(args: Descriptor_Worker_Args) {
	for iter in 0 ..< 16 {
		for offset: u32 = 0; offset < 4; offset += 1 {
			tex := args.sampled_tex
			kind := Texture_Descriptor_Type.Sampled
			if args.write_target && offset == 2 {
				tex = args.storage_tex
				kind = .Storage
			}
			record_worker_error(write_texture_descriptor(args.tex_heap, args.tex_base + offset, tex, kind))
			record_worker_error(write_sampler_descriptor(args.smp_heap, args.smp_base + (offset & 1), {
				min_filter = .Nearest if (iter & 1) == 0 else .Linear,
				mag_filter = .Nearest if (iter & 1) == 0 else .Linear,
			}))
		}
	}
}

@(private = "file")
Concurrent_Submit_Args :: struct {
	device:   ^Device,
	queue:    Queue,
	timeline: ^Timeline_Semaphore,
	base_val: u64,
}

@(private = "file")
concurrent_submit_worker :: proc(args: Concurrent_Submit_Args) {
	pool, err := create_command_pool(args.device, args.queue)
	if err != nil {
		record_worker_error(err)
		return
	}
	defer destroy_command_pool(pool)

	for iter: u64 = 0; iter < 8; iter += 1 {
		cmd, b_err := begin_commands(pool)
		if b_err != nil {
			record_worker_error(b_err)
			return
		}
		if e_err := end_commands(cmd); e_err != nil {
			record_worker_error(e_err)
			return
		}
		pt := Timeline_Point{semaphore = args.timeline, value = args.base_val + iter}
		if s_err := submit(args.device, {commands = {cmd}, completion = pt}, args.queue); s_err != nil {
			record_worker_error(s_err)
			return
		}
		if w_err := wait_timeline(pt); w_err != nil {
			record_worker_error(w_err)
			return
		}
		if r_err := reset_command_pool(pool); r_err != nil {
			record_worker_error(r_err)
			return
		}
	}
}

@(test)
test_queues_and_cross_queue_timeline :: proc(t: ^testing.T) {
	intrinsics.atomic_store(&g_worker_errors, 0)

	device, err := create_device({timestamp_query_count = 64})
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	caps := get_device_caps(device)
	testing.expect(t, len(caps.device_name) > 0, "device_name should be non-empty")
	when WVK_DISABLE_MULTI_QUEUE {
		testing.expect(t, !caps.has_dedicated_compute_queue, "WVK_DISABLE_MULTI_QUEUE must disable dedicated compute queue")
		testing.expect(t, !caps.has_dedicated_transfer_queue, "WVK_DISABLE_MULTI_QUEUE must disable dedicated transfer queue")
		testing.expect_value(t, caps.copy_texture_granularity, [3]u32{1, 1, 1})
	}

	compute_pso, cpso_err := create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer destroy_pso(compute_pso)

	staging_heap, sh_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (staging)") do return
	defer destroy_gpu_heap(staging_heap)

	gpu_heap, gh_err := create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (gpu_only)") do return
	defer destroy_gpu_heap(gpu_heap)

	readback_heap, rb_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback_heap)

	tex_heap, th_err := create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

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
	defer destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer destroy_texture(sampled_tex)

	tex_desc_heap, tdh_err := create_texture_descriptor_heap(device, 16)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer destroy_texture_descriptor_heap(tex_desc_heap)

	smp_desc_heap, sdh_err := create_sampler_descriptor_heap(device, 8)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer destroy_sampler_descriptor_heap(smp_desc_heap)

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

	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	transfer_pool, tp_err := create_command_pool(device, .Transfer)
	if !expect_ok(t, tp_err, "create_command_pool (.Transfer)") do return
	defer destroy_command_pool(transfer_pool)

	compute_pool, cp_err := create_command_pool(device, .Compute)
	if !expect_ok(t, cp_err, "create_command_pool (.Compute)") do return
	defer destroy_command_pool(compute_pool)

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
	cmd_upload, u_err := begin_commands(transfer_pool)
	if !expect_ok(t, u_err, "begin_commands (upload)") do return
	initialize_texture(cmd_upload, storage_tex)
	copy_memory(cmd_upload, src_values, gpu_values)
	if !expect_ok(t, end_commands(cmd_upload), "end_commands (upload)") do return
	if !expect_ok(t, submit(device, {
		commands   = {cmd_upload},
		completion = {semaphore = timeline, value = 1},
	}, .Transfer), "submit (.Transfer upload)") { return }

	// Stage 2 (.Compute): wait for upload, run compute shader on Gpu_Only buffer & storage_tex.
	cmd_compute, c_err := begin_commands(compute_pool)
	if !expect_ok(t, c_err, "begin_commands (compute)") do return
	set_texture_descriptor_heap(cmd_compute, tex_desc_heap)
	bind_pso(cmd_compute, compute_pso)
	dispatch(cmd_compute, compute_root.gpu, {1, 1, 1})
	if !expect_ok(t, end_commands(cmd_compute), "end_commands (compute)") do return
	if !expect_ok(t, submit(device, {
		commands   = {cmd_compute},
		waits      = {{semaphore = timeline, value = 1}},
		completion = {semaphore = timeline, value = 2},
	}, .Compute), "submit (.Compute)") { return }

	// Stage 3 (.Transfer): wait for compute, copy both buffer and whole-mip texture to Readback heap.
	cmd_readback, r_err := begin_commands(transfer_pool)
	if !expect_ok(t, r_err, "begin_commands (readback)") do return
	copy_memory(cmd_readback, gpu_values, rb_values)
	copy_texture_to_memory(cmd_readback, storage_tex, rb_pixels.gpu)
	barrier(cmd_readback, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, end_commands(cmd_readback), "end_commands (readback)") do return
	if !expect_ok(t, submit(device, {
		commands   = {cmd_readback},
		waits      = {{semaphore = timeline, value = 2}},
		completion = {semaphore = timeline, value = 3},
	}, .Transfer), "submit (.Transfer readback)") { return }

	if !expect_ok(t, wait_timeline({semaphore = timeline, value = 3}), "wait_timeline") do return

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
	sem_a, sa_err := create_timeline_semaphore(device)
	if !expect_ok(t, sa_err, "create_timeline_semaphore (a)") do return
	defer destroy_timeline_semaphore(sem_a)
	sem_b, sb_err := create_timeline_semaphore(device)
	if !expect_ok(t, sb_err, "create_timeline_semaphore (b)") do return
	defer destroy_timeline_semaphore(sem_b)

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
	device: ^Device,
}

@(private = "file")
heap_churn_worker :: proc(args: Heap_Churn_Worker_Args) {
	for _ in 0 ..< 32 {
		h, err := create_gpu_heap(args.device, 4096, .Cpu_Visible)
		if err != nil {
			record_worker_error(err)
			continue
		}
		destroy_gpu_heap(h)
	}
}

@(test)
test_audit_compliance_and_concurrency :: proc(t: ^testing.T) {
	intrinsics.atomic_store(&g_worker_errors, 0)

	device, err := create_device({timestamp_query_count = 32})
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	compute_pso, cpso_err := create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer destroy_pso(compute_pso)

	graphics_pso, gpso_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer destroy_pso(graphics_pso)

	data_heap, dh_err := create_gpu_heap(device, 128 * 1024, .Cpu_Visible)
	if !expect_ok(t, dh_err, "create_gpu_heap (data)") do return
	defer destroy_gpu_heap(data_heap)

	readback_heap, rb_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback_heap)

	tex_heap, th_err := create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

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
	defer destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer destroy_texture(sampled_tex)

	color_tex, col_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, col_err, "create color_tex") do return
	defer destroy_texture(color_tex)

	color_view, view_err := create_render_view(color_tex)
	if !expect_ok(t, view_err, "create_render_view") do return
	defer destroy_render_view(color_view)

	// Write .Storage AND .Sampled at the EXACT same index 0 — binding 1 must NOT be invalidated.
	tex_desc_heap, tdh_err := create_texture_descriptor_heap(device, 8, 4)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer destroy_texture_descriptor_heap(tex_desc_heap)
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 0, storage_tex, .Storage), "write storage 0") do return
	if !expect_ok(t, write_texture_descriptor(tex_desc_heap, 0, sampled_tex, .Sampled), "write sampled 0") do return

	// Anisotropic sampler clamped to device maxSamplerAnisotropy.
	smp_desc_heap, sdh_err := create_sampler_descriptor_heap(device, 4)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer destroy_sampler_descriptor_heap(smp_desc_heap)
	if !expect_ok(t, write_sampler_descriptor(smp_desc_heap, 0, {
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
		storage_slot = 0, // Same index 0 as sampled_slot!
		width        = TEX_W,
		height       = TEX_H,
	}
	gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
	gfx_root.cpu^ = {
		vertices     = verts.ptr,
		sampled_slot = 0, // Binding 0 [0]
		storage_slot = 0, // Binding 1 [0] — must still be alive!
		sampler_slot = 0,
	}

	rb_cursor := Test_Linear_Cursor{mem = readback_heap.range}
	rb_pixels := test_alloc_slice(&rb_cursor, [4]u8, PIXEL_COUNT)
	rb_values := test_alloc_slice(&rb_cursor, u32, PIXEL_COUNT)

	pool, pool_err := create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)
	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	// Exercise concurrent create/destroy_gpu_heap while recording buffer_map_resolve commands.
	churn_thread := thread.create_and_start_with_poly_data(Heap_Churn_Worker_Args{device = device}, heap_churn_worker)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return
	ts_start, ts_end: u64
	write_timestamp(cmd, &ts_start)
	initialize_texture(cmd, storage_tex)
	initialize_texture(cmd, sampled_tex)
	initialize_texture(cmd, color_tex)
	copy_memory_to_texture(cmd, upload_pixels.gpu, sampled_tex)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	set_texture_descriptor_heap(cmd, tex_desc_heap)
	set_sampler_descriptor_heap(cmd, smp_desc_heap)
	bind_pso(cmd, compute_pso)
	dispatch(cmd, compute_root.gpu, {1, 1, 1})

	barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Transfer}, {.Shader_Read, .Transfer_Read})
	for _ in 0 ..< 16 {
		copy_memory(cmd, values, rb_values)
	}

	begin_render_pass(cmd, {
		colors = {{
			render_view = color_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.0, 0.0, 0.0, 1.0},
		}},
	})
	bind_pso(cmd, graphics_pso)
	draw_indexed(cmd, gfx_root.gpu, index_slice)
	end_render_pass(cmd)

	barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, color_tex, rb_pixels.gpu)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	write_timestamp(cmd, &ts_end)
	if !expect_ok(t, end_commands(cmd), "end_commands") do return

	thread.join(churn_thread)
	thread.destroy(churn_thread)
	testing.expect_value(t, intrinsics.atomic_load(&g_worker_errors), i32(0))

	if !expect_ok(t, submit(device, {commands = {cmd}, completion = {semaphore = timeline, value = 1}}, .Main), "submit") do return
	if !expect_ok(t, wait_timeline({semaphore = timeline, value = 1}), "wait_timeline") do return
	if !expect_ok(t, read_timestamps(pool), "read_timestamps") do return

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
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	upload_heap, uh_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, uh_err, "create_gpu_heap (upload)") do return
	defer destroy_gpu_heap(upload_heap)

	readback_heap, rb_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rb_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback_heap)

	tex_heap, th_err := create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	src_tex, s_err := test_place_texture(&tex_cursor, {
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, s_err, "create src_tex") do return
	defer destroy_texture(src_tex)

	dst_tex, d_err := test_place_texture(&tex_cursor, {
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, d_err, "create dst_tex") do return
	defer destroy_texture(dst_tex)

	sub_tex, sub_err := test_place_texture(&tex_cursor, {
		extent = {2, 2, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination},
	})
	if !expect_ok(t, sub_err, "create sub_tex") do return
	defer destroy_texture(sub_tex)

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
	pool, pool_err := create_command_pool(device, .Transfer)
	if !expect_ok(t, pool_err, "create_command_pool (.Transfer)") do return
	defer destroy_command_pool(pool)

	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	initialize_texture(cmd, src_tex)
	initialize_texture(cmd, dst_tex)
	initialize_texture(cmd, sub_tex)

	copy_memory_to_texture(cmd, src_pixels, src_tex)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})

	// Full copy src_tex -> dst_tex, plus 2x2 subregion copy from (2, 1) -> sub_tex (0, 0).
	copy_texture(cmd, src_tex, dst_tex)
	copy_texture(cmd, src_tex, sub_tex, {
		src_offset = {2, 1, 0},
		extent     = {2, 2, 1},
	})
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})

	copy_texture_to_memory(cmd, dst_tex, rb_full)
	copy_texture_to_memory(cmd, sub_tex, rb_sub)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, end_commands(cmd), "end_commands") do return
	pt := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Transfer), "submit (.Transfer)") do return
	if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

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
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	caps := get_device_caps(device)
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
	lines_pso, lines_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {topology = .Lines, cull = .None},
	})
	if !expect_ok(t, lines_err, "create_graphics_pso (.Lines)") do return
	destroy_pso(lines_pso)

	points_pso, points_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_POINTS_VS_SPV_WORDS), entry_point = "pointVertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {topology = .Points, cull = .None},
	})
	if !expect_ok(t, points_err, "create_graphics_pso (.Points)") do return
	destroy_pso(points_pso)

	// 2. Fill_Mode.Wireframe and depth_clamp: succeed when supported, return Unsupported_Error{.Feature_Unsupported} otherwise.
	wire_pso, wire_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {fill_mode = .Wireframe, cull = .None},
	})
	if caps.fill_mode_non_solid {
		if !expect_ok(t, wire_err, "create_graphics_pso (.Wireframe)") do return
		destroy_pso(wire_pso)
	} else {
		testing.expect(t, wire_pso == nil, "Wireframe PSO must fail when fill_mode_non_solid == false")
		ue, is_u := wire_err.(Unsupported_Error)
		testing.expect(t, is_u && ue.reason == .Feature_Unsupported, "expected Unsupported_Error{.Feature_Unsupported} for Wireframe")
	}

	clamp_pso, clamp_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {depth_clamp = true, cull = .None},
	})
	if caps.depth_clamp {
		if !expect_ok(t, clamp_err, "create_graphics_pso (depth_clamp)") do return
		destroy_pso(clamp_pso)
	} else {
		testing.expect(t, clamp_pso == nil, "depth_clamp PSO must fail when depth_clamp == false")
		ue, is_u := clamp_err.(Unsupported_Error)
		testing.expect(t, is_u && ue.reason == .Feature_Unsupported, "expected Unsupported_Error{.Feature_Unsupported} for depth_clamp")
	}

	// 3. draw_indirect_count & draw_indexed_indirect_count (non-zero count draws, zero count skips).
	if !caps.draw_indirect_count {
		return
	}

	compute_pso, cpso_err := create_compute_pso(device, {
		code        = slice.to_bytes(TEST_SHADER_CS_SPV_WORDS),
		entry_point = "computeMain",
	})
	if !expect_ok(t, cpso_err, "create_compute_pso") do return
	defer destroy_pso(compute_pso)

	graphics_pso, gpso_err := create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TEST_SHADER_VS_SPV_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TEST_SHADER_FS_SPV_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if !expect_ok(t, gpso_err, "create_graphics_pso") do return
	defer destroy_pso(graphics_pso)

	data_heap, dh_err := create_gpu_heap(device, 256 * 1024, .Cpu_Visible)
	if !expect_ok(t, dh_err, "create_gpu_heap (data)") do return
	defer destroy_gpu_heap(data_heap)

	rb_heap, rbh_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rbh_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(rb_heap)

	tex_heap, th_err := create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	TEX_W :: 4
	TEX_H :: 4
	PIXEL_COUNT :: TEX_W * TEX_H

	tex_cursor := Test_Texture_Cursor{device = device, heap = tex_heap}
	storage_tex, st_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Storage},
	})
	if !expect_ok(t, st_err, "create storage_tex") do return
	defer destroy_texture(storage_tex)

	sampled_tex, smp_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Sampled, .Transfer_Destination},
	})
	if !expect_ok(t, smp_err, "create sampled_tex") do return
	defer destroy_texture(sampled_tex)

	color_non_idx, c0_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c0_err, "create color_non_idx") do return
	defer destroy_texture(color_non_idx)

	color_idx, c1_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c1_err, "create color_idx") do return
	defer destroy_texture(color_idx)

	color_zero, c2_err := test_place_texture(&tex_cursor, {
		extent = {TEX_W, TEX_H, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if !expect_ok(t, c2_err, "create color_zero") do return
	defer destroy_texture(color_zero)

	view_non_idx, v0_err := create_render_view(color_non_idx)
	if !expect_ok(t, v0_err, "create_render_view (non_idx)") do return
	defer destroy_render_view(view_non_idx)

	view_idx, v1_err := create_render_view(color_idx)
	if !expect_ok(t, v1_err, "create_render_view (idx)") do return
	defer destroy_render_view(view_idx)

	view_zero, v2_err := create_render_view(color_zero)
	if !expect_ok(t, v2_err, "create_render_view (zero)") do return
	defer destroy_render_view(view_zero)

	tdh, tdh_err := create_texture_descriptor_heap(device, 4, 4)
	if !expect_ok(t, tdh_err, "create_texture_descriptor_heap") do return
	defer destroy_texture_descriptor_heap(tdh)
	if !expect_ok(t, write_texture_descriptor(tdh, 0, sampled_tex, .Sampled), "write sampled 0") do return
	if !expect_ok(t, write_texture_descriptor(tdh, 0, storage_tex, .Storage), "write storage 0") do return

	sdh, sdh_err := create_sampler_descriptor_heap(device, 2)
	if !expect_ok(t, sdh_err, "create_sampler_descriptor_heap") do return
	defer destroy_sampler_descriptor_heap(sdh)
	if !expect_ok(t, write_sampler_descriptor(sdh, 0, {min_filter = .Nearest, mag_filter = .Nearest}), "write sampler 0") do return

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
		storage_slot = 0,
		width        = TEX_W,
		height       = TEX_H,
	}
	gfx_root := test_alloc_ptr(&data_cursor, Test_Graphics_Root)
	gfx_root.cpu^ = {
		vertices     = verts.ptr,
		sampled_slot = 0,
		storage_slot = 0,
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

	pool, pool_err := create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)
	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	initialize_texture(cmd, storage_tex)
	initialize_texture(cmd, sampled_tex)
	initialize_texture(cmd, color_non_idx)
	initialize_texture(cmd, color_idx)
	initialize_texture(cmd, color_zero)

	copy_memory_to_texture(cmd, upload_pixels, sampled_tex)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute, .Fragment}, {.Shader_Read, .Descriptor_Read})

	set_texture_descriptor_heap(cmd, tdh)
	set_sampler_descriptor_heap(cmd, sdh)
	bind_pso(cmd, compute_pso)
	dispatch(cmd, compute_root, {1, 1, 1})
	barrier(cmd, {.Compute}, {.Shader_Write}, {.Fragment, .Indirect}, {.Shader_Read, .Indirect_Read})

	// Pass A: non-indexed draw_indirect_count with count = 1.
	begin_render_pass(cmd, {
		colors = {{render_view = view_non_idx, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	bind_pso(cmd, graphics_pso)
	draw_indirect_count(cmd, gfx_root, draw_cmds, count_one, 2)
	end_render_pass(cmd)

	// Pass B: indexed draw_indexed_indirect_count (Slice overload) with count = 1.
	begin_render_pass(cmd, {
		colors = {{render_view = view_idx, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	bind_pso(cmd, graphics_pso)
	draw_indexed_indirect_count(cmd, gfx_root, index_slice, idx_cmds, count_one, 2)
	end_render_pass(cmd)

	// Pass C: draw_indexed_indirect_count with count = 0 -> must leave clear color untouched.
	begin_render_pass(cmd, {
		colors = {{render_view = view_zero, load = .Clear, store = .Store, clear = {0, 0, 0, 1}}},
	})
	bind_pso(cmd, graphics_pso)
	draw_indexed_indirect_count(cmd, gfx_root, index_slice, idx_cmds, count_zero, 2)
	end_render_pass(cmd)

	barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, color_non_idx, rb_non_idx)
	copy_texture_to_memory(cmd, color_idx, rb_idx)
	copy_texture_to_memory(cmd, color_zero, rb_zero)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})

	if !expect_ok(t, end_commands(cmd), "end_commands") do return
	pt := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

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
	bump:        ^Bump_Allocator,
	worker_id:   u32,
	alloc_count: int,
	succeeded:   ^i32,
	out_offsets: []uintptr,
}

@(private = "file")
bump_atomic_worker :: proc(args: Bump_Atomic_Worker_Args) {
	base := uintptr(args.bump.range.ptr)
	for i in 0 ..< args.alloc_count {
		s, err := bump_allocate_atomic(args.bump, u32, 4)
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

	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	// 1. Typed single Ptr, Slice, raw Mem_Ptr, alignment, error handling, reset.
	cpu_heap, ch_err := create_gpu_heap(device, 4096, .Cpu_Visible)
	if !expect_ok(t, ch_err, "create_gpu_heap (.Cpu_Visible)") do return
	defer destroy_gpu_heap(cpu_heap)

	bump := Bump_Allocator{range = cpu_heap.range}

	raw_m, raw_err := bump_allocate(&bump, 20)
	if !expect_ok(t, raw_err, "bump_allocate (bytes)") do return
	testing.expect_value(t, raw_m.size, u64(20))
	testing.expect_value(t, bump.offset, u64(32)) // 16-byte aligned

	p, p_err := bump_allocate(&bump, Test_Compute_Root)
	if !expect_ok(t, p_err, "bump_allocate (Ptr)") do return
	testing.expect_value(t, uintptr(p.ptr) - uintptr(cpu_heap.range.ptr), uintptr(32))
	testing.expect_value(t, p.size, u64(size_of(Test_Compute_Root)))
	p.cpu^ = {count = 42, width = 8, height = 8}
	testing.expect_value(t, p.cpu.count, u32(42))

	s, s_err := bump_allocate(&bump, u32, 8)
	if !expect_ok(t, s_err, "bump_allocate (Slice)") do return
	testing.expect_value(t, slice_len(s), 8)
	testing.expect_value(t, len(s.cpu), 8)
	for i in 0 ..< 8 do s.cpu[i] = u32(i + 1)

	// Zero-size & Out_Of_Space errors must return Allocation_Error without mutating offset.
	saved_offset := bump.offset
	_, z1_err := bump_allocate(&bump, 0)
	ze1, is_ze1 := z1_err.(Allocation_Error)
	testing.expect(t, is_ze1 && ze1.kind == .Zero_Size, "bump_allocate(0) must return Allocation_Error{.Zero_Size}")

	_, z2_err := bump_allocate(&bump, u32, 0)
	ze2, is_ze2 := z2_err.(Allocation_Error)
	testing.expect(t, is_ze2 && ze2.kind == .Zero_Size, "bump_allocate(u32, 0) must return Allocation_Error{.Zero_Size}")

	_, oom_err := bump_allocate(&bump, 8192)
	oe, is_oe := oom_err.(Allocation_Error)
	testing.expect(t, is_oe && oe.kind == .Out_Of_Space, "oversized bump_allocate must return Allocation_Error{.Out_Of_Space}")
	testing.expect_value(t, bump.offset, saved_offset)

	// Reset reclaims entire range.
	bump_reset(&bump)
	testing.expect_value(t, bump.offset, u64(0))
	full_m, full_err := bump_allocate(&bump, 4096)
	if !expect_ok(t, full_err, "bump_allocate (full after reset)") do return
	testing.expect_value(t, full_m.size, u64(4096))

	// 2. .Gpu_Only Bump_Allocator (cpu == nil, slice_len works).
	gpu_heap, gh_err := create_gpu_heap(device, 4096, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (.Gpu_Only)") do return
	defer destroy_gpu_heap(gpu_heap)

	gpu_bump := Bump_Allocator{range = gpu_heap.range}
	gs, gs_err := bump_allocate(&gpu_bump, u32, 16)
	if !expect_ok(t, gs_err, "bump_allocate (.Gpu_Only slice)") do return
	testing.expect(t, gs.cpu == nil, "Gpu_Only bump slice cpu must be nil")
	testing.expect_value(t, slice_len(gs), 16)

	// 3. Multi-threaded lock-free bump_allocate_atomic: 4 workers x 32 slices of 16 bytes = 2048 bytes.
	bump_reset(&bump)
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

	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	// 1. Coalescing, error reporting, safe free, reset, and Tracking_Allocator caller location.
	small_heap, sh_err := create_gpu_heap(device, 1024, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (1 KiB)") do return
	defer destroy_gpu_heap(small_heap)

	{
		init_line := i32(#line + 1)
		halloc, init_err := heap_allocator_init(small_heap.range, 16, allocator = tracked_alloc)
		if !expect_ok(t, init_err, "heap_allocator_init") do return
		defer heap_allocator_destroy(&halloc)

		found_loc := false
		for _, entry in track.allocation_map {
			if strings.has_suffix(entry.location.file_path, "wvk_test.odin") && entry.location.line == init_line {
				found_loc = true
				break
			}
		}
		testing.expect(t, found_loc, "Tracking_Allocator should attribute Heap_Allocator metadata to caller line")

		a, a_err := heap_allocate(&halloc, 256)
		b, b_err := heap_allocate(&halloc, 512)
		c, c_err := heap_allocate(&halloc, 256)
		if !expect_ok(t, a_err, "heap_allocate A") do return
		if !expect_ok(t, b_err, "heap_allocate B") do return
		if !expect_ok(t, c_err, "heap_allocate C") do return

		// Heap is now 100% full (256 + 512 + 256 == 1024).
		d, d_err := heap_allocate(&halloc, 16)
		de, is_de := d_err.(Allocation_Error)
		testing.expect(t, is_de && de.kind == .Out_Of_Space, "full Heap_Allocator must return Allocation_Error{.Out_Of_Space}")
		testing.expect_value(t, d.token, HEAP_ALLOCATION_INVALID_TOKEN)

		// Safe no-op free on failed and zero-initialized handles.
		heap_free(&halloc, &d)
		zero_ptr: Heap_Ptr(u32)
		heap_free(&halloc, &zero_ptr)

		// Free A, C, then B -> must coalesce all three into a single 1024-byte free block.
		heap_free(&halloc, &a)
		heap_free(&halloc, &a) // idempotent double-free guard
		heap_free(&halloc, &c)
		heap_free(&halloc, &b)

		whole, w_err := heap_allocate(&halloc, 1024)
		if !expect_ok(t, w_err, "heap_allocate (full coalesced 1024 bytes)") do return
		testing.expect_value(t, whole.size, u64(1024))
		heap_free(&halloc, &whole)

		// Zero-size error checks.
		_, zb_err := heap_allocate(&halloc, 0)
		zbe, is_zbe := zb_err.(Allocation_Error)
		testing.expect(t, is_zbe && zbe.kind == .Zero_Size, "heap_allocate(0) must return Allocation_Error{.Zero_Size}")

		_, zs_err := heap_allocate(&halloc, u32, 0)
		zse, is_zse := zs_err.(Allocation_Error)
		testing.expect(t, is_zse && zse.kind == .Zero_Size, "heap_allocate(u32, 0) must return Allocation_Error{.Zero_Size}")

		// heap_reset reclaims everything cleanly.
		p1, p1_err := heap_allocate(&halloc, u64)
		if !expect_ok(t, p1_err, "heap_allocate (u64)") do return
		p1.cpu^ = 0x11223344
		heap_reset(&halloc)
		p2, p2_err := heap_allocate(&halloc, 1024)
		if !expect_ok(t, p2_err, "heap_allocate (1024 after reset)") do return
		heap_free(&halloc, &p2)
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)

	// 2. End-to-end GPU copy using Heap_Slice(u32) on .Cpu_Visible, .Gpu_Only, and .Readback.
	cpu_heap, ch_err := create_gpu_heap(device, 64 * 1024, .Cpu_Visible)
	if !expect_ok(t, ch_err, "create_gpu_heap (cpu)") do return
	defer destroy_gpu_heap(cpu_heap)
	gpu_heap, gh_err := create_gpu_heap(device, 64 * 1024, .Gpu_Only)
	if !expect_ok(t, gh_err, "create_gpu_heap (gpu)") do return
	defer destroy_gpu_heap(gpu_heap)
	rb_heap, rbh_err := create_gpu_heap(device, 64 * 1024, .Readback)
	if !expect_ok(t, rbh_err, "create_gpu_heap (rb)") do return
	defer destroy_gpu_heap(rb_heap)

	cpu_alloc, ca_err := heap_allocator_init(cpu_heap.range, 32)
	if !expect_ok(t, ca_err, "heap_allocator_init (cpu)") do return
	defer heap_allocator_destroy(&cpu_alloc)
	gpu_alloc, ga_err := heap_allocator_init(gpu_heap.range, 32)
	if !expect_ok(t, ga_err, "heap_allocator_init (gpu)") do return
	defer heap_allocator_destroy(&gpu_alloc)
	rb_alloc, ra_err := heap_allocator_init(rb_heap.range, 32)
	if !expect_ok(t, ra_err, "heap_allocator_init (rb)") do return
	defer heap_allocator_destroy(&rb_alloc)

	src, src_err := heap_allocate(&cpu_alloc, u32, 32)
	if !expect_ok(t, src_err, "heap_allocate (src)") do return
	defer heap_free(&cpu_alloc, &src)

	mid, mid_err := heap_allocate(&gpu_alloc, u32, 32)
	if !expect_ok(t, mid_err, "heap_allocate (mid)") do return
	defer heap_free(&gpu_alloc, &mid)
	testing.expect(t, mid.cpu == nil, "Gpu_Only Heap_Slice cpu must be nil")
	testing.expect_value(t, slice_len(mid.data), 32)

	dst, dst_err := heap_allocate(&rb_alloc, u32, 32)
	if !expect_ok(t, dst_err, "heap_allocate (dst)") do return
	defer heap_free(&rb_alloc, &dst)

	for i in 0 ..< 32 do src.cpu[i] = u32(i * 3 + 5)

	pool, pool_err := create_command_pool(device, .Transfer)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)
	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return
	copy_memory(cmd, src.data, mid.data)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	copy_memory(cmd, mid.data, dst.data)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, end_commands(cmd), "end_commands") do return

	pt := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Transfer), "submit") do return
	if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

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

	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	caps := get_device_caps(device)

	// 1. Reject a Texture_Heap smaller than texture_heap_alignment with Incompatible_Placement.
	if caps.texture_heap_alignment > 16 {
		tiny_heap, th_err := create_texture_heap(device, 16)
		if !expect_ok(t, th_err, "create_texture_heap (16 B)") do return
		defer destroy_texture_heap(tiny_heap)

		_, bad_init_err := texture_allocator_init(device, tiny_heap, 4)
		ae, is_ae := bad_init_err.(Allocation_Error)
		testing.expect(t, is_ae && ae.kind == .Incompatible_Placement, "tiny Texture_Heap should return Allocation_Error{.Incompatible_Placement}")
	}

	// 2. Slot exhaustion, free, reuse, Tracking_Allocator caller location, and GPU copy round-trip.
	tex_heap, tex_heap_err := create_texture_heap(device, 8 * 1024 * 1024)
	if !expect_ok(t, tex_heap_err, "create_texture_heap (8 MiB)") do return
	defer destroy_texture_heap(tex_heap)

	{
		init_line := i32(#line + 1)
		tex_alloc, ta_err := texture_allocator_init(device, tex_heap, 2, allocator = tracked_alloc)
		if !expect_ok(t, ta_err, "texture_allocator_init") do return
		defer texture_allocator_destroy(&tex_alloc)

		found_loc := false
		for _, entry in track.allocation_map {
			if strings.has_suffix(entry.location.file_path, "wvk_test.odin") && entry.location.line == init_line {
				found_loc = true
				break
			}
		}
		testing.expect(t, found_loc, "Tracking_Allocator should attribute Texture_Allocator metadata to caller line")

		desc := Texture_Desc{
			extent = {4, 4, 1},
			format = .Rgba8_Unorm,
			usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
		}
		t0, t0_err := texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t0_err, "texture_allocate (0)") do return
		defer texture_free(&tex_alloc, &t0)

		t1, t1_err := texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t1_err, "texture_allocate (1)") do return
		defer texture_free(&tex_alloc, &t1)

		// 3rd live texture exceeds max_textures == 2 -> Allocation_Error{.Out_Of_Space}.
		t2, t2_err := texture_allocate(&tex_alloc, desc)
		ae2, is_ae2 := t2_err.(Allocation_Error)
		testing.expect(t, is_ae2 && ae2.kind == .Out_Of_Space && t2.texture == nil, "exceeding max_textures must return Allocation_Error{.Out_Of_Space}")
		texture_free(&tex_alloc, &t2) // safe no-op

		// Free t1 and reallocate -> must succeed cleanly.
		texture_free(&tex_alloc, &t1)
		texture_free(&tex_alloc, &t1) // idempotent double-free guard
		t1, t1_err = texture_allocate(&tex_alloc, desc)
		if !expect_ok(t, t1_err, "texture_allocate (reused slot)") do return

		// Quick GPU upload -> copy_texture -> readback proving placed textures are valid and disjoint.
		up_heap, uh_err := create_gpu_heap(device, 4096, .Cpu_Visible)
		if !expect_ok(t, uh_err, "create_gpu_heap (up)") do return
		defer destroy_gpu_heap(up_heap)
		rb_heap, rbh_err := create_gpu_heap(device, 4096, .Readback)
		if !expect_ok(t, rbh_err, "create_gpu_heap (rb)") do return
		defer destroy_gpu_heap(rb_heap)

		up_bump := Bump_Allocator{range = up_heap.range}
		src_px, sp_err := bump_allocate(&up_bump, [4]u8, 16)
		if !expect_ok(t, sp_err, "bump_allocate (src_px)") do return
		for i in 0 ..< 16 do src_px.cpu[i] = {u8(i * 15), 80, 200, 255}

		rb_bump := Bump_Allocator{range = rb_heap.range}
		dst_px, dp_err := bump_allocate(&rb_bump, [4]u8, 16)
		if !expect_ok(t, dp_err, "bump_allocate (dst_px)") do return

		pool, pool_err := create_command_pool(device, .Main)
		if !expect_ok(t, pool_err, "create_command_pool") do return
		defer destroy_command_pool(pool)
		timeline, tl_err := create_timeline_semaphore(device)
		if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
		defer destroy_timeline_semaphore(timeline)

		cmd, cmd_err := begin_commands(pool)
		if !expect_ok(t, cmd_err, "begin_commands") do return
		initialize_texture(cmd, t0.texture)
		initialize_texture(cmd, t1.texture)
		copy_memory_to_texture(cmd, src_px, t0.texture)
		barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
		copy_texture(cmd, t0.texture, t1.texture)
		barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
		copy_texture_to_memory(cmd, t1.texture, dst_px)
		barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		if !expect_ok(t, end_commands(cmd), "end_commands") do return

		pt := Timeline_Point{semaphore = timeline, value = 1}
		if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
		if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

		for i in 0 ..< 16 {
			testing.expect_value(t, dst_px.cpu[i], src_px.cpu[i])
		}
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}

@(test)
test_barrier_batching_and_texture_aliasing :: proc(t: ^testing.T) {
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	tex_heap, th_err := create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	// Place two textures at the EXACT same offset (0) in one Texture_Heap to exercise aliased reinitialization.
	desc_a := Texture_Desc{
		extent = {8, 8, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
	}
	desc_b := Texture_Desc{
		extent = {4, 4, 1},
		format = .Rgba8_Unorm,
		usage  = {.Transfer_Source, .Transfer_Destination, .Sampled},
	}
	tex_a, ta_err := create_texture(device, desc_a, tex_heap, 0)
	if !expect_ok(t, ta_err, "create_texture (alias A)") do return
	defer destroy_texture(tex_a)

	tex_b, tb_err := create_texture(device, desc_b, tex_heap, 0)
	if !expect_ok(t, tb_err, "create_texture (alias B)") do return
	defer destroy_texture(tex_b)

	staging, sh_err := create_gpu_heap(device, 4096, .Cpu_Visible)
	if !expect_ok(t, sh_err, "create_gpu_heap (staging)") do return
	defer destroy_gpu_heap(staging)

	readback, rh_err := create_gpu_heap(device, 4096, .Readback)
	if !expect_ok(t, rh_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback)

	up_bump := Bump_Allocator{range = staging.range}
	src_a, sa_err := bump_allocate(&up_bump, [4]u8, 64)
	if !expect_ok(t, sa_err, "bump_allocate (src_a)") do return
	src_b, sb_err := bump_allocate(&up_bump, [4]u8, 16)
	if !expect_ok(t, sb_err, "bump_allocate (src_b)") do return
	for i in 0 ..< 64 do src_a.cpu[i] = {10, 20, 30, 255}
	for i in 0 ..< 16 do src_b.cpu[i] = {200, 150, 90, 255}

	rb_bump := Bump_Allocator{range = readback.range}
	dst_a, da_err := bump_allocate(&rb_bump, [4]u8, 64)
	if !expect_ok(t, da_err, "bump_allocate (dst_a)") do return
	dst_b, db_err := bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, db_err, "bump_allocate (dst_b)") do return

	pool, pool_err := create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)
	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	// 1. Initialize alias A, upload, test consecutive batched barriers before readback.
	initialize_texture(cmd, tex_a)
	copy_memory_to_texture(cmd, src_a, tex_a)
	// Consecutive barrier() calls must merge into one VkMemoryBarrier2 before copy_texture_to_memory.
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Compute}, {.Shader_Read})
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	testing.expect(t, cmd.pending_barrier.sType == .MEMORY_BARRIER_2, "barriers should remain batched until an action command")
	copy_texture_to_memory(cmd, tex_a, dst_a)
	testing.expect(t, cmd.pending_barrier.sType == nil, "copy_texture_to_memory must flush pending barriers")

	// 2. Synchronize prior reads/writes of alias A, then reinitialize aliased memory as tex_b.
	barrier(cmd, {.Transfer}, {.Transfer_Read, .Transfer_Write}, {.All_Commands}, {.Transfer_Write})
	initialize_texture(cmd, tex_b)
	testing.expect(t, cmd.pending_barrier.sType == nil, "initialize_texture must flush pending barriers before metadata init")
	copy_memory_to_texture(cmd, src_b, tex_b)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, tex_b, dst_b)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, end_commands(cmd), "end_commands") do return
	testing.expect(t, cmd.pending_barrier.sType == nil, "end_commands must flush trailing barriers")

	pt := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

	for i in 0 ..< 64 {
		testing.expect_value(t, dst_a.cpu[i], [4]u8{10, 20, 30, 255})
	}
	for i in 0 ..< 16 {
		testing.expect_value(t, dst_b.cpu[i], [4]u8{200, 150, 90, 255})
	}
}

@(test)
test_srgb_views_and_render_view_format :: proc(t: ^testing.T) {
	device, err := create_device()
	if !expect_ok(t, err, "create_device") do return
	defer destroy_device(device)

	tex_heap, th_err := create_texture_heap(device, 4 * 1024 * 1024)
	if !expect_ok(t, th_err, "create_texture_heap") do return
	defer destroy_texture_heap(tex_heap)

	usage := Texture_Usage{.Sampled, .Color_Attachment, .Transfer_Source}
	if supports_texture_format(device, .Rgba8_Unorm, usage + {.Storage}) {
		// Combining .Storage + .Color_Attachment with an sRGB render view requires VkImageViewUsageCreateInfo.
		usage += {.Storage}
	}

	tex, tex_err := create_texture(device, {
		extent     = {4, 4, 1},
		format     = .Rgba8_Unorm,
		srgb_views = true,
		usage      = usage,
	}, tex_heap, 0)
	if !expect_ok(t, tex_err, "create_texture (srgb_views)") do return
	defer destroy_texture(tex)

	srgb_view, sv_err := create_render_view(tex, {format = .Rgba8_Srgb})
	if !expect_ok(t, sv_err, "create_render_view (.Rgba8_Srgb)") do return
	defer destroy_render_view(srgb_view)

	unorm_view, uv_err := create_render_view(tex)
	if !expect_ok(t, uv_err, "create_render_view (default .Rgba8_Unorm)") do return
	defer destroy_render_view(unorm_view)

	readback, rh_err := create_gpu_heap(device, 4096, .Readback)
	if !expect_ok(t, rh_err, "create_gpu_heap (readback)") do return
	defer destroy_gpu_heap(readback)

	rb_bump := Bump_Allocator{range = readback.range}
	srgb_px, sp_err := bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, sp_err, "bump_allocate (srgb_px)") do return
	unorm_px, up_err := bump_allocate(&rb_bump, [4]u8, 16)
	if !expect_ok(t, up_err, "bump_allocate (unorm_px)") do return

	pool, pool_err := create_command_pool(device, .Main)
	if !expect_ok(t, pool_err, "create_command_pool") do return
	defer destroy_command_pool(pool)
	timeline, tl_err := create_timeline_semaphore(device)
	if !expect_ok(t, tl_err, "create_timeline_semaphore") do return
	defer destroy_timeline_semaphore(timeline)

	cmd, cmd_err := begin_commands(pool)
	if !expect_ok(t, cmd_err, "begin_commands") do return

	initialize_texture(cmd, tex)

	// Pass 1: clear linear {0.5, 0.25, 0.0, 1.0} through sRGB view -> GPU encodes sRGB (~188, ~137, 0, 255).
	begin_render_pass(cmd, {
		colors = {{
			render_view = srgb_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.5, 0.25, 0.0, 1.0},
		}},
	})
	end_render_pass(cmd)
	barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, tex, srgb_px)

	// Pass 2: clear linear {0.5, 0.25, 0.0, 1.0} through UNORM view -> raw bytes (~128, ~64, 0, 255).
	barrier(cmd, {.Transfer}, {.Transfer_Read}, {.Color_Output}, {.Color_Write})
	begin_render_pass(cmd, {
		colors = {{
			render_view = unorm_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.5, 0.25, 0.0, 1.0},
		}},
	})
	end_render_pass(cmd)
	barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
	copy_texture_to_memory(cmd, tex, unorm_px)
	barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
	if !expect_ok(t, end_commands(cmd), "end_commands") do return

	pt := Timeline_Point{semaphore = timeline, value = 1}
	if !expect_ok(t, submit(device, {commands = {cmd}, completion = pt}, .Main), "submit") do return
	if !expect_ok(t, wait_timeline(pt), "wait_timeline") do return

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
