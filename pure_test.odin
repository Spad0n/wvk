#+test
package wvk

import "core:testing"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Pure Functional Core Unit Tests (Zero GPU / Vulkan Device Required)
// Validates Logan Smith's pure `proc "contextless"` leaves directly in isolation.
// -----------------------------------------------------------------------------

@(test)
test_pure_format_table_and_enums :: proc(t: ^testing.T) {
	// Spot-check Format_Meta consistency across uncompressed, depth/stencil, sRGB, and compressed formats.
	rgba := get_texture_format_info(.Rgba8_Srgb)
	testing.expect_value(t, rgba.block_extent, [2]u32{1, 1})
	testing.expect_value(t, rgba.bytes_per_block, u32(4))
	testing.expect(t, !rgba.depth && !rgba.stencil)
	testing.expect_value(t, to_vk_format(.Rgba8_Srgb), vk.Format.R8G8B8A8_SRGB)
	testing.expect_value(t, srgb_view_pair(.Rgba8_Srgb), Format.Rgba8_Unorm)
	testing.expect_value(t, srgb_view_pair(.Rgba8_Unorm), Format.Rgba8_Srgb)
	testing.expect(t, compatible_view_formats(.Rgba8_Srgb, .Rgba8_Unorm))
	testing.expect(t, compatible_view_formats(.Rgba8_Unorm, .R32_Float))
	testing.expect(t, !compatible_view_formats(.Rgba8_Unorm, .Rgba16_Float))
	testing.expect(t, compatible_view_formats(.Bc6h_Ufloat, .Bc6h_Sfloat))
	testing.expect(t, compatible_view_formats(.Bc7_Srgb, .Bc7_Unorm))
	testing.expect(t, !compatible_view_formats(.Bc7_Srgb, .Bc3_Srgb))

	d24s8 := get_texture_format_info(.D24_Unorm_S8_Uint)
	testing.expect(t, d24s8.depth && d24s8.stencil && d24s8.bytes_per_block == 4)
	testing.expect_value(t, image_aspects(.D24_Unorm_S8_Uint), vk.ImageAspectFlags{.DEPTH, .STENCIL})
	testing.expect_value(t, resolve_descriptor_aspect(.D24_Unorm_S8_Uint, .Automatic), vk.ImageAspectFlags{.DEPTH})
	testing.expect_value(t, resolve_descriptor_aspect(.S8_Uint, .Automatic), vk.ImageAspectFlags{.STENCIL})
	testing.expect_value(t, resolve_descriptor_aspect(.Rgba8_Unorm, .Automatic), vk.ImageAspectFlags{.COLOR})

	bc7 := get_texture_format_info(.Bc7_Unorm)
	testing.expect_value(t, bc7.block_extent, [2]u32{4, 4})
	testing.expect_value(t, bc7.bytes_per_block, u32(16))
	testing.expect_value(t, texture_compression(.Bc7_Unorm), Texture_Compression.Bc)
	testing.expect_value(t, texture_compression(.Astc_4x4_Srgb), Texture_Compression.Astc)
	testing.expect_value(t, texture_compression(.Eac_Rg), Texture_Compression.Etc2)

	// Enum conversions
	testing.expect_value(t, to_vk_compare_op(.Default, .LESS_OR_EQUAL), vk.CompareOp.LESS_OR_EQUAL)
	testing.expect_value(t, to_vk_compare_op(.Never, .ALWAYS), vk.CompareOp.NEVER)
	testing.expect_value(t, to_vk_compare_op(.Always, .NEVER), vk.CompareOp.ALWAYS)
	testing.expect_value(t, to_vk_blend_factor(.Default, .ONE), vk.BlendFactor.ONE)
	testing.expect_value(t, to_vk_blend_factor(.One_Minus_Source_Alpha, .ZERO), vk.BlendFactor.ONE_MINUS_SRC_ALPHA)
	testing.expect_value(t, to_vk_blend_factor(.Source_Alpha_Saturate, .ZERO), vk.BlendFactor.SRC_ALPHA_SATURATE)

	// Pre-rotation matrices across float types
	m90 := surface_transform_matrix(.Rotate_90)
	testing.expect_value(t, m90[0, 1], f32(-1))
	testing.expect_value(t, m90[1, 0], f32(1))
	m180_f64 := surface_transform_matrix(.Rotate_180, f64)
	testing.expect_value(t, m180_f64[0, 0], f64(-1))
	testing.expect_value(t, m180_f64[1, 1], f64(-1))
}

@(test)
test_pure_memory_type_selection :: proc(t: ^testing.T) {
	props: vk.PhysicalDeviceMemoryProperties
	props.memoryHeapCount = 3
	props.memoryHeaps[0] = {size = 8 * 1024 * 1024 * 1024, flags = {.DEVICE_LOCAL}}
	props.memoryHeaps[1] = {size = 256 * 1024 * 1024, flags = {.DEVICE_LOCAL}}
	props.memoryHeaps[2] = {size = 16 * 1024 * 1024 * 1024, flags = {}}
	props.memoryTypeCount = 4
	props.memoryTypes[0] = {propertyFlags = {.DEVICE_LOCAL}, heapIndex = 0}
	props.memoryTypes[1] = {propertyFlags = {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT}, heapIndex = 1}
	props.memoryTypes[2] = {propertyFlags = {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED}, heapIndex = 2}
	props.memoryTypes[3] = {propertyFlags = {.DEVICE_LOCAL, .PROTECTED}, heapIndex = 0}

	testing.expect(t, has_usable_cpu_visible_memory(&props))

	// Gpu_Only avoids HOST_VISIBLE -> picks type 0, skips PROTECTED type 3
	idx, ok := find_memory_type(&props, 0b1111, {.DEVICE_LOCAL}, {}, 1024, {.HOST_VISIBLE})
	testing.expect(t, ok && idx == 0)

	// Cpu_Visible prefers DEVICE_LOCAL when size fits in 256 MiB BAR -> picks type 1
	idx, ok = find_memory_type(&props, 0b1111, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, 64 * 1024 * 1024)
	testing.expect(t, ok && idx == 1)

	// Cpu_Visible larger than 256 MiB BAR falls back to host heap -> picks type 2
	idx, ok = find_memory_type(&props, 0b1111, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, 512 * 1024 * 1024)
	testing.expect(t, ok && idx == 2)

	// Readback prefers HOST_CACHED -> picks type 2
	idx, ok = find_memory_type(&props, 0b1111, {.HOST_VISIBLE, .HOST_COHERENT}, {.HOST_CACHED}, 1024)
	testing.expect(t, ok && idx == 2)
}

@(test)
test_pure_candidate_and_queues :: proc(t: ^testing.T) {
	f: Queried_Features
	f.core.features = {
		shaderInt16 = true, shaderInt64 = true, samplerAnisotropy = true, depthBiasClamp = true,
		independentBlend = true, fragmentStoresAndAtomics = true, multiDrawIndirect = true,
		drawIndirectFirstInstance = true, depthClamp = true, fillModeNonSolid = true,
		shaderSampledImageArrayDynamicIndexing = true, shaderStorageImageArrayDynamicIndexing = true,
	}
	f.vulkan11 = {storageBuffer16BitAccess = true, shaderDrawParameters = true}
	f.vulkan12 = {
		shaderFloat16 = true, scalarBlockLayout = true, bufferDeviceAddress = true, timelineSemaphore = true,
		descriptorIndexing = true, runtimeDescriptorArray = true,
		shaderSampledImageArrayNonUniformIndexing = true, shaderStorageImageArrayNonUniformIndexing = true,
		descriptorBindingVariableDescriptorCount = true, drawIndirectCount = true,
	}
	f.vulkan13 = {synchronization2 = true, dynamicRendering = true, maintenance4 = true}
	f.maintenance5.maintenance5 = true
	f.descriptor_heap.descriptorHeap = true
	f.untyped_pointers.shaderUntypedPointers = true
	f.descriptor_buffer.descriptorBuffer = true
	f.address_commands.deviceAddressCommands = true

	props := vk.PhysicalDeviceProperties{apiVersion = vk.API_VERSION_1_4, limits = {maxPushConstantsSize = 128, maxBoundDescriptorSets = 8}}
	heap_props := vk.PhysicalDeviceDescriptorHeapPropertiesEXT{maxPushDataSize = 256}
	ext := Candidate_Ext_Support{heap = true, untyped_pointers = true, descriptor_buffer = true, address_commands = true}

	// Default overrides -> native descriptor heap + address commands + wireframe
	c1, ok1 := evaluate_candidate_features(ext, vk.API_VERSION_1_4, vk.API_VERSION_1_4, &f, &props, &heap_props, {})
	testing.expect(t, ok1 && c1.descriptor_heap && !c1.caps.descriptor_buffer_fallback && c1.address_commands && c1.caps.fill_mode_non_solid)

	// Explicit Feature_Overrides disabling descriptor heap & wireframe -> fallback buffer + no wireframe
	ov := Feature_Overrides{disable_descriptor_heap = true, disable_wireframe = true, disable_device_address_commands = true}
	c2, ok2 := evaluate_candidate_features(ext, vk.API_VERSION_1_4, vk.API_VERSION_1_4, &f, &props, &heap_props, ov)
	testing.expect(t, ok2 && !c2.descriptor_heap && c2.caps.descriptor_buffer_fallback && !c2.address_commands && !c2.caps.fill_mode_non_solid)

	// Queue family selection (multi-queue vs single-queue override)
	fams := [3]vk.QueueFamilyProperties{
		{queueFlags = {.GRAPHICS, .COMPUTE, .TRANSFER}, queueCount = 1, timestampValidBits = 64},
		{queueFlags = {.COMPUTE, .TRANSFER}, queueCount = 1, timestampValidBits = 64},
		{queueFlags = {.TRANSFER}, queueCount = 1, minImageTransferGranularity = {4, 4, 1}},
	}
	pres := [3]bool{true, false, false}
	q1, qok1 := select_queue_families(fams[:], pres[:], true, false)
	testing.expect(t, qok1 && q1.present[0] && q1.present[1] && q1.present[2] && q1.granularity == {4, 4, 1})

	q2, qok2 := select_queue_families(fams[:], pres[:], true, true)
	testing.expect(t, qok2 && q2.present[0] && !q2.present[1] && !q2.present[2] && q2.granularity == {1, 1, 1})
}

@(test)
test_pure_descriptor_swapchain_shader_and_tile :: proc(t: ^testing.T) {
	// Descriptor heap limits & alloc spec
	hp := vk.PhysicalDeviceDescriptorHeapPropertiesEXT{
		imageDescriptorSize = 32, bufferDescriptorSize = 32, samplerDescriptorSize = 32,
		imageDescriptorAlignment = 32, bufferDescriptorAlignment = 32, samplerDescriptorAlignment = 32,
		resourceHeapAlignment = 256, samplerHeapAlignment = 256,
		minResourceHeapReservedRange = 256, minSamplerHeapReservedRange = 256,
		maxResourceHeapSize = 4096, maxSamplerHeapSize = 2048,
	}
	lim, lerr := compute_descriptor_heap_limits(&hp)
	testing.expect(t, lerr == nil && lim.resource_stride == 32 && lim.max_sampled == (4096 - 256) / 32 && lim.max_sampler == (2048 - 256) / 32)

	dp := vk.PhysicalDeviceDescriptorBufferPropertiesEXT{descriptorBufferOffsetAlignment = 64}
	spec_heap := compute_descriptor_heap_alloc_spec(true, 1024, .Texture, &hp, &dp)
	testing.expect(t, .DESCRIPTOR_HEAP_EXT in spec_heap.usage && spec_heap.alignment == 256 && spec_heap.backing_size == 1024 + 256 + 255)
	spec_buf := compute_descriptor_heap_alloc_spec(false, 1024, .Sampler, &hp, &dp)
	testing.expect(t, .SAMPLER_DESCRIPTOR_BUFFER_EXT in spec_buf.usage && spec_buf.alignment == 64 && spec_buf.backing_size == 1024 + 63)

	// Swapchain helpers
	modes, pm_ok := collect_supported_present_modes({.FIFO, .MAILBOX}, .MAILBOX)
	testing.expect(t, pm_ok && .Fifo in modes && .Mailbox in modes && .Immediate not_in modes)
	cnt, cnt_ok := choose_swapchain_image_count(2, 3, 4)
	testing.expect(t, cnt_ok && cnt == 3)
	testing.expect(t, surface_supports_format({{format = .B8G8R8A8_SRGB, colorSpace = .SRGB_NONLINEAR}}, .B8G8R8A8_SRGB, .SRGB_NONLINEAR))

	// Shader package & SPIR-V inspection
	raw_spv := [6]u32{SPIRV_MAGIC, 0x00010600, 0, 1, 0, 0}
	raw_bytes := ([^]byte)(&raw_spv[0])[:size_of(raw_spv)]
	sel, serr := resolve_shader_code(false, raw_bytes)
	testing.expect(t, serr == nil && len(sel) == len(raw_bytes))

	// Texture upload tiling
	tile := texture_upload_tile({16, 16, 2}, {4, 4, 1}, 16, 16 * 16 * 16)
	testing.expect_value(t, tile, [3]u32{16, 16, 1})

	// Error formatting parity
	buf: [256]byte
	s := format_error(vk_check(.ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory", 2 * 1024 * 1024), buf[:])
	testing.expect(t, len(s) > 0)
	testing.expect_value(t, format_error(nil, buf[:]), "")

	// Range_Allocator contextless allocate / coalesce
	ra, rerr := range_allocator_init(1024, 16, 16)
	testing.expect(t, rerr == nil)
	defer range_allocator_destroy(&ra)
	a := range_allocator_allocate(&ra, 256)
	b := range_allocator_allocate(&ra, 512)
	c := range_allocator_allocate(&ra, 256)
	testing.expect(t, a.offset != RANGE_UNUSED_NODE && b.offset != RANGE_UNUSED_NODE && c.offset != RANGE_UNUSED_NODE)
	testing.expect_value(t, range_allocator_allocate(&ra, 16).offset, RANGE_UNUSED_NODE)
	range_allocator_free(&ra, a.token)
	range_allocator_free(&ra, c.token)
	range_allocator_free(&ra, b.token)
	full := range_allocator_allocate(&ra, 1024)
	testing.expect(t, full.offset == 0)
}
