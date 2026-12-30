#+private
package wvk

import "base:intrinsics"
import "base:runtime"
import "core:container/queue"
import "core:dynlib"
import "core:fmt"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Imperative Vulkan Shell (Logan Smith Method)
// - Isolates all `vk.*` FFI calls, dynamic library loading, mutexes, and mutations
// - Uses narrowest honest signatures (`vk.Device` / `vk.PhysicalDevice` over `^Device`)
// - Prefers return values over out-parameters and `defer if err != nil` for rollbacks
// -----------------------------------------------------------------------------

@(private = "file") g_vulkan_lib: dynlib.Library
@(private = "file") g_vulkan_loaded: bool

ensure_vulkan_loaded :: proc() -> bool {
	if g_vulkan_loaded do return true
	when ODIN_OS == .Windows {
		VULKAN_LIB :: []string{"vulkan-1.dll"}
	} else when ODIN_OS == .Linux {
		VULKAN_LIB :: []string{"libvulkan.so.1", "libvulkan.so"}
	} else {
		#panic("platform unsupported")
	}
	for lib_name in VULKAN_LIB {
		if lib, ok := dynlib.load_library(lib_name); ok {
			g_vulkan_lib = lib
			if get_proc, found := dynlib.symbol_address(lib, "vkGetInstanceProcAddr"); found {
				vk.load_proc_addresses_global(get_proc)
				g_vulkan_loaded = true
				return true
			}
		}
	}
	return false
}

debug_callback :: proc "system" (
	severity: vk.DebugUtilsMessageSeverityFlagsEXT,
	message_types: vk.DebugUtilsMessageTypeFlagsEXT,
	callback_data: ^vk.DebugUtilsMessengerCallbackDataEXT,
	user_data: rawptr,
) -> b32 {
	context = runtime.default_context()
	if (.WARNING in severity || .ERROR in severity) && callback_data != nil && callback_data.pMessage != nil {
		fmt.eprintfln("wvk validation: %s", callback_data.pMessage)
	}
	return false
}

add_unique_extension :: proc(list: ^[dynamic; $N]cstring, name: cstring) {
	for existing in list^ {
		if existing == name do return
	}
	append(list, name)
}

check_vk_enum :: proc "contextless" (
	result: vk.Result,
	op: string,
	reason: Unsupported_Reason,
	overflow_detail: string,
	loc := #caller_location,
) -> Error {
	if result == .INCOMPLETE do return unsupported_err(reason, overflow_detail, loc)
	return vk_check(result, op, 0, loc)
}

// -----------------------------------------------------------------------------
// Swapchain Retirement Queue Helpers
// -----------------------------------------------------------------------------

swapchain_delete_queue_push :: proc(
	q: ^Swapchain_Delete_Queue,
	retire_value: u64,
	swapchain: vk.SwapchainKHR,
	view: vk.ImageView,
	loc := #caller_location,
) -> Error {
	assert(swapchain != 0 && view != 0, "swapchain_delete_queue_push requires valid swapchain and view", loc)
	if queue.len(q^) != 0 {
		assert(queue.back(q).retire_value <= retire_value, "swapchain deletion retire values must be monotonic", loc)
	}
	_, err := queue.push_back(q, Deferred_Swapchain_Image{retire_value, swapchain, view}, loc)
	return err if err != .None else nil
}

swapchain_delete_queue_collect :: proc(q: ^Swapchain_Delete_Queue, vk_device: vk.Device, completed_value: u64) {
	for queue.len(q^) != 0 && queue.front(q).retire_value <= completed_value {
		entry := queue.pop_front(q)
		final_image := queue.len(q^) == 0 || queue.front(q).swapchain != entry.swapchain
		vk.DestroyImageView(vk_device, entry.view, nil)
		if final_image do vk.DestroySwapchainKHR(vk_device, entry.swapchain, nil)
	}
}

// -----------------------------------------------------------------------------
// Backing Buffers, Memory Probing & Descriptor Heap Allocation
// -----------------------------------------------------------------------------

destroy_backing_buffer :: proc(vk_device: vk.Device, backing: Backing_Buffer) {
	if backing.mapped != nil do vk.UnmapMemory(vk_device, backing.memory)
	if backing.buffer != 0   do vk.DestroyBuffer(vk_device, backing.buffer, nil)
	if backing.memory != 0   do vk.FreeMemory(vk_device, backing.memory, nil)
}

create_backing_buffer :: proc(
	vk_device: vk.Device,
	mem_props: ^vk.PhysicalDeviceMemoryProperties,
	queue_families: []u32,
	size: vk.DeviceSize,
	usage: vk.BufferUsageFlags,
	required, preferred: vk.MemoryPropertyFlags,
	avoided: vk.MemoryPropertyFlags = {},
	loc := #caller_location,
) -> (result: Backing_Buffer, err: Error) {
	defer if err != nil do destroy_backing_buffer(vk_device, result)

	buffer_info := make_buffer_create_info(queue_families, size, usage)
	vk_check(vk.CreateBuffer(vk_device, &buffer_info, nil, &result.buffer), "vkCreateBuffer", u64(size), loc) or_return

	requirements: vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(vk_device, result.buffer, &requirements)
	memory_type, ok := find_memory_type(mem_props, requirements.memoryTypeBits, required, preferred, requirements.size, avoided)
	if !ok {
		detail := "no compatible CPU-visible memory heap" if (.HOST_VISIBLE in required) else "no compatible device-local memory heap"
		return {}, unsupported_err(.Memory_Type_Unavailable, detail, loc)
	}

	allocate_flags := vk.MemoryAllocateFlagsInfo{sType = .MEMORY_ALLOCATE_FLAGS_INFO, flags = {.DEVICE_ADDRESS} if (.SHADER_DEVICE_ADDRESS in usage) else {}}
	allocate_info := vk.MemoryAllocateInfo{
		sType           = .MEMORY_ALLOCATE_INFO,
		pNext           = &allocate_flags if (.SHADER_DEVICE_ADDRESS in usage) else nil,
		allocationSize  = requirements.size,
		memoryTypeIndex = memory_type,
	}
	op := "vkAllocateMemory (CPU-visible GPU heap)" if (.HOST_VISIBLE in required) else "vkAllocateMemory (GPU-only heap)"
	alloc_res := vk.AllocateMemory(vk_device, &allocate_info, nil, &result.memory)
	// If preferred memory (e.g. a small 256 MiB BAR without ReBAR) is full, retry without `preferred`.
	if alloc_res == .ERROR_OUT_OF_DEVICE_MEMORY && preferred != {} {
		if fb_type, fb_ok := find_memory_type(mem_props, requirements.memoryTypeBits & ~(u32(1) << memory_type), required, {}, requirements.size, avoided); fb_ok {
			allocate_info.memoryTypeIndex = fb_type
			alloc_res = vk.AllocateMemory(vk_device, &allocate_info, nil, &result.memory)
		}
	}
	vk_check(alloc_res, op, u64(requirements.size), loc) or_return
	vk_check(vk.BindBufferMemory(vk_device, result.buffer, result.memory, 0), "vkBindBufferMemory", u64(requirements.size), loc) or_return

	if .HOST_VISIBLE in required {
		vk_check(vk.MapMemory(vk_device, result.memory, 0, vk.DeviceSize(vk.WHOLE_SIZE), {}, &result.mapped), "vkMapMemory", u64(requirements.size), loc) or_return
	}
	if .SHADER_DEVICE_ADDRESS in usage {
		address_info := vk.BufferDeviceAddressInfo{sType = .BUFFER_DEVICE_ADDRESS_INFO, buffer = result.buffer}
		result.address = vk.GetBufferDeviceAddress(vk_device, &address_info)
	}
	return result, nil
}

buffer_memory_requirements :: proc(vk_device: vk.Device, queue_families: []u32, usage: vk.BufferUsageFlags) -> vk.MemoryRequirements {
	buffer_info := make_buffer_create_info(queue_families, 1, usage)
	req_info := vk.DeviceBufferMemoryRequirements{sType = .DEVICE_BUFFER_MEMORY_REQUIREMENTS, pCreateInfo = &buffer_info}
	req := vk.MemoryRequirements2{sType = .MEMORY_REQUIREMENTS_2}
	vk.GetDeviceBufferMemoryRequirements(vk_device, &req_info, &req)
	return req.memoryRequirements
}

supports_gpu_heap_memory :: proc(
	vk_device: vk.Device,
	mem_props: ^vk.PhysicalDeviceMemoryProperties,
	queue_families: []u32,
	use_descriptor_heap: bool,
) -> bool {
	ordinary := buffer_memory_requirements(vk_device, queue_families, UNIVERSAL_BUFFER_USAGE)
	if _, ok := find_memory_type(mem_props, ordinary.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, ordinary.size); !ok do return false
	if _, ok := find_memory_type(mem_props, ordinary.memoryTypeBits, {.DEVICE_LOCAL}, {}, ordinary.size, {.HOST_VISIBLE}); !ok do return false
	if use_descriptor_heap {
		desc := buffer_memory_requirements(vk_device, queue_families, UNIVERSAL_BUFFER_USAGE + {.DESCRIPTOR_HEAP_EXT})
		_, ok := find_memory_type(mem_props, desc.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, desc.size)
		return ok
	}
	for usage in ([2]vk.BufferUsageFlags{{.SHADER_DEVICE_ADDRESS, .RESOURCE_DESCRIPTOR_BUFFER_EXT}, {.SHADER_DEVICE_ADDRESS, .SAMPLER_DESCRIPTOR_BUFFER_EXT}}) {
		desc := buffer_memory_requirements(vk_device, queue_families, usage)
		if _, ok := find_memory_type(mem_props, desc.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, desc.size); !ok do return false
	}
	return true
}

device_allocate_descriptor_heap :: proc(
	d: ^Device,
	size: vk.DeviceSize,
	kind: Descriptor_Heap_Kind,
	loc := #caller_location,
) -> (res: Gpu_Heap, err: Error) {
	spec := compute_descriptor_heap_alloc_spec(d.descriptor_heap, size, kind, &d.heap_properties, &d.descriptor_properties, loc)
	owner := new(Gpu_Heap_Owner, d.allocator, loc) or_return
	defer if err != nil do free(owner, d.allocator, loc)
	owner.state = d
	owner.backing = create_backing_buffer(
		d.device, &d.memory_properties, d.queue_families[:], spec.backing_size, spec.usage,
		CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, {}, loc,
	) or_return
	gpu_addr := align_up(u64(owner.backing.address), spec.alignment, loc)
	offset := gpu_addr - u64(owner.backing.address)
	return {
		range = {
			cpu = rawptr(uintptr(owner.backing.mapped) + uintptr(offset)),
			gpu = {ptr = rawptr(uintptr(gpu_addr)), size = u64(size)},
		},
		owner = owner,
	}, nil
}

supports_image_create_info :: proc(
	physical_device: vk.PhysicalDevice,
	image_info: ^vk.ImageCreateInfo,
	loc := #caller_location,
) -> (props: vk.ImageFormatProperties, supported: bool, err: Error) {
	format_info := vk.PhysicalDeviceImageFormatInfo2{
		sType  = .PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
		format = image_info.format,
		type   = image_info.imageType,
		tiling = image_info.tiling,
		usage  = image_info.usage,
		flags  = image_info.flags,
	}
	properties := vk.ImageFormatProperties2{sType = .IMAGE_FORMAT_PROPERTIES_2}
	result := vk.GetPhysicalDeviceImageFormatProperties2(physical_device, &format_info, &properties)
	if result == .ERROR_FORMAT_NOT_SUPPORTED do return {}, false, nil
	vk_check(result, "vkGetPhysicalDeviceImageFormatProperties2", 0, loc) or_return
	return properties.imageFormatProperties, fits_image_format_properties(image_info, &properties.imageFormatProperties), nil
}

image_memory_requirements :: proc(vk_device: vk.Device, image_info: ^vk.ImageCreateInfo) -> vk.MemoryRequirements {
	req_info := vk.DeviceImageMemoryRequirements{sType = .DEVICE_IMAGE_MEMORY_REQUIREMENTS, pCreateInfo = image_info}
	req := vk.MemoryRequirements2{sType = .MEMORY_REQUIREMENTS_2}
	vk.GetDeviceImageMemoryRequirements(vk_device, &req_info, &req)
	return req.memoryRequirements
}

select_texture_memory_type :: proc(
	physical_device: vk.PhysicalDevice,
	vk_device: vk.Device,
	limits: ^vk.PhysicalDeviceLimits,
	mem_props: ^vk.PhysicalDeviceMemoryProperties,
	format_features: ^[FORMAT_COUNT]vk.FormatFeatureFlags2,
	queue_families: []u32,
	loc := #caller_location,
) -> (mem_type: u32, heap_alignment: u64, ok: bool, err: Error) {
	heap_alignment = 16
	color_features := format_features[Format.Rgba8_Unorm]
	if .SAMPLED_IMAGE not_in color_features do return 0, heap_alignment, false, nil

	probe_2d := min(limits.maxImageDimension2D, 2048)
	concurrent := len(queue_families) > 1
	image_info := vk.ImageCreateInfo{
		sType                 = .IMAGE_CREATE_INFO,
		imageType             = .D2,
		format                = .R8G8B8A8_UNORM,
		extent                = {probe_2d, probe_2d, 1},
		mipLevels             = 1,
		arrayLayers           = 1,
		samples               = {._1},
		tiling                = .OPTIMAL,
		usage                 = {.SAMPLED, .COLOR_ATTACHMENT} if (.COLOR_ATTACHMENT in color_features) else {.SAMPLED},
		sharingMode           = .CONCURRENT if concurrent else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(queue_families)) if concurrent else 0,
		pQueueFamilyIndices   = raw_data(queue_families) if concurrent else nil,
		initialLayout         = .UNDEFINED,
	}
	if _, supported := supports_image_create_info(physical_device, &image_info, loc) or_return; !supported {
		image_info.usage = {.SAMPLED}
		if _, fb_ok := supports_image_create_info(physical_device, &image_info, loc) or_return; !fb_ok do return 0, heap_alignment, false, nil
	}
	color_req := image_memory_requirements(vk_device, &image_info)
	mem_bits := color_req.memoryTypeBits
	heap_alignment = max(heap_alignment, u64(color_req.alignment))

	broad_req_f := required_format_features({.Sampled, .Storage, .Transfer_Destination})
	if (format_features[Format.Rgba32_Float] & broad_req_f) == broad_req_f {
		probe_3d := min(limits.maxImageDimension3D, 2048)
		image_info.imageType = .D3
		image_info.format    = .R32G32B32A32_SFLOAT
		image_info.extent    = {probe_3d, probe_3d, min(probe_3d, 4)}
		image_info.mipLevels = 32 - intrinsics.count_leading_zeros(probe_3d)
		image_info.usage     = {.SAMPLED, .STORAGE, .TRANSFER_DST}
		if _, supported := supports_image_create_info(physical_device, &image_info, loc) or_return; supported {
			req_3d := image_memory_requirements(vk_device, &image_info)
			if (mem_bits & req_3d.memoryTypeBits) != 0 do mem_bits &= req_3d.memoryTypeBits
			heap_alignment = max(heap_alignment, u64(req_3d.alignment))
		}
	}

	for format in ([?]Format{.D16_Unorm, .D24_Unorm_S8_Uint, .D32_Float, .S8_Uint, .D32_Float_S8_Uint}) {
		features := format_features[format]
		compat_usage := depth_stencil_probe_usage(format, features)
		if compat_usage == {} do continue
		image_info.imageType = .D2
		image_info.format    = to_vk_format(format)
		image_info.extent    = {1, 1, 1}
		image_info.mipLevels = 1
		image_info.usage     = compat_usage
		compat_props, compat_ok := supports_image_create_info(physical_device, &image_info, loc) or_return
		if !compat_ok do continue

		image_info.extent = {512, 512, 1}
		if .SAMPLED_IMAGE in features && .DEPTH_STENCIL_ATTACHMENT in features {
			image_info.usage = {.SAMPLED, .DEPTH_STENCIL_ATTACHMENT}
		}
		supported: bool
		if image_info.usage == compat_usage {
			supported = fits_image_format_properties(&image_info, &compat_props)
		} else {
			_, supported = supports_image_create_info(physical_device, &image_info, loc) or_return
		}
		if !supported && image_info.usage != compat_usage {
			image_info.usage = compat_usage
			supported = fits_image_format_properties(&image_info, &compat_props)
		}
		if !supported {
			image_info.extent, image_info.usage = {1, 1, 1}, compat_usage
		}
		req := image_memory_requirements(vk_device, &image_info)
		mem_bits &= req.memoryTypeBits
		heap_alignment = max(heap_alignment, u64(req.alignment))
	}

	mem_type, ok = find_memory_type(mem_props, mem_bits, {.DEVICE_LOCAL}, {}, 1, {.HOST_VISIBLE})
	return mem_type, heap_alignment, ok, nil
}

optimal_format_features :: proc(physical_device: vk.PhysicalDevice, format: Format) -> vk.FormatFeatureFlags2 {
	p3 := vk.FormatProperties3{sType = .FORMAT_PROPERTIES_3}
	p2 := vk.FormatProperties2{sType = .FORMAT_PROPERTIES_2, pNext = &p3}
	vk.GetPhysicalDeviceFormatProperties2(physical_device, to_vk_format(format), &p2)
	return p3.optimalTilingFeatures
}

// -----------------------------------------------------------------------------
// Presentation Contexts & Retirement Helpers
// -----------------------------------------------------------------------------

create_present_context :: proc(vk_device: vk.Device, loc := #caller_location) -> (ctx: Present_Context, err: Error) {
	defer if err != nil do destroy_present_context(vk_device, &ctx, loc)
	sem_info   := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
	fence_info := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	vk_check(vk.CreateSemaphore(vk_device, &sem_info, nil, &ctx.acquired), "vkCreateSemaphore (acquire)", 0, loc) or_return
	vk_check(vk.CreateSemaphore(vk_device, &sem_info, nil, &ctx.rendered), "vkCreateSemaphore (present)", 0, loc) or_return
	vk_check(vk.CreateFence(vk_device, &fence_info, nil, &ctx.presented), "vkCreateFence", 0, loc) or_return
	return ctx, nil
}

destroy_present_context :: proc(vk_device: vk.Device, ctx: ^Present_Context, loc := #caller_location) {
	assert(!ctx.present_pending, "cannot destroy present context while presentation is pending", loc)
	if vk_device != nil {
		if ctx.acquired  != 0 do vk.DestroySemaphore(vk_device, ctx.acquired, nil)
		if ctx.rendered  != 0 do vk.DestroySemaphore(vk_device, ctx.rendered, nil)
		if ctx.presented != 0 do vk.DestroyFence(vk_device, ctx.presented, nil)
	}
	ctx^ = {}
}

device_poll_presentation_retirement :: proc(d: ^Device, loc := #caller_location) -> Error {
	if d.presentation_retirement == 0 || d.completed_presentation_retirement == d.presentation_retirement_value do return nil
	completed: u64
	vk_check(vk.GetSemaphoreCounterValue(d.device, d.presentation_retirement, &completed), "vkGetSemaphoreCounterValue (presentation)", 0, loc) or_return
	assert(completed >= d.completed_presentation_retirement && completed <= d.presentation_retirement_value, "presentation retirement counter out of range", loc)
	if completed == d.completed_presentation_retirement do return nil
	d.completed_presentation_retirement = completed
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, completed)
	return nil
}

device_wait_presentation_retirement :: proc(d: ^Device, value: u64, loc := #caller_location) -> Error {
	assert(value <= d.presentation_retirement_value, "cannot wait beyond signaled presentation retirement value", loc)
	if value <= d.completed_presentation_retirement {
		swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
		return nil
	}
	val := value
	wait_info := vk.SemaphoreWaitInfo{sType = .SEMAPHORE_WAIT_INFO, semaphoreCount = 1, pSemaphores = &d.presentation_retirement, pValues = &val}
	vk_check(vk.WaitSemaphores(d.device, &wait_info, ~u64(0)), "vkWaitSemaphores (presentation)", 0, loc) or_return
	d.completed_presentation_retirement = value
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, value)
	return nil
}

device_next_presentation_retirement :: proc(d: ^Device, loc := #caller_location) -> (next: u64, err: Error) {
	next = d.presentation_retirement_value + 1
	if next - d.completed_presentation_retirement > d.max_timeline_value_difference {
		device_poll_presentation_retirement(d, loc) or_return
		if next - d.completed_presentation_retirement > d.max_timeline_value_difference {
			device_wait_presentation_retirement(d, next - d.max_timeline_value_difference, loc) or_return
		}
		assert(next - d.completed_presentation_retirement <= d.max_timeline_value_difference, "timeline value difference still exceeds device limit", loc)
	}
	d.presentation_retirement_value = next
	return next, nil
}

device_queue_retired_swapchain :: proc(d: ^Device, retired: ^Retired_Swapchain, loc := #caller_location) -> Error {
	assert(retired.handle != 0 && len(retired.views) != 0, "retired swapchain must hold handle and views", loc)
	for view in retired.views {
		assert(view != 0, "retired swapchain view must be valid", loc)
		swapchain_delete_queue_push(&d.swapchain_delete_queue, d.presentation_retirement_value, retired.handle, view, loc) or_return
	}
	retired^ = {}
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

device_finish_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) -> Error {
	assert(!ctx.present_pending && ctx.swapchain != 0, "present context must have completed a swapchain present", loc)
	completed_swapchain := ctx.swapchain
	ctx.swapchain = 0
	for &retired in d.retired_swapchains {
		if retired.handle != completed_swapchain do continue
		for &pending in d.present_contexts {
			if pending.present_pending && pending.swapchain == completed_swapchain do return nil
		}
		return device_queue_retired_swapchain(d, &retired, loc)
	}
	return nil
}

device_wait_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) -> Error {
	if !ctx.present_pending do return nil
	vk_check(vk.WaitForFences(d.device, 1, &ctx.presented, true, ~u64(0)), "vkWaitForFences (present)", 0, loc) or_return
	ctx.present_pending = false
	return device_finish_present_context(d, ctx, loc)
}

device_poll_present_contexts :: proc(d: ^Device, loc := #caller_location) -> Error {
	for i: u32 = 0; i < d.present_context_count; i += 1 {
		ctx := &d.present_contexts[i]
		if !ctx.present_pending do continue
		res := vk.GetFenceStatus(d.device, ctx.presented)
		if res == .NOT_READY do continue
		vk_check(res, "vkGetFenceStatus (present)", 0, loc) or_return
		ctx.present_pending = false
		device_finish_present_context(d, ctx, loc) or_return
	}
	return nil
}

device_drain_contexts :: proc(d: ^Device, loc := #caller_location) -> Error {
	device_wait_presentation_retirement(d, d.presentation_retirement_value, loc) or_return
	for i: u32 = 0; i < d.present_context_count; i += 1 {
		device_wait_present_context(d, &d.present_contexts[i], loc) or_return
	}
	for &retired in d.retired_swapchains {
		assert(retired.handle == 0, "retired swapchain still pending after draining contexts", loc)
	}
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

// -----------------------------------------------------------------------------
// Physical Device Inspection & Descriptor Layout Creation
// -----------------------------------------------------------------------------

inspect_candidate :: proc(
	physical_device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
	loader_version: u32,
	khr_surface_maint, ext_surface_maint, want_timestamps: bool,
	overrides: Feature_Overrides,
	loc := #caller_location,
) -> (cand: Candidate, compatible: bool, err: Error) {
	extensions: [MAX_DEVICE_EXTENSIONS]vk.ExtensionProperties
	ext_count := u32(len(extensions))
	check_vk_enum(
		vk.EnumerateDeviceExtensionProperties(physical_device, nil, &ext_count, raw_data(extensions[:])),
		"vkEnumerateDeviceExtensionProperties", .No_Compatible_Device, "device extension list exceeded capacity", loc,
	) or_return
	exts := extensions[:ext_count]

	ext := Candidate_Ext_Support{
		has_surface           = surface != 0,
		swapchain             = has_extension_name(exts, vk.KHR_SWAPCHAIN_EXTENSION_NAME),
		khr_swapchain_maint   = !overrides.disable_swapchain_maintenance && surface != 0 && khr_surface_maint && has_extension_name(exts, vk.KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME),
		ext_swapchain_maint   = !overrides.disable_swapchain_maintenance && surface != 0 && ext_surface_maint && has_extension_name(exts, vk.EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME),
		heap                  = !overrides.disable_descriptor_heap && has_extension_name(exts, vk.EXT_DESCRIPTOR_HEAP_EXTENSION_NAME),
		untyped_pointers      = has_extension_name(exts, vk.KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME),
		maintenance5          = has_extension_name(exts, vk.KHR_MAINTENANCE_5_EXTENSION_NAME),
		descriptor_buffer     = has_extension_name(exts, vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME),
		address_commands      = has_extension_name(exts, vk.KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME),
		unified_image_layouts = has_extension_name(exts, vk.KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME),
	}
	if ext.has_surface && !ext.swapchain {
		cand.missing_extension = string(vk.KHR_SWAPCHAIN_EXTENSION_NAME)
		return cand, false, nil
	}

	v12_props  := vk.PhysicalDeviceVulkan12Properties{sType = .PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES}
	heap_props := vk.PhysicalDeviceDescriptorHeapPropertiesEXT{sType = .PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT}
	desc_props := vk.PhysicalDeviceDescriptorBufferPropertiesEXT{sType = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT}
	props2     := vk.PhysicalDeviceProperties2{sType = .PHYSICAL_DEVICE_PROPERTIES_2, pNext = &v12_props}
	tail := &v12_props.pNext
	if ext.heap              { tail^ = &heap_props; tail = &heap_props.pNext }
	if ext.descriptor_buffer { tail^ = &desc_props; tail = &desc_props.pNext }
	vk.GetPhysicalDeviceProperties2(physical_device, &props2)
	v12_props.pNext, heap_props.pNext, desc_props.pNext = nil, nil, nil

	if props2.properties.apiVersion < vk.API_VERSION_1_3 {
		cand.rejection_reason = "Vulkan 1.3 or newer is required"
		return cand, false, nil
	}
	has_m5 := (loader_version >= vk.API_VERSION_1_4 && props2.properties.apiVersion >= vk.API_VERSION_1_4) || ext.maintenance5
	can_try_heap := ext.heap && ext.untyped_pointers && has_m5
	if !can_try_heap && !ext.descriptor_buffer {
		cand.missing_extension = string(vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) if overrides.disable_descriptor_heap else "VK_EXT_descriptor_heap (+ VK_KHR_shader_untyped_pointers + maintenance5) or VK_EXT_descriptor_buffer"
		return cand, false, nil
	}

	mem_props: vk.PhysicalDeviceMemoryProperties
	vk.GetPhysicalDeviceMemoryProperties(physical_device, &mem_props)
	if !has_usable_cpu_visible_memory(&mem_props) {
		cand.rejection_reason = "no usable host-visible coherent memory type"
		return cand, false, nil
	}

	features: Queried_Features
	init_queried_features(&features, {
		maintenance5          = has_m5,
		descriptor_heap       = can_try_heap,
		descriptor_buffer     = ext.descriptor_buffer,
		address_commands      = ext.address_commands,
		unified_image_layouts = ext.unified_image_layouts,
		swapchain_maintenance = ext.khr_swapchain_maint || ext.ext_swapchain_maint,
	})
	vk.GetPhysicalDeviceFeatures2(physical_device, &features.core)

	eval, eval_ok := evaluate_candidate_features(ext, props2.properties.apiVersion, loader_version, &features, &props2.properties, &heap_props, overrides)
	if !eval_ok do return eval, false, nil

	fam_count: u32
	vk.GetPhysicalDeviceQueueFamilyProperties(physical_device, &fam_count, nil)
	if fam_count > MAX_QUEUE_FAMILIES do return {}, false, nil
	families: [MAX_QUEUE_FAMILIES]vk.QueueFamilyProperties
	vk.GetPhysicalDeviceQueueFamilyProperties(physical_device, &fam_count, &families[0])

	present_ok: [MAX_QUEUE_FAMILIES]bool
	for i: u32 = 0; i < fam_count; i += 1 {
		if surface == 0 || .GRAPHICS not_in families[i].queueFlags || .COMPUTE not_in families[i].queueFlags {
			present_ok[i] = true
			continue
		}
		supported: b32
		vk_check(vk.GetPhysicalDeviceSurfaceSupportKHR(physical_device, i, surface, &supported), "vkGetPhysicalDeviceSurfaceSupportKHR", 0, loc) or_return
		present_ok[i] = bool(supported)
	}
	q_sel, q_ok := select_queue_families(families[:fam_count], present_ok[:fam_count], want_timestamps && bool(features.vulkan12.hostQueryReset), overrides.disable_multi_queue)
	if !q_ok do return {}, false, nil

	eval.physical_device               = physical_device
	eval.queues                        = q_sel
	eval.properties                    = props2.properties
	eval.memory_properties             = mem_props
	eval.vulkan12_properties           = v12_props
	eval.heap_properties               = heap_props
	eval.descriptor_properties         = desc_props
	eval.caps.has_dedicated_compute_queue  = q_sel.present[1]
	eval.caps.has_dedicated_transfer_queue = q_sel.present[2]
	eval.caps.copy_texture_granularity     = q_sel.granularity if q_sel.present[2] else {1, 1, 1}
	return eval, true, nil
}

create_descriptor_bindings :: proc(d: ^Device, loc := #caller_location) -> Error {
	if d.descriptor_heap {
		lim := compute_descriptor_heap_limits(&d.heap_properties, loc) or_return
		d.resource_descriptor_stride, d.sampler_descriptor_stride = lim.resource_stride, lim.sampler_stride
		d.max_sampled_descriptors, d.max_storage_descriptors, d.max_sampler_descriptors = lim.max_sampled, lim.max_storage, lim.max_sampler
		return nil
	}

	limits, props := d.physical_properties.limits, d.descriptor_properties
	if props.maxDescriptorBufferBindings < 2 || props.maxResourceDescriptorBufferBindings == 0 ||
	   props.maxSamplerDescriptorBufferBindings == 0 || limits.maxBoundDescriptorSets < 3 {
		return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer binding limits are insufficient", loc)
	}
	if props.sampledImageDescriptorSize <= 0 || props.storageImageDescriptorSize <= 0 || props.samplerDescriptorSize <= 0 {
		return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer descriptor sizes are invalid", loc)
	}

	types        := [3]vk.DescriptorType{.SAMPLED_IMAGE, .STORAGE_IMAGE, .SAMPLER}
	set_limits   := [3]u32{limits.maxDescriptorSetSampledImages, limits.maxDescriptorSetStorageImages, limits.maxDescriptorSetSamplers}
	stage_limits := [3]u32{limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorStorageImages, limits.maxPerStageDescriptorSamplers}
	binding_flags := vk.DescriptorBindingFlags{.VARIABLE_DESCRIPTOR_COUNT}
	flags_info := vk.DescriptorSetLayoutBindingFlagsCreateInfo{sType = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, bindingCount = 1, pBindingFlags = &binding_flags}

	sampler_limit := min(set_limits[2], stage_limits[2], limits.maxPerStageResources / 3)
	image_limit := (limits.maxPerStageResources - sampler_limit) / 2 if limits.maxPerStageResources > sampler_limit else 0

	for i := 0; i < 3; i += 1 {
		count := min(set_limits[i], stage_limits[i], sampler_limit if i == 2 else image_limit)
		if count == 0 do return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer set count limit is zero", loc)
		binding := vk.DescriptorSetLayoutBinding{binding = 0, descriptorType = types[i], descriptorCount = 1, stageFlags = WVK_SHADER_STAGES}
		layout_info := vk.DescriptorSetLayoutCreateInfo{sType = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext = &flags_info, flags = {.DESCRIPTOR_BUFFER_EXT}, bindingCount = 1, pBindings = &binding}
		var_sup := vk.DescriptorSetVariableDescriptorCountLayoutSupport{sType = .DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT}
		sup := vk.DescriptorSetLayoutSupport{sType = .DESCRIPTOR_SET_LAYOUT_SUPPORT, pNext = &var_sup}
		vk.GetDescriptorSetLayoutSupport(d.device, &layout_info, &sup)
		if !sup.supported || var_sup.maxVariableDescriptorCount == 0 {
			return unsupported_err(.Descriptor_Limit_Exceeded, "variable descriptor count layout unsupported", loc)
		}
		binding.descriptorCount = min(count, var_sup.maxVariableDescriptorCount)
		vk.GetDescriptorSetLayoutSupport(d.device, &layout_info, &sup)
		if !sup.supported do return unsupported_err(.Descriptor_Limit_Exceeded, "descriptor buffer set layout unsupported", loc)
		vk_check(vk.CreateDescriptorSetLayout(d.device, &layout_info, nil, &d.descriptor_layouts[i]), "vkCreateDescriptorSetLayout (descriptor buffer)", 0, loc) or_return
		d.descriptor_counts[i] = binding.descriptorCount
		vk.GetDescriptorSetLayoutBindingOffsetEXT(d.device, d.descriptor_layouts[i], 0, &d.descriptor_offsets[i])
	}

	lim := compute_descriptor_buffer_limits(&limits, &props, d.descriptor_counts, d.descriptor_offsets, loc) or_return
	d.resource_descriptor_stride, d.sampler_descriptor_stride = lim.resource_stride, lim.sampler_stride
	d.max_sampled_descriptors, d.max_storage_descriptors, d.max_sampler_descriptors = lim.max_sampled, lim.max_storage, lim.max_sampler

	push_range := vk.PushConstantRange{stageFlags = WVK_SHADER_STAGES, offset = 0, size = size_of(u64)}
	pipe_info := vk.PipelineLayoutCreateInfo{
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = u32(len(d.descriptor_layouts)),
		pSetLayouts            = &d.descriptor_layouts[0],
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &push_range,
	}
	return vk_check(vk.CreatePipelineLayout(d.device, &pipe_info, nil, &d.pipeline_layout), "vkCreatePipelineLayout", 0, loc)
}

// -----------------------------------------------------------------------------
// Swapchain Imperative Lifecycle
// -----------------------------------------------------------------------------

retire_swapchain_handle :: proc(swapchain: ^Swapchain, loc := #caller_location) -> Error {
	device := swapchain.state
	if swapchain.handle == 0 {
		assert(swapchain.image_count == 0, "empty swapchain must have zero images", loc)
		swapchain.width, swapchain.height = 0, 0
		return nil
	}
	if !device.swapchain_maintenance {
		main_q := device_queue(device, .Main)
		sync.mutex_lock(&main_q.mutex)
		wait_res := vk.QueueWaitIdle(main_q.queue)
		sync.mutex_unlock(&main_q.mutex)
		vk_check(wait_res, "vkQueueWaitIdle (swapchain retirement)", 0, loc) or_return
		device_drain_contexts(device, loc) or_return
		for i: u32 = 0; i < swapchain.image_count; i += 1 {
			if swapchain.render_views[i].view != 0 do vk.DestroyImageView(device.device, swapchain.render_views[i].view, nil)
			if swapchain.rendered[i] != 0          do vk.DestroySemaphore(device.device, swapchain.rendered[i], nil)
			swapchain.render_views[i], swapchain.rendered[i], swapchain.images[i], swapchain.initialized[i] = {}, 0, 0, false
		}
		vk.DestroySwapchainKHR(device.device, swapchain.handle, nil)
		swapchain.image_count, swapchain.handle, swapchain.width, swapchain.height = 0, 0, 0, 0
		return nil
	}

	device_poll_present_contexts(device, loc) or_return
	retired := Retired_Swapchain{handle = swapchain.handle}
	for i: u32 = 0; i < swapchain.image_count; i += 1 {
		append(&retired.views, swapchain.render_views[i].view)
		swapchain.render_views[i], swapchain.images[i], swapchain.initialized[i] = {}, 0, false
	}
	swapchain.image_count, swapchain.handle, swapchain.width, swapchain.height = 0, 0, 0, 0

	present_pending := false
	for i: u32 = 0; i < device.present_context_count; i += 1 {
		if ctx := &device.present_contexts[i]; ctx.present_pending && ctx.swapchain == retired.handle {
			present_pending = true
			break
		}
	}
	if !present_pending do return device_queue_retired_swapchain(device, &retired, loc)
	for &slot in device.retired_swapchains {
		if slot.handle == 0 {
			slot = retired
			return nil
		}
	}
	for i: u32 = 0; i < device.present_context_count; i += 1 {
		if ctx := &device.present_contexts[i]; ctx.present_pending && ctx.swapchain == retired.handle {
			device_wait_present_context(device, ctx, loc) or_return
		}
	}
	return device_queue_retired_swapchain(device, &retired, loc)
}

destroy_owned_swapchain :: proc(device: ^Device, loc := #caller_location) {
	if device.swapchain == nil do return
	swapchain := device.swapchain
	assert(!swapchain.acquired && device.acquired_swapchain != swapchain, "swapchain destroyed while acquired", loc)
	_ = retire_swapchain_handle(swapchain, loc)
	swapchain.state = nil
	free(swapchain, device.allocator, loc)
	device.swapchain = nil
}

swapchain_surface_configuration_changed :: proc(swapchain: ^Swapchain, loc := #caller_location) -> (changed: bool, err: Error) {
	caps: vk.SurfaceCapabilitiesKHR
	vk_check(vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(swapchain.state.physical_device, swapchain.state.surface, &caps), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", 0, loc) or_return
	return swapchain_config_changed(&caps, swapchain.width, swapchain.height, swapchain.transform, swapchain.composite_alpha, swapchain.fallback_width, swapchain.fallback_height, swapchain.has_fallback_extent), nil
}

recreate_swapchain :: proc(swapchain: ^Swapchain, loc := #caller_location) -> (err: Error) {
	device := swapchain.state
	assert(!swapchain.acquired && device.acquired_swapchain == nil, "cannot recreate swapchain while an image is acquired", loc)

	vk_modes: [MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	mode_count: u32
	vk_check(vk.GetPhysicalDeviceSurfacePresentModesKHR(device.physical_device, device.surface, &mode_count, nil), "vkGetPhysicalDeviceSurfacePresentModesKHR", 0, loc) or_return
	if mode_count == 0 do return unsupported_err(.Present_Mode_Unsupported, "surface exposes no present modes", loc)
	mode_count = min(mode_count, MAX_SURFACE_PRESENT_MODES)
	vk_check(vk.GetPhysicalDeviceSurfacePresentModesKHR(device.physical_device, device.surface, &mode_count, &vk_modes[0]), "vkGetPhysicalDeviceSurfacePresentModesKHR", 0, loc) or_return

	present_mode := swapchain.present_mode
	supported_modes, pm_ok := collect_supported_present_modes(vk_modes[:mode_count], present_mode)
	swapchain.supported_present_modes = supported_modes
	if !pm_ok do return unsupported_err(.Present_Mode_Unsupported, "requested present mode is not supported by surface", loc)

	caps: vk.SurfaceCapabilitiesKHR
	raw_compat: [MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	raw_compat_count: u32
	if device.swapchain_maintenance {
		pm_info   := vk.SurfacePresentModeKHR{sType = .SURFACE_PRESENT_MODE_KHR, presentMode = present_mode}
		surf_info := vk.PhysicalDeviceSurfaceInfo2KHR{sType = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, pNext = &pm_info, surface = device.surface}
		compat    := vk.SurfacePresentModeCompatibilityKHR{sType = .SURFACE_PRESENT_MODE_COMPATIBILITY_KHR}
		caps2     := vk.SurfaceCapabilities2KHR{sType = .SURFACE_CAPABILITIES_2_KHR, pNext = &compat}
		vk_check(vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &surf_info, &caps2), "vkGetPhysicalDeviceSurfaceCapabilities2KHR", 0, loc) or_return
		if n := min(compat.presentModeCount, MAX_SURFACE_PRESENT_MODES); n > 0 {
			compat.presentModeCount, compat.pPresentModes = n, &raw_compat[0]
			vk_check(vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &surf_info, &caps2), "vkGetPhysicalDeviceSurfaceCapabilities2KHR", 0, loc) or_return
			raw_compat_count = compat.presentModeCount
		}
		caps = caps2.surfaceCapabilities
	} else {
		vk_check(vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(device.physical_device, device.surface, &caps), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", 0, loc) or_return
	}

	extent, extent_ok := resolve_surface_extent(&caps, swapchain.fallback_width, swapchain.fallback_height, swapchain.has_fallback_extent)
	if !extent_ok do return unsupported_err(.Surface_Configuration, "surface has variable extent without fallback dimensions", loc)
	if .COLOR_ATTACHMENT not_in caps.supportedUsageFlags do return unsupported_err(.Surface_Configuration, "surface does not support VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT", loc)

	formats: [MAX_SURFACE_FORMATS]vk.SurfaceFormatKHR
	fmt_count: u32
	vk_check(vk.GetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &fmt_count, nil), "vkGetPhysicalDeviceSurfaceFormatsKHR", 0, loc) or_return
	if fmt_count == 0 || fmt_count > MAX_SURFACE_FORMATS do return unsupported_err(.Swapchain_Format_Unsupported, "surface format count is invalid or exceeds limit", loc)
	vk_check(vk.GetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &fmt_count, &formats[0]), "vkGetPhysicalDeviceSurfaceFormatsKHR", 0, loc) or_return

	requested_format := to_vk_format(swapchain.format)
	if !surface_supports_format(formats[:fmt_count], requested_format, swapchain.color_space) {
		return unsupported_err(.Swapchain_Format_Unsupported, "requested swapchain format or color space is unsupported", loc)
	}
	if extent.width == 0 || extent.height == 0 {
		swapchain.width, swapchain.height, swapchain.recreate_required = 0, 0, true
		clear(&swapchain.compatible_present_modes)
		return nil
	}

	min_img, max_img := caps.minImageCount, caps.maxImageCount
	compatible_modes: [dynamic; MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	append(&compatible_modes, present_mode)
	for cand_vk in raw_compat[:raw_compat_count] {
		if cand_vk == present_mode do continue
		cand_mode, known := from_vk_present_mode(cand_vk)
		if !known || cand_mode not_in supported_modes do continue
		dup := false
		for existing in compatible_modes do if existing == cand_vk { dup = true; break }
		if dup do continue

		c_pm   := vk.SurfacePresentModeKHR{sType = .SURFACE_PRESENT_MODE_KHR, presentMode = cand_vk}
		c_surf := vk.PhysicalDeviceSurfaceInfo2KHR{sType = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, pNext = &c_pm, surface = device.surface}
		c_caps := vk.SurfaceCapabilities2KHR{sType = .SURFACE_CAPABILITIES_2_KHR}
		if vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &c_surf, &c_caps) != .SUCCESS do continue
		c_min := max(min_img, c_caps.surfaceCapabilities.minImageCount)
		c_max := c_caps.surfaceCapabilities.maxImageCount if max_img == 0 else (max_img if c_caps.surfaceCapabilities.maxImageCount == 0 else min(max_img, c_caps.surfaceCapabilities.maxImageCount))
		if c_min > MAX_SWAPCHAIN_IMAGES || (c_max != 0 && c_min > c_max) do continue
		min_img, max_img = c_min, c_max
		append(&compatible_modes, cand_vk)
	}

	requested_images, img_ok := choose_swapchain_image_count(device.present_context_count, min_img, max_img)
	if !img_ok do return unsupported_err(.Surface_Configuration, "requested swapchain image count is unsupported", loc)
	composite_alpha := choose_composite_alpha(caps.supportedCompositeAlpha)
	if composite_alpha == {} do return unsupported_err(.Surface_Configuration, "surface exposes no supported composite alpha mode", loc)

	present_modes_info := vk.SwapchainPresentModesCreateInfoKHR{
		sType            = .SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR,
		presentModeCount = u32(len(compatible_modes)),
		pPresentModes    = raw_data(compatible_modes[:]),
	}
	when ODIN_PLATFORM_SUBTARGET == .Android {
		sharing_mode, q_count, q_indices := vk.SharingMode.EXCLUSIVE, u32(0), ([^]u32)(nil)
	} else {
		concurrent := len(device.queue_families) > 1
		sharing_mode := vk.SharingMode.CONCURRENT if concurrent else vk.SharingMode.EXCLUSIVE
		q_count      := u32(len(device.queue_families)) if concurrent else 0
		q_indices    := raw_data(device.queue_families[:]) if concurrent else nil
	}
	create_info := vk.SwapchainCreateInfoKHR{
		sType                 = .SWAPCHAIN_CREATE_INFO_KHR,
		pNext                 = &present_modes_info if device.swapchain_maintenance else nil,
		surface               = device.surface,
		minImageCount         = requested_images,
		imageFormat           = requested_format,
		imageColorSpace       = swapchain.color_space,
		imageExtent           = extent,
		imageArrayLayers      = 1,
		imageUsage            = {.COLOR_ATTACHMENT},
		imageSharingMode      = sharing_mode,
		queueFamilyIndexCount = q_count,
		pQueueFamilyIndices   = q_indices,
		preTransform          = caps.currentTransform,
		compositeAlpha        = composite_alpha,
		presentMode           = present_mode,
		clipped               = true,
		oldSwapchain          = swapchain.handle,
	}

	new_handle: vk.SwapchainKHR
	views: [MAX_SWAPCHAIN_IMAGES]vk.ImageView
	rendered: [MAX_SWAPCHAIN_IMAGES]vk.Semaphore
	retired_old := false
	defer if err != nil {
		for sem in rendered do if sem != 0 do vk.DestroySemaphore(device.device, sem, nil)
		for view in views   do if view != 0 do vk.DestroyImageView(device.device, view, nil)
		if new_handle != 0  do vk.DestroySwapchainKHR(device.device, new_handle, nil)
		if !retired_old     do _ = retire_swapchain_handle(swapchain, loc)
	}

	vk_check(vk.CreateSwapchainKHR(device.device, &create_info, nil, &new_handle), "vkCreateSwapchainKHR", 0, loc) or_return

	images: [MAX_SWAPCHAIN_IMAGES]vk.Image
	image_count: u32
	vk_check(vk.GetSwapchainImagesKHR(device.device, new_handle, &image_count, nil), "vkGetSwapchainImagesKHR", 0, loc) or_return
	if image_count == 0 || image_count > MAX_SWAPCHAIN_IMAGES {
		return unsupported_err(.Surface_Configuration, "swapchain image count is invalid or exceeds limit", loc)
	}
	vk_check(vk.GetSwapchainImagesKHR(device.device, new_handle, &image_count, &images[0]), "vkGetSwapchainImagesKHR", 0, loc) or_return

	for i: u32 = 0; i < image_count; i += 1 {
		view_info := vk.ImageViewCreateInfo{
			sType = .IMAGE_VIEW_CREATE_INFO, image = images[i], viewType = .D2, format = requested_format,
			subresourceRange = {aspectMask = {.COLOR}, levelCount = 1, layerCount = 1},
		}
		vk_check(vk.CreateImageView(device.device, &view_info, nil, &views[i]), "vkCreateImageView (swapchain)", 0, loc) or_return
	}
	if !device.swapchain_maintenance {
		sem_info := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
		for i: u32 = 0; i < image_count; i += 1 {
			vk_check(vk.CreateSemaphore(device.device, &sem_info, nil, &rendered[i]), "vkCreateSemaphore (swapchain image)", 0, loc) or_return
		}
	}

	retired_old = true
	retire_swapchain_handle(swapchain, loc) or_return

	swapchain.handle                   = new_handle
	swapchain.image_count              = image_count
	swapchain.width, swapchain.height  = extent.width, extent.height
	swapchain.transform                = caps.currentTransform
	swapchain.composite_alpha          = composite_alpha
	swapchain.compatible_present_modes = compatible_modes
	swapchain.recreate_required        = false
	for i: u32 = 0; i < image_count; i += 1 {
		swapchain.images[i]       = images[i]
		swapchain.rendered[i]     = rendered[i]
		swapchain.render_views[i] = {state = device, view = views[i], width = extent.width, height = extent.height, swapchain_view = true}
	}
	return nil
}

// -----------------------------------------------------------------------------
// Barriers, Shader Modules, Descriptor Binding & Queue Submission
// -----------------------------------------------------------------------------

record_image_barriers :: proc(command_buffer: vk.CommandBuffer, barriers: []vk.ImageMemoryBarrier2, loc := #caller_location) {
	assert(command_buffer != nil && len(barriers) != 0, "record_image_barriers requires a command buffer and at least one barrier", loc)
	dep := vk.DependencyInfo{sType = .DEPENDENCY_INFO, imageMemoryBarrierCount = u32(len(barriers)), pImageMemoryBarriers = raw_data(barriers)}
	vk.CmdPipelineBarrier2(command_buffer, &dep)
}

flush_barriers :: proc(commands: ^Command_Buffer, loc := #caller_location) {
	assert(commands != nil, "flush_barriers called with a null command buffer", loc)
	has_mem := commands.pending_barrier.sType != nil
	has_img := commands.acquire_barrier.image != 0
	if !has_mem && !has_img do return
	dep := vk.DependencyInfo{
		sType                   = .DEPENDENCY_INFO,
		memoryBarrierCount      = 1 if has_mem else 0,
		pMemoryBarriers         = &commands.pending_barrier if has_mem else nil,
		imageMemoryBarrierCount = 1 if has_img else 0,
		pImageMemoryBarriers    = &commands.acquire_barrier if has_img else nil,
	}
	vk.CmdPipelineBarrier2(commands.command_buffer, &dep)
	commands.pending_barrier, commands.acquire_barrier = {}, {}
}

create_shader_module :: proc(vk_device: vk.Device, code: []byte, loc := #caller_location) -> (module: vk.ShaderModule, err: Error) {
	info := vk.ShaderModuleCreateInfo{sType = .SHADER_MODULE_CREATE_INFO, codeSize = len(code), pCode = (^u32)(raw_data(code))}
	vk_check(vk.CreateShaderModule(vk_device, &info, nil, &module), "vkCreateShaderModule", 0, loc) or_return
	return module, nil
}

bind_indices :: proc(commands: ^Command_Buffer, indices: Gpu_Ptr, type: Index_Type, loc := #caller_location) {
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, indices, loc)
		vk.CmdBindIndexBuffer(commands.command_buffer, buffer, vk.DeviceSize(offset), vk.IndexType(type))
		return
	}
	info := vk.BindIndexBuffer3InfoKHR{
		sType        = .BIND_INDEX_BUFFER_3_INFO_KHR,
		addressRange = {address = vk.DeviceAddress(uintptr(indices.ptr)), size = vk.DeviceSize(indices.size)},
		addressFlags = ADDRESS_FLAGS,
		indexType    = vk.IndexType(type),
	}
	vk.CmdBindIndexBuffer3KHR(commands.command_buffer, &info)
}

emit_root_pointer :: proc(commands: ^Command_Buffer, root: Gpu_Ptr, loc := #caller_location) {
	flush_barriers(commands, loc)
	if root.ptr == nil do return
	address := u64(uintptr(root.ptr))
	assert((address & 15) == 0, "root GPU address must be 16-byte aligned", loc)
	if commands.state.descriptor_heap {
		info := vk.PushDataInfoEXT{sType = .PUSH_DATA_INFO_EXT, data = {address = &address, size = size_of(address)}}
		vk.CmdPushDataEXT(commands.command_buffer, &info)
		return
	}
	vk.CmdPushConstants(commands.command_buffer, commands.state.pipeline_layout, WVK_SHADER_STAGES, 0, size_of(u64), &address)
}

bind_descriptor_buffers :: proc(commands: ^Command_Buffer) {
	bindings, count, sampler_binding := build_descriptor_buffer_bindings(commands.bound_texture_heap, commands.bound_sampler_heap)
	if count == 0 do return
	vk.CmdBindDescriptorBuffersEXT(commands.command_buffer, count, &bindings[0])
	layout := commands.state.pipeline_layout
	for point in ([2]vk.PipelineBindPoint{.GRAPHICS, .COMPUTE}) {
		if (vk.QueueFlag.GRAPHICS if point == .GRAPHICS else vk.QueueFlag.COMPUTE) not_in commands.queue_flags do continue
		if commands.bound_texture_heap != nil {
			indices := [2]u32{0, 0}
			offsets := [2]vk.DeviceSize{0, commands.bound_texture_heap.storage_offset}
			vk.CmdSetDescriptorBufferOffsetsEXT(commands.command_buffer, point, layout, 0, 2, &indices[0], &offsets[0])
		}
		if commands.bound_sampler_heap != nil {
			offset: vk.DeviceSize = 0
			vk.CmdSetDescriptorBufferOffsetsEXT(commands.command_buffer, point, layout, 2, 1, &sampler_binding, &offset)
		}
	}
}

submit_commands :: proc(
	device: ^Device,
	desc: Submit_Desc,
	queue_role: Queue,
	wait_semaphore, signal_semaphore: vk.Semaphore,
	fence: vk.Fence = 0,
	loc := #caller_location,
) -> Error {
	q := device_queue(device, queue_role)
	assert(desc.completion.semaphore != nil, "submit requires a non-nil completion timeline semaphore", loc)

	sync.mutex_lock(&q.mutex)
	defer sync.mutex_unlock(&q.mutex)

	clear(&q.command_submit_infos)
	epilogue_count := 0
	for cmd in desc.commands {
		assert(cmd != nil, "submit received a nil command buffer", loc)
		when ODIN_DEBUG do assert(cmd.family_index == q.family_index, "command buffer queue family does not match target Queue", loc)
		if cmd.has_epilogue do epilogue_count += 1
	}
	non_zero_resize(&q.command_submit_infos, len(desc.commands) + epilogue_count, loc) or_return
	epilogue_idx := len(desc.commands)
	for cmd, i in desc.commands {
		q.command_submit_infos[i] = {sType = .COMMAND_BUFFER_SUBMIT_INFO, commandBuffer = cmd.command_buffer, deviceMask = 1}
		if cmd.has_epilogue {
			q.command_submit_infos[epilogue_idx] = {sType = .COMMAND_BUFFER_SUBMIT_INFO, commandBuffer = cmd.epilogue, deviceMask = 1}
			epilogue_idx += 1
		}
	}

	wait_count := len(desc.waits) + (1 if wait_semaphore != 0 else 0)
	non_zero_resize(&q.wait_submit_infos, wait_count, loc) or_return
	for pt, i in desc.waits {
		assert(pt.semaphore != nil, "submit wait timeline semaphore must not be nil", loc)
		q.wait_submit_infos[i] = {sType = .SEMAPHORE_SUBMIT_INFO, semaphore = pt.semaphore.semaphore, value = pt.value, stageMask = {.ALL_COMMANDS}}
	}
	if wait_semaphore != 0 {
		q.wait_submit_infos[len(desc.waits)] = {sType = .SEMAPHORE_SUBMIT_INFO, semaphore = wait_semaphore, stageMask = {.COLOR_ATTACHMENT_OUTPUT}}
	}

	signal_infos: [dynamic; 3]vk.SemaphoreSubmitInfo
	append(&signal_infos, vk.SemaphoreSubmitInfo{sType = .SEMAPHORE_SUBMIT_INFO, semaphore = desc.completion.semaphore.semaphore, value = desc.completion.value, stageMask = {.ALL_COMMANDS}})
	if signal_semaphore != 0 {
		retire_val := device_next_presentation_retirement(device, loc) or_return
		append(&signal_infos, vk.SemaphoreSubmitInfo{sType = .SEMAPHORE_SUBMIT_INFO, semaphore = signal_semaphore, stageMask = {.ALL_COMMANDS}})
		append(&signal_infos, vk.SemaphoreSubmitInfo{sType = .SEMAPHORE_SUBMIT_INFO, semaphore = device.presentation_retirement, value = retire_val, stageMask = {.ALL_COMMANDS}})
	}

	submit_info := vk.SubmitInfo2{
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = u32(wait_count),
		pWaitSemaphoreInfos      = raw_data(q.wait_submit_infos) if wait_count > 0 else nil,
		commandBufferInfoCount   = u32(len(q.command_submit_infos)),
		pCommandBufferInfos      = raw_data(q.command_submit_infos) if len(q.command_submit_infos) > 0 else nil,
		signalSemaphoreInfoCount = u32(len(signal_infos)),
		pSignalSemaphoreInfos    = raw_data(signal_infos[:]),
	}
	vk_check(vk.QueueSubmit2(q.queue, 1, &submit_info, fence), "vkQueueSubmit2", 0, loc) or_return
	for cmd in desc.commands do cmd.submitted = true
	return nil
}
