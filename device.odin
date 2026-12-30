package wvk

import "base:runtime"
import "core:container/queue"
import "core:fmt"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Error Formatting
// -----------------------------------------------------------------------------

// Formats any `Error` variant into `buf` without heap allocation. Returns `""` for `nil`.
format_error :: proc(err: Error, buf: []byte) -> string {
	switch e in err {
	case nil:
		return ""
	case Vulkan_Error:
		if e.byte_count != 0 {
			return fmt.bprintf(
				buf,
				"%s failed: %v (%.2f MiB) at %s:%d",
				e.operation,
				e.result,
				f64(e.byte_count) / (1024.0 * 1024.0),
				e.location.file_path,
				e.location.line,
			)
		}
		return fmt.bprintf(
			buf,
			"%s failed: %v at %s:%d",
			e.operation,
			e.result,
			e.location.file_path,
			e.location.line,
		)
	case Unsupported_Error:
		if len(e.detail) > 0 {
			return fmt.bprintf(
				buf,
				"unsupported (%v): %s at %s:%d",
				e.reason,
				e.detail,
				e.location.file_path,
				e.location.line,
			)
		}
		return fmt.bprintf(
			buf,
			"unsupported (%v) at %s:%d",
			e.reason,
			e.location.file_path,
			e.location.line,
		)
	case Allocation_Error:
		if e.requested_bytes != 0 {
			return fmt.bprintf(
				buf,
				"allocation error (%v, %.2f MiB) at %s:%d",
				e.kind,
				f64(e.requested_bytes) / (1024.0 * 1024.0),
				e.location.file_path,
				e.location.line,
			)
		}
		return fmt.bprintf(
			buf,
			"allocation error (%v) at %s:%d",
			e.kind,
			e.location.file_path,
			e.location.line,
		)
	case runtime.Allocator_Error:
		return fmt.bprintf(buf, "host allocator error: %v", e)
	}
	return ""
}

// -----------------------------------------------------------------------------
// Device Creation & Destruction
// -----------------------------------------------------------------------------

/*
Creates a Vulkan 1.3+ graphics/compute/transfer device using Buffer Device Address (BDA) and
bindless descriptors: native `VK_EXT_descriptor_heap` when available (unless disabled via
`WVK_DISABLE_DESCRIPTOR_HEAP`), or automatic fallback to `VK_EXT_descriptor_buffer`.

`allocator` is stored on `Device` and used for all device-owned host allocations; every API call
forwards its `#caller_location` so `core:mem.Tracking_Allocator` reports exact user call sites.
*/
create_device :: proc(
	desc: Device_Desc = {timestamp_query_count = 256},
	allocator := context.allocator,
	loc := #caller_location,
) -> (device: ^Device, err: Error) {
	actual_desc := desc
	if actual_desc.desired_swapchain_image_count == 0 {
		actual_desc.desired_swapchain_image_count = DEFAULT_PRESENT_CONTEXTS
	}
	assert(actual_desc.desired_swapchain_image_count <= MAX_SWAPCHAIN_IMAGES, "desired_swapchain_image_count must be <= 8", loc)

	if !ensure_vulkan_loaded() {
		return nil, unsupported_err(.Vulkan_Loader_Unavailable, "failed to load Vulkan runtime library", loc)
	}

	present_setup, presentation := actual_desc.present.?

	loader_version: u32 = vk.API_VERSION_1_0
	vk_check(vk.EnumerateInstanceVersion(&loader_version), "vkEnumerateInstanceVersion", 0, loc) or_return
	if loader_version < vk.API_VERSION_1_3 {
		return nil, unsupported_err(.Vulkan_Version_Too_Old, "Vulkan 1.3 or newer is required", loc)
	}

	state := new(Device, allocator, loc) or_return
	defer if err != nil {
		destroy_device(state, loc)
	}
	state.allocator = allocator
	queue.init(&state.swapchain_delete_queue, 0, allocator, loc) or_return
	state.timestamp_query_count = actual_desc.timestamp_query_count
	state.texture_heap_alignment = 16
	state.texture_memory_type = vk.MAX_MEMORY_TYPES
	state.present_context_count = actual_desc.desired_swapchain_image_count if presentation else 0

	instance_extensions: [MAX_INSTANCE_EXTENSIONS]vk.ExtensionProperties
	instance_extension_count := enumerate_instance_extensions(instance_extensions[:], loc) or_return

	inst_ext_slice := instance_extensions[:instance_extension_count]
	state.swapchain_color_space_enabled = presentation && has_extension_name(inst_ext_slice, vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)
	has_surface_caps2 := presentation && has_extension_name(inst_ext_slice, vk.KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)
	khr_surface_maintenance1 := !WVK_DISABLE_SWAPCHAIN_MAINTENANCE && has_surface_caps2 && !WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE && has_extension_name(inst_ext_slice, vk.KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
	ext_surface_maintenance1 := !WVK_DISABLE_SWAPCHAIN_MAINTENANCE && has_surface_caps2 && has_extension_name(inst_ext_slice, vk.EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME)

	if presentation {
		for user_ext in present_setup.instance_extensions {
			if !has_extension_name(inst_ext_slice, user_ext) {
				return nil, unsupported_err(.Missing_Instance_Extension, string(user_ext), loc)
			}
		}
		if !has_extension_name(inst_ext_slice, vk.KHR_SURFACE_EXTENSION_NAME) {
			return nil, unsupported_err(.Missing_Instance_Extension, string(vk.KHR_SURFACE_EXTENSION_NAME), loc)
		}
		if actual_desc.swapchain_color_space != .Srgb && !state.swapchain_color_space_enabled {
			return nil, unsupported_err(.Color_Space_Unsupported, string(vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME), loc)
		}
	}

	enabled_instance_extensions: [dynamic; MAX_INSTANCE_EXTENSIONS]cstring
	enabled_layers: [dynamic; 1]cstring

	when ODIN_DEBUG {
		layers: [MAX_INSTANCE_LAYERS]vk.LayerProperties
		layer_count := enumerate_instance_layers(layers[:], loc) or_return
		debug_utils_available := has_extension_name(inst_ext_slice, vk.EXT_DEBUG_UTILS_EXTENSION_NAME)
		validation_available := has_layer_name(layers[:layer_count], "VK_LAYER_KHRONOS_validation")
		if debug_utils_available do add_unique_extension(&enabled_instance_extensions, vk.EXT_DEBUG_UTILS_EXTENSION_NAME)
		if validation_available {
			append(&enabled_layers, "VK_LAYER_KHRONOS_validation")
		}
	}

	if presentation {
		for user_ext in present_setup.instance_extensions {
			add_unique_extension(&enabled_instance_extensions, user_ext)
		}
		if state.swapchain_color_space_enabled {
			add_unique_extension(&enabled_instance_extensions, vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)
		}
		add_unique_extension(&enabled_instance_extensions, vk.KHR_SURFACE_EXTENSION_NAME)
		if has_surface_caps2 {
			add_unique_extension(&enabled_instance_extensions, vk.KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)
		}
		if khr_surface_maintenance1 {
			add_unique_extension(&enabled_instance_extensions, vk.KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
		}
		if ext_surface_maintenance1 {
			add_unique_extension(&enabled_instance_extensions, vk.EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
		}
	}

	app_info := vk.ApplicationInfo {
		sType              = .APPLICATION_INFO,
		pApplicationName   = "wvk application",
		applicationVersion = vk.MAKE_VERSION(0, 3, 0),
		pEngineName        = "wvk_hlsl",
		engineVersion      = vk.MAKE_VERSION(0, 3, 0),
		apiVersion         = vk.API_VERSION_1_4 if loader_version >= vk.API_VERSION_1_4 else vk.API_VERSION_1_3,
	}
	instance_info := vk.InstanceCreateInfo {
		sType                   = .INSTANCE_CREATE_INFO,
		pApplicationInfo        = &app_info,
		enabledLayerCount       = u32(len(enabled_layers)),
		ppEnabledLayerNames     = raw_data(enabled_layers[:]),
		enabledExtensionCount   = u32(len(enabled_instance_extensions)),
		ppEnabledExtensionNames = raw_data(enabled_instance_extensions[:]),
	}
	vk_check(vk.CreateInstance(&instance_info, nil, &state.instance), "vkCreateInstance", 0, loc) or_return

	vk.load_proc_addresses_instance(state.instance)

	when ODIN_DEBUG {
		if debug_utils_available {
			if vk.CreateDebugUtilsMessengerEXT == nil || vk.DestroyDebugUtilsMessengerEXT == nil {
				return nil, unsupported_err(.Missing_Instance_Extension, "VK_EXT_debug_utils entry points missing", loc)
			}
			debug_info := vk.DebugUtilsMessengerCreateInfoEXT {
				sType           = .DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
				messageSeverity = {.WARNING, .ERROR},
				messageType     = {.GENERAL, .VALIDATION, .PERFORMANCE},
				pfnUserCallback = debug_callback,
			}
			vk_check(vk.CreateDebugUtilsMessengerEXT(state.instance, &debug_info, nil, &state.debug_messenger), "vkCreateDebugUtilsMessengerEXT", 0, loc) or_return
		}
	}

	if presentation {
		if present_setup.create_surface == nil {
			return nil, unsupported_err(.Surface_Create_Failed, "Present_Setup.create_surface is nil", loc)
		}
		state.surface = present_setup.create_surface(state.instance, present_setup.userdata)
		if state.surface == 0 {
			return nil, unsupported_err(.Surface_Create_Failed, "Present_Setup.create_surface returned null VkSurfaceKHR", loc)
		}
	}

	physical_devices: [MAX_PHYSICAL_DEVICES]vk.PhysicalDevice
	physical_device_count := enumerate_physical_devices(state.instance, physical_devices[:], loc) or_return

	selected: Candidate
	has_selected := false
	selected_score := -1
	last_missing_ext := ""
	last_rejection_reason := ""

	for index: u32 = 0; index < physical_device_count; index += 1 {
		physical_device := physical_devices[index]
		candidate: Candidate
		compatible := inspect_candidate(physical_device, state.surface, loader_version, khr_surface_maintenance1, ext_surface_maintenance1, actual_desc, &candidate, loc) or_return
		if !compatible {
			if len(candidate.missing_extension) > 0 {
				last_missing_ext = candidate.missing_extension
			} else if len(candidate.rejection_reason) > 0 {
				last_rejection_reason = candidate.rejection_reason
			}
			continue
		}
		score := physical_device_type_score(candidate.properties.deviceType)
		if !has_selected || score > selected_score {
			selected = candidate
			selected_score = score
			has_selected = true
		}
		if candidate.properties.deviceType == .DISCRETE_GPU {
			break
		}
	}
	if !has_selected {
		if len(last_missing_ext) > 0 {
			return nil, unsupported_err(.Missing_Device_Extension, last_missing_ext, loc)
		}
		detail := last_rejection_reason if len(last_rejection_reason) > 0 else "no compatible Vulkan 1.3 GPU found"
		return nil, unsupported_err(.No_Compatible_Device, detail, loc)
	}

	state.physical_device = selected.physical_device
	state.physical_properties = selected.properties
	state.device_name_buf = selected.properties.deviceName
	state.descriptor_heap = selected.descriptor_heap
	state.maintenance5 = selected.maintenance5
	state.heap_properties = selected.heap_properties
	state.descriptor_properties = selected.descriptor_properties
	state.max_timeline_value_difference = selected.vulkan12_properties.maxTimelineSemaphoreValueDifference
	state.memory_properties = selected.memory_properties
	state.texture_compression_etc2 = selected.texture_compression_etc2
	state.swapchain_maintenance = selected.swapchain_maintenance
	for format in Format {
		if format != .Undefined {
			state.format_features[format] = optimal_format_features(state.physical_device, format)
		}
	}

	// Build physical queues (1 for .Main, plus optional dedicated .Compute and .Transfer).
	// Missing dedicated roles fall back to slot 0 (.Main).
	queue_priority: f32 = 1.0
	queue_infos: [dynamic; QUEUE_TYPE_COUNT]vk.DeviceQueueCreateInfo
	any_timestamps := false
	for type := 0; type < QUEUE_TYPE_COUNT; type += 1 {
		role := Queue(type)
		if !selected.queue_present[type] {
			state.queue_slots[role] = 0
			continue
		}
		slot_idx := u32(len(state.queues))
		state.queue_slots[role] = slot_idx
		cmd_infos := make([dynamic]vk.CommandBufferSubmitInfo, 0, 0, state.allocator, loc) or_return
		wait_infos, wait_err := make([dynamic]vk.SemaphoreSubmitInfo, 0, 0, state.allocator, loc)
		if wait_err != nil {
			delete(cmd_infos, loc)
			return nil, wait_err
		}
		append(&state.queues, Physical_Queue{
			family_index         = selected.queue_families[type],
			flags                = selected.queue_flags[type],
			timestamps           = selected.timestamps[type],
			command_submit_infos = cmd_infos,
			wait_submit_infos    = wait_infos,
		})
		append(&state.queue_families, selected.queue_families[type])
		append(&queue_infos, vk.DeviceQueueCreateInfo{
			sType            = .DEVICE_QUEUE_CREATE_INFO,
			queueFamilyIndex = selected.queue_families[type],
			queueCount       = 1,
			pQueuePriorities = &queue_priority,
		})
		if selected.timestamps[type] {
			any_timestamps = true
		}
	}

	enabled_features: Queried_Features
	init_queried_features(
		&enabled_features,
		selected.maintenance5,
		selected.descriptor_heap,
		!selected.descriptor_heap,
		selected.address_commands,
		selected.unified_image_layouts,
		selected.swapchain_maintenance,
	)
	enabled_features.core.features.imageCubeArray                                 = b32(selected.image_cube_array)
	enabled_features.core.features.samplerAnisotropy                              = true
	enabled_features.core.features.shaderInt16                                    = true
	enabled_features.core.features.shaderInt64                                    = true
	enabled_features.core.features.depthClamp                                     = b32(selected.depth_clamp)
	enabled_features.core.features.fillModeNonSolid                               = b32(selected.fill_mode_non_solid)
	enabled_features.core.features.depthBiasClamp                                 = true
	enabled_features.core.features.independentBlend                               = true
	enabled_features.core.features.textureCompressionBC                           = b32(selected.texture_compression_bc)
	enabled_features.core.features.textureCompressionASTC_LDR                     = b32(selected.texture_compression_astc)
	enabled_features.core.features.textureCompressionETC2                         = b32(selected.texture_compression_etc2)
	enabled_features.core.features.fragmentStoresAndAtomics                       = true
	enabled_features.core.features.vertexPipelineStoresAndAtomics                 = b32(selected.vertex_pipeline_stores_and_atomics)
	enabled_features.core.features.shaderStorageImageReadWithoutFormat            = b32(selected.storage_read_without_format)
	enabled_features.core.features.shaderStorageImageWriteWithoutFormat           = b32(selected.storage_write_without_format)
	enabled_features.core.features.multiDrawIndirect                              = true
	enabled_features.core.features.drawIndirectFirstInstance                      = true
	enabled_features.core.features.shaderSampledImageArrayDynamicIndexing         = b32(!selected.descriptor_heap)
	enabled_features.core.features.shaderStorageImageArrayDynamicIndexing         = b32(!selected.descriptor_heap)
	enabled_features.vulkan11.storageBuffer16BitAccess                            = true
	enabled_features.vulkan11.storagePushConstant16                               = b32(selected.storage_push_constant16)
	enabled_features.vulkan11.storageInputOutput16                                = b32(selected.storage_input_output16)
	enabled_features.vulkan11.shaderDrawParameters                                = true
	enabled_features.vulkan12.drawIndirectCount                                   = b32(selected.draw_indirect_count)
	enabled_features.vulkan12.shaderFloat16                                       = true
	enabled_features.vulkan12.scalarBlockLayout                                   = true
	enabled_features.vulkan12.bufferDeviceAddress                                 = true
	enabled_features.vulkan12.timelineSemaphore                                   = true
	enabled_features.vulkan12.hostQueryReset                                      = b32(any_timestamps)
	enabled_features.vulkan12.descriptorIndexing                                  = b32(!selected.descriptor_heap)
	enabled_features.vulkan12.runtimeDescriptorArray                              = b32(!selected.descriptor_heap)
	enabled_features.vulkan12.shaderSampledImageArrayNonUniformIndexing           = b32(!selected.descriptor_heap)
	enabled_features.vulkan12.shaderStorageImageArrayNonUniformIndexing           = b32(!selected.descriptor_heap)
	enabled_features.vulkan12.descriptorBindingVariableDescriptorCount            = b32(!selected.descriptor_heap)
	enabled_features.vulkan13.synchronization2                                    = true
	enabled_features.vulkan13.dynamicRendering                                    = true
	enabled_features.vulkan13.maintenance4                                        = true
	enabled_features.vulkan13.shaderDemoteToHelperInvocation                      = b32(selected.shader_demote_to_helper_invocation)
	enabled_features.maintenance5.maintenance5                                    = b32(selected.maintenance5)
	enabled_features.descriptor_heap.descriptorHeap                               = b32(selected.descriptor_heap)
	enabled_features.untyped_pointers.shaderUntypedPointers                       = b32(selected.descriptor_heap)
	enabled_features.descriptor_buffer.descriptorBuffer                           = b32(!selected.descriptor_heap)
	enabled_features.address_commands.deviceAddressCommands                       = b32(selected.address_commands)
	enabled_features.unified_image_layouts.unifiedImageLayouts                    = b32(selected.unified_image_layouts)
	enabled_features.swapchain_maintenance.swapchainMaintenance1                  = b32(selected.swapchain_maintenance)

	enabled_device_extensions: [dynamic; 10]cstring
	if selected.descriptor_heap {
		append(&enabled_device_extensions, vk.EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)
		append(&enabled_device_extensions, vk.KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)
		if selected.needs_maintenance5_ext {
			append(&enabled_device_extensions, vk.KHR_MAINTENANCE_5_EXTENSION_NAME)
		}
	} else {
		append(&enabled_device_extensions, vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)
	}
	if selected.address_commands {
		append(&enabled_device_extensions, vk.KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME)
	}
	if selected.unified_image_layouts {
		append(&enabled_device_extensions, vk.KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)
	}
	if presentation {
		append(&enabled_device_extensions, vk.KHR_SWAPCHAIN_EXTENSION_NAME)
		if selected.swapchain_maintenance {
			append(&enabled_device_extensions, vk.KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME if selected.khr_swapchain_maintenance else vk.EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
		}
	}

	device_info := vk.DeviceCreateInfo {
		sType                   = .DEVICE_CREATE_INFO,
		pNext                   = &enabled_features.core,
		queueCreateInfoCount    = u32(len(queue_infos)),
		pQueueCreateInfos       = raw_data(queue_infos[:]),
		enabledExtensionCount   = u32(len(enabled_device_extensions)),
		ppEnabledExtensionNames = raw_data(enabled_device_extensions[:]) if len(enabled_device_extensions) > 0 else nil,
	}
	vk_check(vk.CreateDevice(state.physical_device, &device_info, nil, &state.device), "vkCreateDevice", 0, loc) or_return

	vk.load_proc_addresses_device(state.device)

	for &q in state.queues {
		vk.GetDeviceQueue(state.device, q.family_index, 0, &q.queue)
	}

	if !supports_gpu_heap_memory(state) {
		return nil, unsupported_err(.Memory_Type_Unavailable, "device lacks required GPU heap memory types", loc)
	}
	tex_mem_ok := select_texture_memory_type(state, loc) or_return
	if !tex_mem_ok {
		return nil, unsupported_err(.Memory_Type_Unavailable, "device lacks compatible device-local texture memory type", loc)
	}

	if state.descriptor_heap {
		if vk.WriteResourceDescriptorsEXT == nil || vk.WriteSamplerDescriptorsEXT == nil ||
		   vk.CmdBindResourceHeapEXT == nil || vk.CmdBindSamplerHeapEXT == nil ||
		   vk.CmdPushDataEXT == nil {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_EXT_descriptor_heap entry points missing", loc)
		}
	} else {
		if vk.GetDescriptorEXT == nil || vk.GetDescriptorSetLayoutBindingOffsetEXT == nil ||
		   vk.CmdBindDescriptorBuffersEXT == nil || vk.CmdSetDescriptorBufferOffsetsEXT == nil {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_EXT_descriptor_buffer entry points missing", loc)
		}
	}

	create_descriptor_bindings(state, loc) or_return

	if selected.address_commands {
		if vk.CmdBindIndexBuffer3KHR == nil || vk.CmdDrawIndirect2KHR == nil || vk.CmdDrawIndexedIndirect2KHR == nil ||
		   vk.CmdDispatchIndirect2KHR == nil || vk.CmdCopyMemoryKHR == nil ||
		   vk.CmdCopyMemoryToImageKHR == nil || vk.CmdCopyImageToMemoryKHR == nil {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_KHR_device_address_commands entry points missing", loc)
		}
		if selected.draw_indirect_count && (vk.CmdDrawIndirectCount2KHR == nil || vk.CmdDrawIndexedIndirectCount2KHR == nil) {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_KHR_device_address_commands indirect count entry points missing", loc)
		}
	} else {
		state.buffer_map = new(Buffer_Address_Map, state.allocator, loc) or_return
	}

	if presentation {
		type_info := vk.SemaphoreTypeCreateInfo {
			sType         = .SEMAPHORE_TYPE_CREATE_INFO,
			semaphoreType = .TIMELINE,
		}
		semaphore_info := vk.SemaphoreCreateInfo {
			sType = .SEMAPHORE_CREATE_INFO,
			pNext = &type_info,
		}
		vk_check(vk.CreateSemaphore(state.device, &semaphore_info, nil, &state.presentation_retirement), "vkCreateSemaphore (presentation)", 0, loc) or_return
		for index: u32 = 0; index < state.present_context_count; index += 1 {
			device_create_present_context(state, &state.present_contexts[index], loc) or_return
		}
	}

	state.caps = {
		device_name                        = string(cstring(&state.device_name_buf[0])),
		has_dedicated_compute_queue        = selected.queue_present[1],
		has_dedicated_transfer_queue       = selected.queue_present[2],
		copy_texture_granularity           = selected.copy_texture_granularity if selected.queue_present[2] else {1, 1, 1},
		max_push_data_size                 = u64(state.heap_properties.maxPushDataSize) if state.descriptor_heap else u64(selected.properties.limits.maxPushConstantsSize),
		max_sampled_descriptors            = state.max_sampled_descriptors,
		max_storage_descriptors            = state.max_storage_descriptors,
		max_sampler_descriptors            = state.max_sampler_descriptors,
		texture_heap_alignment             = state.texture_heap_alignment,
		timestamp_period_ns                = selected.properties.limits.timestampPeriod,
		sub_texel_precision_bits           = selected.properties.limits.subTexelPrecisionBits,
		image_cube_array                   = selected.image_cube_array,
		texture_compression_bc             = selected.texture_compression_bc,
		texture_compression_astc           = selected.texture_compression_astc,
		storage_input_output16             = selected.storage_input_output16,
		storage_read_without_format        = selected.storage_read_without_format,
		storage_write_without_format       = selected.storage_write_without_format,
		vertex_pipeline_stores_and_atomics = selected.vertex_pipeline_stores_and_atomics,
		shader_demote_to_helper_invocation = selected.shader_demote_to_helper_invocation,
		draw_indirect_count                = selected.draw_indirect_count,
		depth_clamp                        = selected.depth_clamp,
		fill_mode_non_solid                = selected.fill_mode_non_solid,
		storage_push_constant16            = selected.storage_push_constant16,
		unified_image_layouts              = selected.unified_image_layouts,
		has_swapchain_maintenance          = selected.swapchain_maintenance,
		descriptor_buffer_fallback         = !state.descriptor_heap,
	}

	if presentation {
		state.swapchain = new(Swapchain, state.allocator, loc) or_return
		state.swapchain.state = state
		state.swapchain.fallback_width = present_setup.width
		state.swapchain.fallback_height = present_setup.height
		state.swapchain.has_fallback_extent = present_setup.width != 0 || present_setup.height != 0
		state.swapchain.format = actual_desc.swapchain_format if actual_desc.swapchain_format != .Undefined else .Bgra8_Srgb
		state.swapchain.color_space = .EXTENDED_SRGB_LINEAR_EXT if actual_desc.swapchain_color_space == .Extended_Srgb_Linear else .SRGB_NONLINEAR
		state.swapchain.present_mode = to_vk_present_mode(actual_desc.present_mode)
		recreate_swapchain(state.swapchain, loc) or_return
	}

	return state, nil
}

// Destroys a device created with `create_device`. Safe to call with `nil`.
destroy_device :: proc(d: ^Device, loc := #caller_location) {
	if d == nil do return
	assert(d.acquired_swapchain == nil, "device destroyed while a swapchain image is acquired", loc)
	allocator := d.allocator
	if d.device != nil {
		_ = device_drain_contexts(d, loc)
		destroy_owned_swapchain(d, loc)
		swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
		assert(queue.len(d.swapchain_delete_queue) == 0, "pending swapchain deletions remained after draining device", loc)
	}
	if d.device != nil && d.presentation_retirement != 0 {
		vk.DestroySemaphore(d.device, d.presentation_retirement, nil)
	}
	for &q in d.queues {
		delete(q.command_submit_infos, loc)
		delete(q.wait_submit_infos, loc)
	}
	queue.destroy(&d.swapchain_delete_queue)
	for index: u32 = 0; index < d.present_context_count; index += 1 {
		device_destroy_present_context(d, &d.present_contexts[index], loc)
	}
	if d.buffer_map != nil {
		assert(sync.atomic_load_explicit(&d.buffer_map.count, .Relaxed) == 0, "All Gpu_Heaps must be destroyed before destroy_device", loc)
		free(d.buffer_map, allocator, loc)
	}
	if d.device != nil {
		if d.pipeline_layout != 0 do vk.DestroyPipelineLayout(d.device, d.pipeline_layout, nil)
		for layout in d.descriptor_layouts {
			if layout != 0 do vk.DestroyDescriptorSetLayout(d.device, layout, nil)
		}
		vk.DestroyDevice(d.device, nil)
	}
	if d.instance != nil && d.surface != 0 do vk.DestroySurfaceKHR(d.instance, d.surface, nil)
	if d.instance != nil && d.debug_messenger != 0 && vk.DestroyDebugUtilsMessengerEXT != nil {
		vk.DestroyDebugUtilsMessengerEXT(d.instance, d.debug_messenger, nil)
	}
	if d.instance != nil do vk.DestroyInstance(d.instance, nil)
	free(d, allocator, loc)
}

// Blocks until all queues on `device` have completed submitted work and collects retired swapchains.
wait_idle :: proc(device: ^Device, loc := #caller_location) -> Error {
	assert(device != nil, "wait_idle called with a null device", loc)
	assert(device.acquired_swapchain == nil, "wait_idle is not allowed while a swapchain image is acquired", loc)
	vk_check(vk.DeviceWaitIdle(device.device), "vkDeviceWaitIdle", 0, loc) or_return
	device_drain_contexts(device, loc) or_return
	device.next_present_context = 0
	return nil
}

// Returns immutable device capabilities and hardware feature flags.
get_device_caps :: proc(device: ^Device, loc := #caller_location) -> Device_Caps {
	assert(device != nil, "get_device_caps called with a null device", loc)
	return device.caps
}

// Queries whether `format` supports all requested `usage` flags with optimal tiling on `device`.
supports_texture_format :: proc(device: ^Device, format: Format, usage: Texture_Usage, loc := #caller_location) -> bool {
	assert(device != nil && format != .Undefined && int(format) < FORMAT_COUNT && has_valid_texture_usage_bits(usage), "supports_texture_format received invalid arguments", loc)

	info := get_texture_format_info(format)
	if (info.depth || info.stencil) && (.Color_Attachment in usage) do return false
	if !info.depth && !info.stencil && (.Depth_Stencil_Attachment in usage) do return false
	if info.depth && info.stencil && (.Transfer_Source in usage || .Transfer_Destination in usage) do return false

	switch texture_compression(format) {
	case .None:
	case .Etc2:
		if !device.texture_compression_etc2 do return false
	case .Astc:
		if !device.caps.texture_compression_astc do return false
	case .Bc:
		if !device.caps.texture_compression_bc do return false
	}

	available := device.format_features[format]
	required := required_format_features(usage)
	return (available & required) == required
}

// -----------------------------------------------------------------------------
// Timeline Semaphores
// -----------------------------------------------------------------------------

create_timeline_semaphore :: proc(
	device: ^Device,
	initial_value: u64 = 0,
	loc := #caller_location,
) -> (sem: ^Timeline_Semaphore, err: Error) {
	assert(device != nil, "create_timeline_semaphore called with a null device", loc)

	timeline_info := vk.SemaphoreTypeCreateInfo {
		sType         = .SEMAPHORE_TYPE_CREATE_INFO,
		semaphoreType = .TIMELINE,
		initialValue  = initial_value,
	}
	create_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
		pNext = &timeline_info,
	}
	result := new(Timeline_Semaphore, device.allocator, loc) or_return
	result.state = device
	if err := vk_check(vk.CreateSemaphore(device.device, &create_info, nil, &result.semaphore), "vkCreateSemaphore (timeline)", 0, loc); err != nil {
		free(result, device.allocator, loc)
		return nil, err
	}
	return result, nil
}

destroy_timeline_semaphore :: proc(semaphore: ^Timeline_Semaphore, loc := #caller_location) {
	if semaphore == nil do return
	allocator := semaphore.state.allocator
	vk.DestroySemaphore(semaphore.state.device, semaphore.semaphore, nil)
	free(semaphore, allocator, loc)
}

timeline_completed_value :: proc(semaphore: ^Timeline_Semaphore, loc := #caller_location) -> (value: u64, err: Error) {
	assert(semaphore != nil && semaphore.state != nil && semaphore.semaphore != 0, "timeline_completed_value received an invalid semaphore", loc)
	return query_timeline_value(semaphore, loc)
}

wait_timeline :: proc(point: Timeline_Point, loc := #caller_location) -> Error {
	semaphore := point.semaphore
	assert(semaphore != nil && semaphore.state != nil && semaphore.semaphore != 0, "wait_timeline requires a live timeline semaphore", loc)

	handle := semaphore.semaphore
	val := point.value
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &handle,
		pValues        = &val,
	}
	return vk_check(vk.WaitSemaphores(semaphore.state.device, &wait_info, ~u64(0)), "vkWaitSemaphores (timeline)", 0, loc)
}
