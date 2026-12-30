package wvk

import "base:runtime"
import "core:container/queue"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Device, Queue & Timeline Types
// -----------------------------------------------------------------------------

/*
Logical GPU execution queue role passed to `create_command_pool` and `submit`.

`.Main` is always available and supports graphics, compute, transfer, and presentation.
`.Compute` and `.Transfer` target dedicated async compute / copy-only hardware queues when exposed
by the device, and fall back transparently (with internal queue synchronization) to `.Main` otherwise.
*/
Queue :: enum u8 {
	Main     = 0,
	Compute  = 1,
	Transfer = 2,
}

// Identifies a monotonically increasing point on a `Timeline_Semaphore`.
Timeline_Point :: struct {
	semaphore: ^Timeline_Semaphore,
	value:     u64,
}

// Immutable device capabilities, queue availability, alignments, and optional hardware feature flags.
Device_Caps :: struct {
	device_name:                        string,
	has_dedicated_compute_queue:        bool,
	has_dedicated_transfer_queue:       bool,
	copy_texture_granularity:           [3]u32,
	max_push_data_size:                 u64,
	max_sampled_descriptors:            u32,
	max_storage_descriptors:            u32,
	max_sampler_descriptors:            u32,
	texture_heap_alignment:             u64,
	timestamp_period_ns:                f32,
	sub_texel_precision_bits:           u32,
	image_cube_array:                   bool,
	texture_compression_bc:             bool,
	texture_compression_astc:           bool,
	storage_input_output16:             bool,
	vertex_pipeline_stores_and_atomics: bool,
	shader_demote_to_helper_invocation: bool,
	draw_indirect_count:                bool,
	depth_clamp:                        bool,
	fill_mode_non_solid:                bool,
	storage_push_constant16:            bool,
	unified_image_layouts:              bool,
	has_swapchain_maintenance:          bool,
	descriptor_buffer_fallback:         bool,
}

// Configuration descriptor for `create_device`.
Device_Desc :: struct {
	present:                       Maybe(Present_Setup),
	swapchain_format:              Format,
	swapchain_color_space:         Color_Space,
	present_mode:                  Present_Mode,
	desired_swapchain_image_count: u32,
	timestamp_query_count:         u32,
}

// Opaque 64-bit timeline semaphore handle created with `create_timeline_semaphore`.
Timeline_Semaphore :: struct {
	state:     ^Device,
	semaphore: vk.Semaphore,
}

// Opaque Vulkan 1.3 device state created with `create_device` and destroyed with `destroy_device`.
Device :: struct {
	allocator:                         runtime.Allocator,
	instance:                          vk.Instance,
	debug_messenger:                   vk.DebugUtilsMessengerEXT,
	physical_device:                   vk.PhysicalDevice,
	device:                            vk.Device,
	queues:                            [dynamic; QUEUE_TYPE_COUNT]Physical_Queue,
	queue_slots:                       [Queue]u32,
	surface:                           vk.SurfaceKHR,
	queue_families:                    [dynamic; QUEUE_TYPE_COUNT]u32,
	timestamp_query_count:             u32,
	memory_properties:                 vk.PhysicalDeviceMemoryProperties,
	physical_properties:               vk.PhysicalDeviceProperties,
	device_name_buf:                   [vk.MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
	descriptor_heap:                   bool,
	maintenance5:                      bool,
	heap_properties:                   vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	descriptor_properties:             vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	resource_descriptor_stride:        u64,
	sampler_descriptor_stride:         u64,
	descriptor_layouts:                [3]vk.DescriptorSetLayout,
	descriptor_offsets:                [3]vk.DeviceSize,
	descriptor_counts:                 [3]u32,
	pipeline_layout:                   vk.PipelineLayout,
	buffer_map:                        ^Buffer_Address_Map,
	max_sampled_descriptors:           u32,
	max_storage_descriptors:           u32,
	max_sampler_descriptors:           u32,
	max_timeline_value_difference:     u64,
	texture_heap_alignment:            u64,
	texture_memory_type:               u32,
	caps:                              Device_Caps,
	format_features:                   [FORMAT_COUNT]vk.FormatFeatureFlags2,
	texture_compression_etc2:          bool,
	swapchain_color_space_enabled:     bool,
	swapchain_maintenance:             bool,
	presentation_retirement:           vk.Semaphore,
	presentation_retirement_value:     u64,
	completed_presentation_retirement: u64,
	swapchain_delete_queue:            Swapchain_Delete_Queue,
	present_contexts:                  [MAX_SWAPCHAIN_IMAGES]Present_Context,
	retired_swapchains:                [MAX_SWAPCHAIN_IMAGES]Retired_Swapchain,
	swapchain:                         ^Swapchain,
	acquired_swapchain:                ^Swapchain,
	present_context_count:             u32,
	next_present_context:              u32,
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
	overrides := default_feature_overrides()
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
	defer if err != nil do destroy_device(state, loc)
	state.allocator = allocator
	queue.init(&state.swapchain_delete_queue, 0, allocator, loc) or_return
	state.timestamp_query_count  = actual_desc.timestamp_query_count
	state.texture_heap_alignment = 16
	state.texture_memory_type    = vk.MAX_MEMORY_TYPES
	state.present_context_count  = actual_desc.desired_swapchain_image_count if presentation else 0

	inst_exts_buf: [MAX_INSTANCE_EXTENSIONS]vk.ExtensionProperties
	inst_ext_count := u32(len(inst_exts_buf))
	check_vk_enum(
		vk.EnumerateInstanceExtensionProperties(nil, &inst_ext_count, raw_data(inst_exts_buf[:])),
		"vkEnumerateInstanceExtensionProperties", .Missing_Instance_Extension, "instance extension list exceeded capacity", loc,
	) or_return
	inst_exts := inst_exts_buf[:inst_ext_count]

	state.swapchain_color_space_enabled = presentation && has_extension_name(inst_exts, vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)
	has_surface_caps2 := presentation && has_extension_name(inst_exts, vk.KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)
	khr_surf_maint := !overrides.disable_swapchain_maintenance && has_surface_caps2 && !overrides.disable_khr_swapchain_maintenance && has_extension_name(inst_exts, vk.KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
	ext_surf_maint := !overrides.disable_swapchain_maintenance && has_surface_caps2 && has_extension_name(inst_exts, vk.EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME)

	if presentation {
		for user_ext in present_setup.instance_extensions {
			if !has_extension_name(inst_exts, user_ext) do return nil, unsupported_err(.Missing_Instance_Extension, string(user_ext), loc)
		}
		if !has_extension_name(inst_exts, vk.KHR_SURFACE_EXTENSION_NAME) {
			return nil, unsupported_err(.Missing_Instance_Extension, string(vk.KHR_SURFACE_EXTENSION_NAME), loc)
		}
		if actual_desc.swapchain_color_space != .Srgb && !state.swapchain_color_space_enabled {
			return nil, unsupported_err(.Color_Space_Unsupported, string(vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME), loc)
		}
	}

	enabled_inst_exts: [dynamic; MAX_INSTANCE_EXTENSIONS]cstring
	enabled_layers: [dynamic; 1]cstring
	when ODIN_DEBUG {
		layers: [MAX_INSTANCE_LAYERS]vk.LayerProperties
		layer_count := u32(len(layers))
		check_vk_enum(
			vk.EnumerateInstanceLayerProperties(&layer_count, raw_data(layers[:])),
			"vkEnumerateInstanceLayerProperties", .Vulkan_Loader_Unavailable, "instance layer list exceeded capacity", loc,
		) or_return
		debug_utils_available := has_extension_name(inst_exts, vk.EXT_DEBUG_UTILS_EXTENSION_NAME)
		if debug_utils_available do add_unique_extension(&enabled_inst_exts, vk.EXT_DEBUG_UTILS_EXTENSION_NAME)
		if has_layer_name(layers[:layer_count], "VK_LAYER_KHRONOS_validation") do append(&enabled_layers, "VK_LAYER_KHRONOS_validation")
	}

	if presentation {
		for user_ext in present_setup.instance_extensions do add_unique_extension(&enabled_inst_exts, user_ext)
		if state.swapchain_color_space_enabled do add_unique_extension(&enabled_inst_exts, vk.EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)
		add_unique_extension(&enabled_inst_exts, vk.KHR_SURFACE_EXTENSION_NAME)
		if has_surface_caps2 do add_unique_extension(&enabled_inst_exts, vk.KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)
		if khr_surf_maint    do add_unique_extension(&enabled_inst_exts, vk.KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
		if ext_surf_maint    do add_unique_extension(&enabled_inst_exts, vk.EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME)
	}

	app_info := vk.ApplicationInfo{
		sType              = .APPLICATION_INFO,
		pApplicationName   = "wvk application",
		applicationVersion = vk.MAKE_VERSION(0, 3, 0),
		pEngineName        = "wvk_hlsl",
		engineVersion      = vk.MAKE_VERSION(0, 3, 0),
		apiVersion         = vk.API_VERSION_1_4 if loader_version >= vk.API_VERSION_1_4 else vk.API_VERSION_1_3,
	}
	inst_info := vk.InstanceCreateInfo{
		sType                   = .INSTANCE_CREATE_INFO,
		pApplicationInfo        = &app_info,
		enabledLayerCount       = u32(len(enabled_layers)),
		ppEnabledLayerNames     = raw_data(enabled_layers[:]),
		enabledExtensionCount   = u32(len(enabled_inst_exts)),
		ppEnabledExtensionNames = raw_data(enabled_inst_exts[:]),
	}
	vk_check(vk.CreateInstance(&inst_info, nil, &state.instance), "vkCreateInstance", 0, loc) or_return
	vk.load_proc_addresses_instance(state.instance)

	when ODIN_DEBUG {
		if debug_utils_available {
			if vk.CreateDebugUtilsMessengerEXT == nil || vk.DestroyDebugUtilsMessengerEXT == nil {
				return nil, unsupported_err(.Missing_Instance_Extension, "VK_EXT_debug_utils entry points missing", loc)
			}
			dbg_info := vk.DebugUtilsMessengerCreateInfoEXT{
				sType           = .DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
				messageSeverity = {.WARNING, .ERROR},
				messageType     = {.GENERAL, .VALIDATION, .PERFORMANCE},
				pfnUserCallback = debug_callback,
			}
			vk_check(vk.CreateDebugUtilsMessengerEXT(state.instance, &dbg_info, nil, &state.debug_messenger), "vkCreateDebugUtilsMessengerEXT", 0, loc) or_return
		}
	}

	if presentation {
		if present_setup.create_surface == nil do return nil, unsupported_err(.Surface_Create_Failed, "Present_Setup.create_surface is nil", loc)
		state.surface = present_setup.create_surface(state.instance, present_setup.userdata)
		if state.surface == 0 do return nil, unsupported_err(.Surface_Create_Failed, "Present_Setup.create_surface returned null VkSurfaceKHR", loc)
	}

	phys_devices: [MAX_PHYSICAL_DEVICES]vk.PhysicalDevice
	phys_count := u32(len(phys_devices))
	check_vk_enum(
		vk.EnumeratePhysicalDevices(state.instance, &phys_count, raw_data(phys_devices[:])),
		"vkEnumeratePhysicalDevices", .No_Compatible_Device, "physical device list exceeded capacity", loc,
	) or_return

	selected: Candidate
	has_selected := false
	selected_score := -1
	last_missing_ext, last_rejection: string
	for pd in phys_devices[:phys_count] {
		cand, compatible := inspect_candidate(pd, state.surface, loader_version, khr_surf_maint, ext_surf_maint, actual_desc.timestamp_query_count != 0, overrides, loc) or_return
		if !compatible {
			if len(cand.missing_extension) > 0 do last_missing_ext = cand.missing_extension
			else if len(cand.rejection_reason) > 0 do last_rejection = cand.rejection_reason
			continue
		}
		if score := DEVICE_TYPE_SCORE[cand.properties.deviceType]; !has_selected || score > selected_score {
			selected, selected_score, has_selected = cand, score, true
		}
		if cand.properties.deviceType == .DISCRETE_GPU do break
	}
	if !has_selected {
		if len(last_missing_ext) > 0 do return nil, unsupported_err(.Missing_Device_Extension, last_missing_ext, loc)
		return nil, unsupported_err(.No_Compatible_Device, last_rejection if len(last_rejection) > 0 else "no compatible Vulkan 1.3 GPU found", loc)
	}

	state.physical_device               = selected.physical_device
	state.physical_properties           = selected.properties
	state.device_name_buf               = selected.properties.deviceName
	state.descriptor_heap               = selected.descriptor_heap
	state.maintenance5                  = selected.maintenance5
	state.heap_properties               = selected.heap_properties
	state.descriptor_properties         = selected.descriptor_properties
	state.max_timeline_value_difference = selected.vulkan12_properties.maxTimelineSemaphoreValueDifference
	state.memory_properties             = selected.memory_properties
	state.texture_compression_etc2      = selected.texture_compression_etc2
	state.swapchain_maintenance         = selected.caps.has_swapchain_maintenance
	for format in Format {
		if format != .Undefined do state.format_features[format] = optimal_format_features(state.physical_device, format)
	}

	queue_priority: f32 = 1.0
	queue_infos: [dynamic; QUEUE_TYPE_COUNT]vk.DeviceQueueCreateInfo
	any_timestamps := false
	for type := 0; type < QUEUE_TYPE_COUNT; type += 1 {
		role := Queue(type)
		if !selected.queues.present[type] {
			state.queue_slots[role] = 0
			continue
		}
		state.queue_slots[role] = u32(len(state.queues))
		cmd_infos := make([dynamic]vk.CommandBufferSubmitInfo, 0, 0, state.allocator, loc) or_return
		wait_infos, wait_err := make([dynamic]vk.SemaphoreSubmitInfo, 0, 0, state.allocator, loc)
		if wait_err != nil {
			delete(cmd_infos, loc)
			return nil, wait_err
		}
		fam := selected.queues.families[type]
		append(&state.queues, Physical_Queue{
			family_index = fam, flags = selected.queues.flags[type], timestamps = selected.queues.timestamps[type],
			command_submit_infos = cmd_infos, wait_submit_infos = wait_infos,
		})
		append(&state.queue_families, fam)
		append(&queue_infos, vk.DeviceQueueCreateInfo{sType = .DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex = fam, queueCount = 1, pQueuePriorities = &queue_priority})
		any_timestamps = any_timestamps || selected.queues.timestamps[type]
	}

	c := selected.caps
	ef: Queried_Features
	init_queried_features(&ef, {
		maintenance5          = selected.maintenance5,
		descriptor_heap       = selected.descriptor_heap,
		descriptor_buffer     = !selected.descriptor_heap,
		address_commands      = selected.address_commands,
		unified_image_layouts = c.unified_image_layouts,
		swapchain_maintenance = c.has_swapchain_maintenance,
	})
	ef.core.features = {
		imageCubeArray                         = b32(c.image_cube_array),
		samplerAnisotropy                      = true,
		shaderInt16                            = true,
		shaderInt64                            = true,
		depthClamp                             = b32(c.depth_clamp),
		fillModeNonSolid                       = b32(c.fill_mode_non_solid),
		depthBiasClamp                         = true,
		independentBlend                       = true,
		textureCompressionBC                   = b32(c.texture_compression_bc),
		textureCompressionASTC_LDR             = b32(c.texture_compression_astc),
		textureCompressionETC2                 = b32(selected.texture_compression_etc2),
		fragmentStoresAndAtomics               = true,
		vertexPipelineStoresAndAtomics         = b32(c.vertex_pipeline_stores_and_atomics),
		multiDrawIndirect                      = true,
		drawIndirectFirstInstance              = true,
		shaderSampledImageArrayDynamicIndexing = b32(!selected.descriptor_heap),
		shaderStorageImageArrayDynamicIndexing = b32(!selected.descriptor_heap),
	}
	ef.vulkan11.storageBuffer16BitAccess                   = true
	ef.vulkan11.storagePushConstant16                      = b32(c.storage_push_constant16)
	ef.vulkan11.storageInputOutput16                       = b32(c.storage_input_output16)
	ef.vulkan11.shaderDrawParameters                       = true
	ef.vulkan12.drawIndirectCount                          = b32(c.draw_indirect_count)
	ef.vulkan12.shaderFloat16                              = true
	ef.vulkan12.scalarBlockLayout                          = true
	ef.vulkan12.bufferDeviceAddress                        = true
	ef.vulkan12.timelineSemaphore                          = true
	ef.vulkan12.hostQueryReset                             = b32(any_timestamps)
	ef.vulkan12.descriptorIndexing                         = b32(!selected.descriptor_heap)
	ef.vulkan12.runtimeDescriptorArray                     = b32(!selected.descriptor_heap)
	ef.vulkan12.shaderSampledImageArrayNonUniformIndexing  = b32(!selected.descriptor_heap)
	ef.vulkan12.shaderStorageImageArrayNonUniformIndexing  = b32(!selected.descriptor_heap)
	ef.vulkan12.descriptorBindingVariableDescriptorCount   = b32(!selected.descriptor_heap)
	ef.vulkan13.synchronization2                           = true
	ef.vulkan13.dynamicRendering                           = true
	ef.vulkan13.maintenance4                               = true
	ef.vulkan13.shaderDemoteToHelperInvocation             = b32(c.shader_demote_to_helper_invocation)
	ef.maintenance5.maintenance5                           = b32(selected.maintenance5)
	ef.descriptor_heap.descriptorHeap                      = b32(selected.descriptor_heap)
	ef.untyped_pointers.shaderUntypedPointers              = b32(selected.descriptor_heap)
	ef.descriptor_buffer.descriptorBuffer                  = b32(!selected.descriptor_heap)
	ef.address_commands.deviceAddressCommands              = b32(selected.address_commands)
	ef.unified_image_layouts.unifiedImageLayouts           = b32(c.unified_image_layouts)
	ef.swapchain_maintenance.swapchainMaintenance1         = b32(c.has_swapchain_maintenance)

	enabled_dev_exts: [dynamic; 10]cstring
	if selected.descriptor_heap {
		append(&enabled_dev_exts, vk.EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)
		append(&enabled_dev_exts, vk.KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)
		if selected.needs_maintenance5_ext do append(&enabled_dev_exts, vk.KHR_MAINTENANCE_5_EXTENSION_NAME)
	} else {
		append(&enabled_dev_exts, vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)
	}
	if selected.address_commands do append(&enabled_dev_exts, vk.KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME)
	if c.unified_image_layouts   do append(&enabled_dev_exts, vk.KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)
	if presentation {
		append(&enabled_dev_exts, vk.KHR_SWAPCHAIN_EXTENSION_NAME)
		if c.has_swapchain_maintenance {
			append(&enabled_dev_exts, vk.KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME if selected.khr_swapchain_maintenance else vk.EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
		}
	}

	dev_info := vk.DeviceCreateInfo{
		sType                   = .DEVICE_CREATE_INFO,
		pNext                   = &ef.core,
		queueCreateInfoCount    = u32(len(queue_infos)),
		pQueueCreateInfos       = raw_data(queue_infos[:]),
		enabledExtensionCount   = u32(len(enabled_dev_exts)),
		ppEnabledExtensionNames = raw_data(enabled_dev_exts[:]) if len(enabled_dev_exts) > 0 else nil,
	}
	vk_check(vk.CreateDevice(state.physical_device, &dev_info, nil, &state.device), "vkCreateDevice", 0, loc) or_return
	vk.load_proc_addresses_device(state.device)
	for &q in state.queues do vk.GetDeviceQueue(state.device, q.family_index, 0, &q.queue)

	if !supports_gpu_heap_memory(state.device, &state.memory_properties, state.queue_families[:], state.descriptor_heap) {
		return nil, unsupported_err(.Memory_Type_Unavailable, "device lacks required GPU heap memory types", loc)
	}
	tex_mem_type, tex_align, tex_mem_ok := select_texture_memory_type(
		state.physical_device, state.device, &state.physical_properties.limits,
		&state.memory_properties, &state.format_features, state.queue_families[:], loc,
	) or_return
	if !tex_mem_ok do return nil, unsupported_err(.Memory_Type_Unavailable, "device lacks compatible device-local texture memory type", loc)
	state.texture_memory_type, state.texture_heap_alignment = tex_mem_type, tex_align

	if state.descriptor_heap {
		if vk.WriteResourceDescriptorsEXT == nil || vk.WriteSamplerDescriptorsEXT == nil ||
		   vk.CmdBindResourceHeapEXT == nil || vk.CmdBindSamplerHeapEXT == nil || vk.CmdPushDataEXT == nil {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_EXT_descriptor_heap entry points missing", loc)
		}
	} else if vk.GetDescriptorEXT == nil || vk.GetDescriptorSetLayoutBindingOffsetEXT == nil ||
	          vk.CmdBindDescriptorBuffersEXT == nil || vk.CmdSetDescriptorBufferOffsetsEXT == nil {
		return nil, unsupported_err(.Missing_Device_Extension, "VK_EXT_descriptor_buffer entry points missing", loc)
	}
	create_descriptor_bindings(state, loc) or_return

	if selected.address_commands {
		if vk.CmdBindIndexBuffer3KHR == nil || vk.CmdDrawIndirect2KHR == nil || vk.CmdDrawIndexedIndirect2KHR == nil ||
		   vk.CmdDispatchIndirect2KHR == nil || vk.CmdCopyMemoryKHR == nil ||
		   vk.CmdCopyMemoryToImageKHR == nil || vk.CmdCopyImageToMemoryKHR == nil {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_KHR_device_address_commands entry points missing", loc)
		}
		if c.draw_indirect_count && (vk.CmdDrawIndirectCount2KHR == nil || vk.CmdDrawIndexedIndirectCount2KHR == nil) {
			return nil, unsupported_err(.Missing_Device_Extension, "VK_KHR_device_address_commands indirect count entry points missing", loc)
		}
	} else {
		state.buffer_map = new(Buffer_Address_Map, state.allocator, loc) or_return
	}

	if presentation {
		type_info := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE}
		sem_info  := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &type_info}
		vk_check(vk.CreateSemaphore(state.device, &sem_info, nil, &state.presentation_retirement), "vkCreateSemaphore (presentation)", 0, loc) or_return
		for i: u32 = 0; i < state.present_context_count; i += 1 {
			state.present_contexts[i] = create_present_context(state.device, loc) or_return
		}
	}

	state.caps                         = selected.caps
	state.caps.device_name             = string(cstring(&state.device_name_buf[0]))
	state.caps.max_sampled_descriptors = state.max_sampled_descriptors
	state.caps.max_storage_descriptors = state.max_storage_descriptors
	state.caps.max_sampler_descriptors = state.max_sampler_descriptors
	state.caps.texture_heap_alignment  = state.texture_heap_alignment

	if presentation {
		state.swapchain = new(Swapchain, state.allocator, loc) or_return
		state.swapchain^ = {
			state               = state,
			fallback_width      = present_setup.width,
			fallback_height     = present_setup.height,
			has_fallback_extent = present_setup.width != 0 || present_setup.height != 0,
			format              = actual_desc.swapchain_format if actual_desc.swapchain_format != .Undefined else .Bgra8_Srgb,
			color_space         = .EXTENDED_SRGB_LINEAR_EXT if actual_desc.swapchain_color_space == .Extended_Srgb_Linear else .SRGB_NONLINEAR,
			present_mode        = VK_PRESENT_MODES[actual_desc.present_mode],
		}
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
		if d.presentation_retirement != 0 do vk.DestroySemaphore(d.device, d.presentation_retirement, nil)
	}
	for &q in d.queues {
		delete(q.command_submit_infos, loc)
		delete(q.wait_submit_infos, loc)
	}
	queue.destroy(&d.swapchain_delete_queue)
	for i: u32 = 0; i < d.present_context_count; i += 1 {
		destroy_present_context(d.device, &d.present_contexts[i], loc)
	}
	if d.buffer_map != nil {
		assert(sync.atomic_load_explicit(&d.buffer_map.count, .Relaxed) == 0, "All Gpu_Heaps must be destroyed before destroy_device", loc)
		free(d.buffer_map, allocator, loc)
	}
	if d.device != nil {
		if d.pipeline_layout != 0 do vk.DestroyPipelineLayout(d.device, d.pipeline_layout, nil)
		for layout in d.descriptor_layouts do if layout != 0 do vk.DestroyDescriptorSetLayout(d.device, layout, nil)
		vk.DestroyDevice(d.device, nil)
	}
	if d.instance != nil {
		if d.surface != 0 do vk.DestroySurfaceKHR(d.instance, d.surface, nil)
		if d.debug_messenger != 0 && vk.DestroyDebugUtilsMessengerEXT != nil do vk.DestroyDebugUtilsMessengerEXT(d.instance, d.debug_messenger, nil)
		vk.DestroyInstance(d.instance, nil)
	}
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
	info := FORMAT_TABLE[format]
	if (info.depth || info.stencil) && (.Color_Attachment in usage) do return false
	if !info.depth && !info.stencil && (.Depth_Stencil_Attachment in usage) do return false
	if info.depth && info.stencil && (.Transfer_Source in usage || .Transfer_Destination in usage) do return false
	switch info.compression {
	case .None:
	case .Etc2: if !device.texture_compression_etc2 do return false
	case .Astc: if !device.caps.texture_compression_astc do return false
	case .Bc:   if !device.caps.texture_compression_bc do return false
	}
	required := required_format_features(usage)
	return (device.format_features[format] & required) == required
}

// -----------------------------------------------------------------------------
// Timeline Semaphores
// -----------------------------------------------------------------------------

create_timeline_semaphore :: proc(device: ^Device, initial_value: u64 = 0, loc := #caller_location) -> (sem: ^Timeline_Semaphore, err: Error) {
	assert(device != nil, "create_timeline_semaphore called with a null device", loc)
	result := new(Timeline_Semaphore, device.allocator, loc) or_return
	defer if err != nil do free(result, device.allocator, loc)
	result.state = device
	timeline_info := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = initial_value}
	create_info   := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &timeline_info}
	vk_check(vk.CreateSemaphore(device.device, &create_info, nil, &result.semaphore), "vkCreateSemaphore (timeline)", 0, loc) or_return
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
	vk_check(vk.GetSemaphoreCounterValue(semaphore.state.device, semaphore.semaphore, &value), "vkGetSemaphoreCounterValue", 0, loc) or_return
	return value, nil
}

wait_timeline :: proc(point: Timeline_Point, loc := #caller_location) -> Error {
	semaphore := point.semaphore
	assert(semaphore != nil && semaphore.state != nil && semaphore.semaphore != 0, "wait_timeline requires a live timeline semaphore", loc)
	handle, val := semaphore.semaphore, point.value
	wait_info := vk.SemaphoreWaitInfo{sType = .SEMAPHORE_WAIT_INFO, semaphoreCount = 1, pSemaphores = &handle, pValues = &val}
	return vk_check(vk.WaitSemaphores(semaphore.state.device, &wait_info, ~u64(0)), "vkWaitSemaphores (timeline)", 0, loc)
}
