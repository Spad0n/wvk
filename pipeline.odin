package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Graphics & Compute Pipeline State Objects
// Native: `VK_EXT_descriptor_heap` (`layout = 0`, inlined ShaderModuleCreateInfo via maintenance5)
// Fallback: `VK_EXT_descriptor_buffer` (`layout = device.pipeline_layout`, pure Vulkan 1.3)
// -----------------------------------------------------------------------------

create_graphics_pso :: proc(
	device: ^Device,
	desc: Graphics_PSO_Desc,
	loc := #caller_location,
) -> (pso: ^PSO, err: Error) {
	assert(device != nil, "create_graphics_pso called with a null device", loc)
	assert(len(desc.color_targets) <= MAX_COLOR_ATTACHMENTS, "color targets must fit the wrapper's attachment array", loc)
	if desc.rasterization.fill_mode == .Wireframe && !device.caps.fill_mode_non_solid {
		return nil, unsupported_err(.Feature_Unsupported, "Fill_Mode.Wireframe requires Device_Caps.fill_mode_non_solid", loc)
	}
	if desc.rasterization.depth_clamp && !device.caps.depth_clamp {
		return nil, unsupported_err(.Feature_Unsupported, "Rasterization_State.depth_clamp requires Device_Caps.depth_clamp", loc)
	}

	vert_code := resolve_shader_code(device, desc.vertex.code, loc) or_return
	has_frag := len(desc.fragment.code) > 0
	frag_code: []byte
	if has_frag {
		frag_code = resolve_shader_code(device, desc.fragment.code, loc) or_return
	}

	vert_entry: cstring = desc.vertex.entry_point if (desc.vertex.entry_point != nil && desc.vertex.entry_point != "") else "main"
	frag_entry: cstring = desc.fragment.entry_point if (desc.fragment.entry_point != nil && desc.fragment.entry_point != "") else "main"

	vert_module_info := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(vert_code),
		pCode    = (^u32)(raw_data(vert_code)),
	}
	frag_module_info := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(frag_code),
		pCode    = (^u32)(raw_data(frag_code)) if has_frag else nil,
	}

	vert_module: vk.ShaderModule
	frag_module: vk.ShaderModule
	if !device.descriptor_heap {
		vert_module = create_shader_module(device, vert_code, loc) or_return
		if has_frag {
			frag_module = create_shader_module(device, frag_code, loc) or_return
		}
	}
	defer if vert_module != 0 do vk.DestroyShaderModule(device.device, vert_module, nil)
	defer if frag_module != 0 do vk.DestroyShaderModule(device.device, frag_module, nil)

	stages := [2]vk.PipelineShaderStageCreateInfo{
		{
			sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
			pNext  = &vert_module_info if device.descriptor_heap else nil,
			stage  = {.VERTEX},
			module = 0 if device.descriptor_heap else vert_module,
			pName  = vert_entry,
		},
		{
			sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
			pNext  = &frag_module_info if device.descriptor_heap else nil,
			stage  = {.FRAGMENT},
			module = 0 if device.descriptor_heap else frag_module,
			pName  = frag_entry,
		},
	}

	vertex_input := vk.PipelineVertexInputStateCreateInfo {
		sType = .PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
	}
	input_assembly := vk.PipelineInputAssemblyStateCreateInfo {
		sType    = .PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		topology = to_vk_topology(desc.rasterization.topology),
	}
	viewport_state := vk.PipelineViewportStateCreateInfo {
		sType = .PIPELINE_VIEWPORT_STATE_CREATE_INFO,
	}
	rasterization := vk.PipelineRasterizationStateCreateInfo {
		sType                   = .PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		depthClampEnable        = b32(desc.rasterization.depth_clamp),
		polygonMode             = .LINE if desc.rasterization.fill_mode == .Wireframe else .FILL,
		cullMode                = {} if desc.rasterization.cull == .None else {.BACK},
		frontFace               = .CLOCKWISE if desc.rasterization.cull == .Counter_Clockwise else .COUNTER_CLOCKWISE,
		depthBiasEnable         = b32(desc.rasterization.depth_bias_constant != 0.0 || desc.rasterization.depth_bias_clamp != 0.0 || desc.rasterization.depth_bias_slope != 0.0),
		depthBiasConstantFactor = desc.rasterization.depth_bias_constant,
		depthBiasClamp          = desc.rasterization.depth_bias_clamp,
		depthBiasSlopeFactor    = desc.rasterization.depth_bias_slope,
		lineWidth               = 1.0,
	}
	multisample := vk.PipelineMultisampleStateCreateInfo {
		sType                = .PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		rasterizationSamples = {._1},
	}
	depth_stencil := vk.PipelineDepthStencilStateCreateInfo {
		sType = .PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
	}
	color_attachments: [dynamic; MAX_COLOR_ATTACHMENTS]vk.PipelineColorBlendAttachmentState
	for target in desc.color_targets {
		append(&color_attachments, vk.PipelineColorBlendAttachmentState{
			blendEnable         = b32(target.blend.enabled),
			srcColorBlendFactor = to_vk_blend_factor(target.blend.color.source, .ONE),
			dstColorBlendFactor = to_vk_blend_factor(target.blend.color.destination, .ZERO),
			colorBlendOp        = vk.BlendOp(target.blend.color.operation),
			srcAlphaBlendFactor = to_vk_blend_factor(target.blend.alpha.source, .ONE),
			dstAlphaBlendFactor = to_vk_blend_factor(target.blend.alpha.destination, .ZERO),
			alphaBlendOp        = vk.BlendOp(target.blend.alpha.operation),
			colorWriteMask      = transmute(vk.ColorComponentFlags)u32(target.write_mask.? or_else 0xf),
		})
	}
	color_blend := vk.PipelineColorBlendStateCreateInfo {
		sType           = .PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		attachmentCount = u32(len(color_attachments)),
		pAttachments    = raw_data(color_attachments[:]),
	}
	dynamic_states := [?]vk.DynamicState{
		.VIEWPORT_WITH_COUNT,
		.SCISSOR_WITH_COUNT,
		.DEPTH_TEST_ENABLE,
		.DEPTH_WRITE_ENABLE,
		.DEPTH_COMPARE_OP,
		.STENCIL_TEST_ENABLE,
		.STENCIL_OP,
		.STENCIL_COMPARE_MASK,
		.STENCIL_WRITE_MASK,
		.STENCIL_REFERENCE,
	}
	dynamic_state := vk.PipelineDynamicStateCreateInfo {
		sType             = .PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		dynamicStateCount = u32(len(dynamic_states)),
		pDynamicStates    = &dynamic_states[0],
	}
	color_formats: [dynamic; MAX_COLOR_ATTACHMENTS]vk.Format
	for target in desc.color_targets {
		append(&color_formats, to_vk_format(target.format))
	}
	rendering_info := vk.PipelineRenderingCreateInfo {
		sType                   = .PIPELINE_RENDERING_CREATE_INFO,
		colorAttachmentCount    = u32(len(color_formats)),
		pColorAttachmentFormats = raw_data(color_formats[:]),
		depthAttachmentFormat   = to_vk_format(desc.depth_format),
		stencilAttachmentFormat = to_vk_format(desc.stencil_format),
	}
	flags_info := vk.PipelineCreateFlags2CreateInfo {
		sType = .PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
		pNext = &rendering_info,
		flags = {.DESCRIPTOR_HEAP_EXT},
	}
	pso_info := vk.GraphicsPipelineCreateInfo {
		sType               = .GRAPHICS_PIPELINE_CREATE_INFO,
		pNext               = &flags_info if device.descriptor_heap else &rendering_info,
		flags               = {} if device.descriptor_heap else {.DESCRIPTOR_BUFFER_EXT},
		stageCount          = 2 if has_frag else 1,
		pStages             = &stages[0],
		pVertexInputState   = &vertex_input,
		pInputAssemblyState = &input_assembly,
		pViewportState      = &viewport_state,
		pRasterizationState = &rasterization,
		pMultisampleState   = &multisample,
		pDepthStencilState  = &depth_stencil,
		pColorBlendState    = &color_blend,
		pDynamicState       = &dynamic_state,
		layout              = 0 if device.descriptor_heap else device.pipeline_layout,
		basePipelineIndex   = -1,
	}
	result := new(PSO, device.allocator, loc) or_return
	result.state = device
	result.bind_point = .GRAPHICS
	if err := vk_check(vk.CreateGraphicsPipelines(device.device, 0, 1, &pso_info, nil, &result.pso), "vkCreateGraphicsPipelines", 0, loc); err != nil {
		free(result, device.allocator, loc)
		return nil, err
	}
	return result, nil
}

create_compute_pso :: proc(
	device: ^Device,
	compute: Shader_Stage,
	loc := #caller_location,
) -> (pso: ^PSO, err: Error) {
	assert(device != nil, "create_compute_pso called with a null device", loc)
	comp_code := resolve_shader_code(device, compute.code, loc) or_return

	entry: cstring = compute.entry_point if (compute.entry_point != nil && compute.entry_point != "") else "main"
	comp_module_info := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(comp_code),
		pCode    = (^u32)(raw_data(comp_code)),
	}

	comp_module: vk.ShaderModule
	if !device.descriptor_heap {
		comp_module = create_shader_module(device, comp_code, loc) or_return
	}
	defer if comp_module != 0 do vk.DestroyShaderModule(device.device, comp_module, nil)

	stage := vk.PipelineShaderStageCreateInfo {
		sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		pNext  = &comp_module_info if device.descriptor_heap else nil,
		stage  = {.COMPUTE},
		module = 0 if device.descriptor_heap else comp_module,
		pName  = entry,
	}
	flags_info := vk.PipelineCreateFlags2CreateInfo {
		sType = .PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
		flags = {.DESCRIPTOR_HEAP_EXT},
	}
	pso_info := vk.ComputePipelineCreateInfo {
		sType             = .COMPUTE_PIPELINE_CREATE_INFO,
		pNext             = &flags_info if device.descriptor_heap else nil,
		flags             = {} if device.descriptor_heap else {.DESCRIPTOR_BUFFER_EXT},
		stage             = stage,
		layout            = 0 if device.descriptor_heap else device.pipeline_layout,
		basePipelineIndex = -1,
	}
	result := new(PSO, device.allocator, loc) or_return
	result.state = device
	result.bind_point = .COMPUTE
	if err := vk_check(vk.CreateComputePipelines(device.device, 0, 1, &pso_info, nil, &result.pso), "vkCreateComputePipelines", 0, loc); err != nil {
		free(result, device.allocator, loc)
		return nil, err
	}
	return result, nil
}

destroy_pso :: proc(pso: ^PSO, loc := #caller_location) {
	if pso == nil do return
	assert(pso.state != nil, "destroy_pso called on an invalid PSO", loc)
	allocator := pso.state.allocator
	if pso.pso != 0 {
		vk.DestroyPipeline(pso.state.device, pso.pso, nil)
	}
	free(pso, allocator, loc)
}
