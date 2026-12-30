package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Pipeline State Types
// -----------------------------------------------------------------------------

// Triangle face culling mode for `Rasterization_State`.
Cull_Mode :: enum u8 {
	None,
	Clockwise,
	Counter_Clockwise,
}

// Primitive assembly topology for graphics PSOs (`Rasterization_State.topology`).
Primitive_Topology :: enum u8 {
	Triangles = 0, // Triangle list (default).
	Lines,         // Line list.
	Points,        // Point list (Vulkan 1.3 requires the vertex shader to write `PointSize`).
}

// Polygon rasterization mode for `Rasterization_State.fill_mode`.
Fill_Mode :: enum u8 {
	Solid = 0, // Filled polygons (default).
	Wireframe, // Wireframe outlines (requires `Device_Caps.fill_mode_non_solid`).
}

// Blend factor for `Blend_Component_State`.
Blend_Factor :: enum u8 {
	Default = 0,
	Zero,
	One,
	Source_Color,
	One_Minus_Source_Color,
	Destination_Color,
	One_Minus_Destination_Color,
	Source_Alpha,
	One_Minus_Source_Alpha,
	Destination_Alpha,
	One_Minus_Destination_Alpha,
	Source_Alpha_Saturate,
}

// Blend equation for `Blend_Component_State`.
Blend_Op :: enum u8 {
	Add,
	Subtract,
	Reverse_Subtract,
	Minimum,
	Maximum,
}

// Color or alpha channel blend equation for `Blend_State`.
Blend_Component_State :: struct {
	source:      Blend_Factor,
	destination: Blend_Factor,
	operation:   Blend_Op,
}

// Per-target blend configuration for `Color_Target_Desc`.
Blend_State :: struct {
	enabled: bool,
	color:   Blend_Component_State,
	alpha:   Blend_Component_State,
}

// Describes one color attachment slot in `Graphics_PSO_Desc`.
Color_Target_Desc :: struct {
	format:     Format,
	blend:      Blend_State,
	write_mask: Maybe(u8),
}

// Fixed-function rasterization state baked into graphics PSOs.
Rasterization_State :: struct {
	cull:                Cull_Mode,
	fill_mode:           Fill_Mode,
	topology:            Primitive_Topology,
	depth_clamp:         bool,
	depth_bias_constant: f32,
	depth_bias_clamp:    f32,
	depth_bias_slope:    f32,
}

// Precompiled SPIR-V bytecode and entry point for PSO creation.
Shader_Stage :: struct {
	code:        []byte,
	entry_point: cstring,
}

// Pipeline descriptor for `create_graphics_pso`.
Graphics_PSO_Desc :: struct {
	vertex:         Shader_Stage,
	fragment:       Shader_Stage,
	color_targets:  []Color_Target_Desc,
	depth_format:   Format,
	stencil_format: Format,
	rasterization:  Rasterization_State,
}

// Opaque graphics or compute pipeline state object created with `create_*_pso`.
PSO :: struct {
	state:      ^Device,
	pso:        vk.Pipeline,
	bind_point: vk.PipelineBindPoint,
}

// -----------------------------------------------------------------------------
// Graphics & Compute Pipeline State Objects
// -----------------------------------------------------------------------------

@(private = "file")
Prepared_Stage :: struct {
	module_info: vk.ShaderModuleCreateInfo,
	module:      vk.ShaderModule,
	stage_info:  vk.PipelineShaderStageCreateInfo,
}

// Honest explicit mutation: `out.stage_info.pNext` points to `&out.module_info` when `use_descriptor_heap` is true.
@(private = "file")
prepare_shader_stage :: proc(
	vk_device: vk.Device,
	use_descriptor_heap: bool,
	stage_flag: vk.ShaderStageFlags,
	stage: Shader_Stage,
	out: ^Prepared_Stage,
	loc := #caller_location,
) -> Error {
	spv := resolve_shader_code(use_descriptor_heap, stage.code, loc) or_return
	entry: cstring = stage.entry_point if (stage.entry_point != nil && stage.entry_point != "") else "main"
	out.module_info = {sType = .SHADER_MODULE_CREATE_INFO, codeSize = len(spv), pCode = (^u32)(raw_data(spv))}
	if !use_descriptor_heap {
		out.module = create_shader_module(vk_device, spv, loc) or_return
	}
	out.stage_info = {
		sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		pNext  = &out.module_info if use_descriptor_heap else nil,
		stage  = stage_flag,
		module = 0 if use_descriptor_heap else out.module,
		pName  = entry,
	}
	return nil
}

create_graphics_pso :: proc(device: ^Device, desc: Graphics_PSO_Desc, loc := #caller_location) -> (pso: ^PSO, err: Error) {
	assert(device != nil, "create_graphics_pso called with a null device", loc)
	assert(len(desc.color_targets) <= MAX_COLOR_ATTACHMENTS, "color targets must fit the wrapper's attachment array", loc)
	if desc.rasterization.fill_mode == .Wireframe && !device.caps.fill_mode_non_solid {
		return nil, unsupported_err(.Feature_Unsupported, "Fill_Mode.Wireframe requires Device_Caps.fill_mode_non_solid", loc)
	}
	if desc.rasterization.depth_clamp && !device.caps.depth_clamp {
		return nil, unsupported_err(.Feature_Unsupported, "Rasterization_State.depth_clamp requires Device_Caps.depth_clamp", loc)
	}

	vert, frag: Prepared_Stage
	defer if vert.module != 0 do vk.DestroyShaderModule(device.device, vert.module, nil)
	defer if frag.module != 0 do vk.DestroyShaderModule(device.device, frag.module, nil)

	prepare_shader_stage(device.device, device.descriptor_heap, {.VERTEX}, desc.vertex, &vert, loc) or_return
	has_frag := len(desc.fragment.code) > 0
	if has_frag do prepare_shader_stage(device.device, device.descriptor_heap, {.FRAGMENT}, desc.fragment, &frag, loc) or_return
	stages := [2]vk.PipelineShaderStageCreateInfo{vert.stage_info, frag.stage_info}

	r := desc.rasterization
	vertex_input   := vk.PipelineVertexInputStateCreateInfo{sType = .PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}
	input_assembly := vk.PipelineInputAssemblyStateCreateInfo{sType = .PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, topology = VK_TOPOLOGIES[r.topology]}
	viewport_state := vk.PipelineViewportStateCreateInfo{sType = .PIPELINE_VIEWPORT_STATE_CREATE_INFO}
	multisample    := vk.PipelineMultisampleStateCreateInfo{sType = .PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, rasterizationSamples = {._1}}
	depth_stencil  := vk.PipelineDepthStencilStateCreateInfo{sType = .PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO}
	rasterization  := vk.PipelineRasterizationStateCreateInfo{
		sType                   = .PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		depthClampEnable        = b32(r.depth_clamp),
		polygonMode             = .LINE if r.fill_mode == .Wireframe else .FILL,
		cullMode                = {} if r.cull == .None else {.BACK},
		frontFace               = .CLOCKWISE if r.cull == .Counter_Clockwise else .COUNTER_CLOCKWISE,
		depthBiasEnable         = b32(r.depth_bias_constant != 0.0 || r.depth_bias_clamp != 0.0 || r.depth_bias_slope != 0.0),
		depthBiasConstantFactor = r.depth_bias_constant,
		depthBiasClamp          = r.depth_bias_clamp,
		depthBiasSlopeFactor    = r.depth_bias_slope,
		lineWidth               = 1.0,
	}

	color_attachments: [MAX_COLOR_ATTACHMENTS]vk.PipelineColorBlendAttachmentState
	color_formats: [MAX_COLOR_ATTACHMENTS]vk.Format
	for target, i in desc.color_targets {
		color_attachments[i] = {
			blendEnable         = b32(target.blend.enabled),
			srcColorBlendFactor = to_vk_blend_factor(target.blend.color.source, .ONE),
			dstColorBlendFactor = to_vk_blend_factor(target.blend.color.destination, .ZERO),
			colorBlendOp        = vk.BlendOp(target.blend.color.operation),
			srcAlphaBlendFactor = to_vk_blend_factor(target.blend.alpha.source, .ONE),
			dstAlphaBlendFactor = to_vk_blend_factor(target.blend.alpha.destination, .ZERO),
			alphaBlendOp        = vk.BlendOp(target.blend.alpha.operation),
			colorWriteMask      = transmute(vk.ColorComponentFlags)u32(target.write_mask.? or_else 0xf),
		}
		color_formats[i] = to_vk_format(target.format)
	}
	target_count := u32(len(desc.color_targets))
	color_blend := vk.PipelineColorBlendStateCreateInfo{
		sType           = .PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		attachmentCount = target_count,
		pAttachments    = &color_attachments[0] if target_count > 0 else nil,
	}
	dynamic_states := [?]vk.DynamicState{
		.VIEWPORT_WITH_COUNT, .SCISSOR_WITH_COUNT,
		.DEPTH_TEST_ENABLE, .DEPTH_WRITE_ENABLE, .DEPTH_COMPARE_OP,
		.STENCIL_TEST_ENABLE, .STENCIL_OP, .STENCIL_COMPARE_MASK, .STENCIL_WRITE_MASK, .STENCIL_REFERENCE,
	}
	dynamic_state := vk.PipelineDynamicStateCreateInfo{
		sType             = .PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		dynamicStateCount = u32(len(dynamic_states)),
		pDynamicStates    = &dynamic_states[0],
	}
	rendering_info := vk.PipelineRenderingCreateInfo{
		sType                   = .PIPELINE_RENDERING_CREATE_INFO,
		colorAttachmentCount    = target_count,
		pColorAttachmentFormats = &color_formats[0] if target_count > 0 else nil,
		depthAttachmentFormat   = to_vk_format(desc.depth_format),
		stencilAttachmentFormat = to_vk_format(desc.stencil_format),
	}
	flags_info := vk.PipelineCreateFlags2CreateInfo{sType = .PIPELINE_CREATE_FLAGS_2_CREATE_INFO, pNext = &rendering_info, flags = {.DESCRIPTOR_HEAP_EXT}}
	pso_info := vk.GraphicsPipelineCreateInfo{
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
	defer if err != nil do free(result, device.allocator, loc)
	result.state, result.bind_point = device, .GRAPHICS
	vk_check(vk.CreateGraphicsPipelines(device.device, 0, 1, &pso_info, nil, &result.pso), "vkCreateGraphicsPipelines", 0, loc) or_return
	return result, nil
}

create_compute_pso :: proc(device: ^Device, compute: Shader_Stage, loc := #caller_location) -> (pso: ^PSO, err: Error) {
	assert(device != nil, "create_compute_pso called with a null device", loc)
	comp: Prepared_Stage
	defer if comp.module != 0 do vk.DestroyShaderModule(device.device, comp.module, nil)
	prepare_shader_stage(device.device, device.descriptor_heap, {.COMPUTE}, compute, &comp, loc) or_return

	flags_info := vk.PipelineCreateFlags2CreateInfo{sType = .PIPELINE_CREATE_FLAGS_2_CREATE_INFO, flags = {.DESCRIPTOR_HEAP_EXT}}
	pso_info := vk.ComputePipelineCreateInfo{
		sType             = .COMPUTE_PIPELINE_CREATE_INFO,
		pNext             = &flags_info if device.descriptor_heap else nil,
		flags             = {} if device.descriptor_heap else {.DESCRIPTOR_BUFFER_EXT},
		stage             = comp.stage_info,
		layout            = 0 if device.descriptor_heap else device.pipeline_layout,
		basePipelineIndex = -1,
	}
	result := new(PSO, device.allocator, loc) or_return
	defer if err != nil do free(result, device.allocator, loc)
	result.state, result.bind_point = device, .COMPUTE
	vk_check(vk.CreateComputePipelines(device.device, 0, 1, &pso_info, nil, &result.pso), "vkCreateComputePipelines", 0, loc) or_return
	return result, nil
}

destroy_pso :: proc(pso: ^PSO, loc := #caller_location) {
	if pso == nil do return
	assert(pso.state != nil, "destroy_pso called on an invalid PSO", loc)
	allocator := pso.state.allocator
	if pso.pso != 0 do vk.DestroyPipeline(pso.state.device, pso.pso, nil)
	free(pso, allocator, loc)
}
