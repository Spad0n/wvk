package wvk

import "base:runtime"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Command, Synchronization, Render Pass & Copy Types
// -----------------------------------------------------------------------------

// Describes a queue submission for `submit` or `submit_and_present`.
Submit_Desc :: struct {
	commands:   []^Command_Buffer, // Ended command buffers to execute in order.
	waits:      []Timeline_Point,  // Optional GPU-side timeline waits covering all command stages before execution begins.
	completion: Timeline_Point,    // Required timeline point signaled after all commands in this batch complete.
}

// Comparison operator for depth testing, stencil testing, and comparison samplers.
Compare_Op :: enum u8 {
	Default = 0,
	Never,
	Less,
	Equal,
	Less_Equal,
	Greater,
	Not_Equal,
	Greater_Equal,
	Always,
}

// Index element size for `draw_indexed` and `draw_indexed_indirect`.
Index_Type :: enum u8 {
	Uint16,
	Uint32,
}

// Render-pass attachment load operation.
Load_Op :: enum u8 {
	Load,
	Clear,
	Discard,
}

// Render-pass attachment store operation.
Store_Op :: enum u8 {
	Store,
	Discard,
}

// Stencil buffer update operation for `Stencil_Face_State`.
Stencil_Op :: enum u8 {
	Keep,
	Zero,
	Replace,
	Increment_Clamp,
	Decrement_Clamp,
	Invert,
	Increment_Wrap,
	Decrement_Wrap,
}

// Pipeline execution stages combined into `Stage` for `barrier` and `write_timestamp`.
Stage_Flag :: enum u64 {
	Indirect            = 0,
	Index_Input         = 1,
	Vertex              = 2,
	Depth_Stencil_Tests = 3,
	Fragment            = 4,
	Color_Output        = 5,
	Compute             = 6,
	Transfer            = 7,
	Host                = 8,
	All_Commands        = 9,
	Dispatch_Indirect   = 10,
}
Stage :: distinct bit_set[Stage_Flag; u64]

// Memory access scopes combined into `Access` for `barrier`.
Access_Flag :: enum u64 {
	Transfer_Read       = 0,
	Transfer_Write      = 1,
	Shader_Read         = 2,
	Shader_Write        = 3,
	Color_Read          = 4,
	Color_Write         = 5,
	Depth_Stencil_Read  = 6,
	Depth_Stencil_Write = 7,
	Indirect_Read       = 8,
	Index_Read          = 9,
	Host_Read           = 10,
	Descriptor_Read     = 11,
	Host_Write          = 12,
}
Access :: distinct bit_set[Access_Flag; u64]

// Dynamic viewport rectangle for `set_viewport`.
Viewport :: struct {
	x, y, width, height, min_depth, max_depth: f32,
}

// Dynamic scissor rectangle for `set_scissor`.
Scissor :: struct {
	x, y:          i32,
	width, height: u32,
}

// Front- or back-face stencil operations for `Depth_Stencil_State`.
Stencil_Face_State :: struct {
	compare:    Compare_Op,
	fail:       Stencil_Op,
	pass:       Stencil_Op,
	depth_fail: Stencil_Op,
	reference:  u8,
}

// Dynamic depth and stencil state passed to `set_depth_stencil`.
Depth_Stencil_State :: struct {
	depth_test:         bool,
	depth_write:        bool,
	depth_compare:      Compare_Op,
	stencil_test:       bool,
	stencil_read_mask:  Maybe(u8),
	stencil_write_mask: Maybe(u8),
	front:              Stencil_Face_State,
	back:               Stencil_Face_State,
}

// RGBA clear color (`[4]f32`).
Clear_Color :: [4]f32

// Color attachment description for `Rendering_Desc`.
Color_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       Clear_Color,
}

// Depth attachment description for `Rendering_Desc`.
Depth_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       f32,
}

// Stencil attachment description for `Rendering_Desc`.
Stencil_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       u8,
}

// Render-pass attachments passed to `begin_render_pass`.
Rendering_Desc :: struct {
	colors:  []Color_Attachment,
	depth:   Depth_Attachment,
	stencil: Stencil_Attachment,
}

// Flags combined into `Rendering_Flags` for split (suspending/resuming) render passes.
Rendering_Flag :: enum u32 {
	Suspending = 1,
	Resuming   = 2,
}
Rendering_Flags :: distinct bit_set[Rendering_Flag; u32]

// Region and memory layout description for `copy_memory_to_texture` and `copy_texture_to_memory`.
Texture_Copy_Desc :: struct {
	mip_level:         u32,
	base_slice:        u32,
	slice_count:       u32,
	offset:            [3]u32,
	extent:            [3]u32,
	row_pitch_bytes:   u64,
	slice_pitch_bytes: u64,
}

// Region description for `copy_texture` (texture-to-texture GPU copy).
Texture_To_Texture_Copy_Desc :: struct {
	src_mip_level:  u32,
	src_base_slice: u32,
	src_offset:     [3]u32,
	dst_mip_level:  u32,
	dst_base_slice: u32,
	dst_offset:     [3]u32,
	slice_count:    u32,
	extent:         [3]u32,
	aspect:         Texture_Aspect,
}

// Opaque one-shot command buffer handle obtained from `begin_commands` and invalidated on `reset_command_pool`.
Command_Buffer :: struct {
	state:                  ^Device,
	next:                   ^Command_Buffer,
	command_pool:           vk.CommandPool,
	command_buffer:         vk.CommandBuffer,
	epilogue:               vk.CommandBuffer,
	family_index:           u32,
	queue_flags:            vk.QueueFlags,
	timestamp_pool:         vk.QueryPool,
	timestamp_destinations: []^u64,
	timestamp_results:      []u64,
	timestamp_count:        u32,
	swapchain:              ^Swapchain,
	bound_texture_heap:     ^Texture_Descriptor_Heap,
	bound_sampler_heap:     ^Sampler_Descriptor_Heap,
	pending_barrier:        vk.MemoryBarrier2,
	acquire_barrier:        vk.ImageMemoryBarrier2,
	submitted:              bool,
	has_epilogue:           bool,
}

// Opaque transient command pool handle created with `create_command_pool`.
Command_Pool :: struct {
	allocator:    runtime.Allocator,
	state:        ^Device,
	command_pool: vk.CommandPool,
	family_index: u32,
	queue_flags:  vk.QueueFlags,
	first:        ^Command_Buffer,
	last:         ^Command_Buffer,
	next_buffer:  ^Command_Buffer,
	timestamps:   bool,
}

// -----------------------------------------------------------------------------
// Command Pools, Recording & Queue Submission
// -----------------------------------------------------------------------------

create_command_pool :: proc(
	device: ^Device,
	queue: Queue = .Main,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: ^Command_Pool, err: Error) {
	assert(device != nil, "create_command_pool called with a null device", loc)
	q := device_queue(device, queue)
	pool := new(Command_Pool, allocator, loc) or_return
	defer if err != nil do free(pool, allocator, loc)
	pool^ = {allocator = allocator, state = device, family_index = q.family_index, queue_flags = q.flags, timestamps = q.timestamps}
	pool_info := vk.CommandPoolCreateInfo{sType = .COMMAND_POOL_CREATE_INFO, flags = {.TRANSIENT}, queueFamilyIndex = q.family_index}
	vk_check(vk.CreateCommandPool(device.device, &pool_info, nil, &pool.command_pool), "vkCreateCommandPool", 0, loc) or_return
	return pool, nil
}

destroy_command_pool :: proc(pool: ^Command_Pool, loc := #caller_location) {
	if pool == nil do return
	allocator := pool.allocator
	for pool.first != nil {
		cmd := pool.first
		assert(cmd.swapchain == nil, "an acquired swapchain image must be presented before destroying its command pool", loc)
		pool.first = cmd.next
		if cmd.timestamp_pool != 0 do vk.DestroyQueryPool(pool.state.device, cmd.timestamp_pool, nil)
		delete(cmd.timestamp_destinations, allocator, loc)
		delete(cmd.timestamp_results, allocator, loc)
		free(cmd, allocator, loc)
	}
	vk.DestroyCommandPool(pool.state.device, pool.command_pool, nil)
	free(pool, allocator, loc)
}

reset_command_pool :: proc(pool: ^Command_Pool, loc := #caller_location) -> Error {
	assert(pool != nil && pool.state != nil && pool.command_pool != 0, "reset_command_pool requires a valid command pool", loc)
	for cmd := pool.first; cmd != nil; cmd = cmd.next {
		assert(cmd.swapchain == nil, "an acquired swapchain image must be presented before resetting its command pool", loc)
		cmd.submitted, cmd.timestamp_count = false, 0
	}
	vk_check(vk.ResetCommandPool(pool.state.device, pool.command_pool, {}), "vkResetCommandPool", 0, loc) or_return
	pool.next_buffer = pool.first
	return nil
}

read_timestamps :: proc(pool: ^Command_Pool, loc := #caller_location) -> Error {
	assert(pool != nil && pool.state != nil, "read_timestamps requires a valid command pool", loc)
	for cmd := pool.first; cmd != nil; cmd = cmd.next {
		if !cmd.submitted || cmd.timestamp_count == 0 do continue
		vk_check(vk.GetQueryPoolResults(
			pool.state.device, cmd.timestamp_pool, 0, cmd.timestamp_count,
			int(size_of(u64) * cmd.timestamp_count), raw_data(cmd.timestamp_results), size_of(u64), {._64},
		), "vkGetQueryPoolResults", 0, loc) or_return
		for i: u32 = 0; i < cmd.timestamp_count; i += 1 do cmd.timestamp_destinations[i]^ = cmd.timestamp_results[i]
		cmd.timestamp_count = 0
	}
	return nil
}

@(private = "file")
allocate_command_buffer :: proc(pool: ^Command_Pool, loc := #caller_location) -> (cmd: ^Command_Buffer, err: Error) {
	cmd = new(Command_Buffer, pool.allocator, loc) or_return
	defer if err != nil {
		delete(cmd.timestamp_destinations, pool.allocator, loc)
		delete(cmd.timestamp_results, pool.allocator, loc)
		if cmd.timestamp_pool != 0 do vk.DestroyQueryPool(pool.state.device, cmd.timestamp_pool, nil)
		if cmd.command_buffer != nil do vk.FreeCommandBuffers(pool.state.device, pool.command_pool, 1, &cmd.command_buffer)
		free(cmd, pool.allocator, loc)
	}
	cmd.state, cmd.command_pool, cmd.family_index, cmd.queue_flags = pool.state, pool.command_pool, pool.family_index, pool.queue_flags
	alloc_info := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = pool.command_pool, level = .PRIMARY, commandBufferCount = 1}
	vk_check(vk.AllocateCommandBuffers(pool.state.device, &alloc_info, &cmd.command_buffer), "vkAllocateCommandBuffers", 0, loc) or_return
	if pool.timestamps {
		q_count := pool.state.timestamp_query_count
		q_info := vk.QueryPoolCreateInfo{sType = .QUERY_POOL_CREATE_INFO, queryType = .TIMESTAMP, queryCount = q_count}
		vk_check(vk.CreateQueryPool(pool.state.device, &q_info, nil, &cmd.timestamp_pool), "vkCreateQueryPool", 0, loc) or_return
		cmd.timestamp_destinations = make([]^u64, q_count, pool.allocator, loc) or_return
		cmd.timestamp_results      = make([]u64, q_count, pool.allocator, loc) or_return
	}
	return cmd, nil
}

begin_commands :: proc(pool: ^Command_Pool, loc := #caller_location) -> (cmd: ^Command_Buffer, err: Error) {
	assert(pool != nil && pool.state != nil && pool.command_pool != 0, "begin_commands requires a valid command pool", loc)
	reused := pool.next_buffer != nil
	commands := pool.next_buffer
	if reused {
		pool.next_buffer = commands.next
	} else {
		commands = allocate_command_buffer(pool, loc) or_return
		if pool.last != nil { pool.last.next = commands } else { pool.first = commands }
		pool.last = commands
	}
	assert(commands.swapchain == nil, "command buffer still holds an unpresented swapchain", loc)
	begin_info := vk.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO, flags = {.ONE_TIME_SUBMIT}}
	if b_err := vk_check(vk.BeginCommandBuffer(commands.command_buffer, &begin_info), "vkBeginCommandBuffer", 0, loc); b_err != nil {
		if reused do pool.next_buffer = commands
		return nil, b_err
	}
	commands.timestamp_count    = 0
	commands.bound_texture_heap = nil
	commands.bound_sampler_heap = nil
	commands.pending_barrier    = {}
	commands.acquire_barrier    = {}
	commands.submitted          = false
	commands.has_epilogue       = false
	if commands.timestamp_pool != 0 {
		vk.ResetQueryPool(pool.state.device, commands.timestamp_pool, 0, pool.state.timestamp_query_count)
	}
	return commands, nil
}

end_commands :: proc(commands: ^Command_Buffer, loc := #caller_location) -> Error {
	assert(commands != nil, "end_commands called with a null command buffer", loc)
	flush_barriers(commands, loc)
	command_buffer := commands.command_buffer
	if commands.swapchain != nil {
		vk_check(vk.EndCommandBuffer(command_buffer), "vkEndCommandBuffer", 0, loc) or_return
		if commands.epilogue == nil {
			alloc_info := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = commands.command_pool, level = .PRIMARY, commandBufferCount = 1}
			vk_check(vk.AllocateCommandBuffers(commands.state.device, &alloc_info, &commands.epilogue), "vkAllocateCommandBuffers (epilogue)", 0, loc) or_return
		}
		begin_info := vk.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO, flags = {.ONE_TIME_SUBMIT}}
		command_buffer = commands.epilogue
		vk_check(vk.BeginCommandBuffer(command_buffer, &begin_info), "vkBeginCommandBuffer (epilogue)", 0, loc) or_return
		commands.has_epilogue = true
		swapchain := commands.swapchain
		assert(swapchain.acquired && swapchain.transition_commands == commands, "swapchain transition commands mismatch", loc)
		barrier_info := [1]vk.ImageMemoryBarrier2{{
			sType               = .IMAGE_MEMORY_BARRIER_2,
			srcStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			srcAccessMask       = {.COLOR_ATTACHMENT_WRITE},
			oldLayout           = SWAPCHAIN_RENDER_LAYOUT,
			newLayout           = .PRESENT_SRC_KHR,
			srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			image               = swapchain.images[swapchain.image_index],
			subresourceRange    = {aspectMask = {.COLOR}, levelCount = 1, layerCount = 1},
		}}
		record_image_barriers(command_buffer, barrier_info[:], loc)
	}
	return vk_check(vk.EndCommandBuffer(command_buffer), "vkEndCommandBuffer", 0, loc)
}

submit :: proc(device: ^Device, desc: Submit_Desc, queue: Queue = .Main, loc := #caller_location) -> Error {
	assert(device != nil, "submit called with a null device", loc)
	when ODIN_DEBUG {
		for cmd in desc.commands do assert(cmd != nil && cmd.swapchain == nil, "swapchain commands require submit_and_present", loc)
	}
	return submit_commands(device, desc, queue, 0, 0, 0, loc)
}

submit_and_present :: proc(device: ^Device, desc: Submit_Desc, loc := #caller_location) -> Error {
	assert(device != nil, "submit_and_present called with a null device", loc)
	swapchain := device.swapchain
	assert(swapchain != nil && swapchain.acquired && swapchain.transition_commands != nil && swapchain.present_context != nil, "submit_and_present requires an acquired swapchain image", loc)
	when ODIN_DEBUG {
		contains_swapchain := false
		for cmd in desc.commands {
			assert(cmd != nil && (cmd.swapchain == nil || cmd == swapchain.transition_commands), "unexpected swapchain command buffer in submit_and_present", loc)
			if cmd == swapchain.transition_commands do contains_swapchain = true
		}
		assert(contains_swapchain, "presentation submission must include the acquired command buffer", loc)
	}
	present_context := swapchain.present_context
	assert(!present_context.present_pending && present_context.swapchain == 0, "present context is still pending", loc)
	vk_check(vk.ResetFences(device.device, 1, &present_context.presented), "vkResetFences (present)", 0, loc) or_return
	rendered_sem := present_context.rendered if device.swapchain_maintenance else swapchain.rendered[swapchain.image_index]
	submit_fence := vk.Fence(0) if device.swapchain_maintenance else present_context.presented
	submit_commands(device, desc, .Main, present_context.acquired, rendered_sem, submit_fence, loc) or_return
	swapchain.transition_commands.swapchain = nil
	swapchain.transition_commands = nil
	swapchain.initialized[swapchain.image_index] = true

	fence_info   := vk.SwapchainPresentFenceInfoKHR{sType = .SWAPCHAIN_PRESENT_FENCE_INFO_KHR, swapchainCount = 1, pFences = &present_context.presented}
	present_mode := swapchain.present_mode
	mode_info    := vk.SwapchainPresentModeInfoKHR{sType = .SWAPCHAIN_PRESENT_MODE_INFO_KHR, pNext = &fence_info, swapchainCount = 1, pPresentModes = &present_mode}
	present_info := vk.PresentInfoKHR{
		sType = .PRESENT_INFO_KHR, pNext = &mode_info if device.swapchain_maintenance else nil,
		waitSemaphoreCount = 1, pWaitSemaphores = &rendered_sem,
		swapchainCount = 1, pSwapchains = &swapchain.handle, pImageIndices = &swapchain.image_index,
	}

	main_q := device_queue(device, .Main)
	sync.mutex_lock(&main_q.mutex)
	result := vk.QueuePresentKHR(main_q.queue, &present_info)
	sync.mutex_unlock(&main_q.mutex)

	present_context.present_pending = true
	present_context.swapchain       = swapchain.handle
	swapchain.present_context       = nil
	swapchain.acquired              = false
	device.acquired_swapchain       = nil
	device.next_present_context     = (device.next_present_context + 1) % device.present_context_count
	if result == .ERROR_OUT_OF_DATE_KHR {
		swapchain.recreate_required = true
	} else if result == .SUBOPTIMAL_KHR {
		changed := swapchain_surface_configuration_changed(swapchain, loc) or_return
		swapchain.recreate_required = swapchain.recreate_required || changed
	} else if result != .SUCCESS {
		return vk_check(result, "vkQueuePresentKHR", 0, loc)
	}
	return nil
}

// -----------------------------------------------------------------------------
// Command Recording: State, Descriptors, Render Pass
// -----------------------------------------------------------------------------

write_timestamp :: proc(commands: ^Command_Buffer, cpu_destination: ^u64, stage: Stage = {.All_Commands}, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "write_timestamp requires a valid command buffer", loc)
	if commands.timestamp_pool == 0 do return
	assert(commands.timestamp_count < commands.state.timestamp_query_count, "write_timestamp exceeded timestamp_query_count", loc)
	assert(cpu_destination != nil, "write_timestamp requires a non-nil destination", loc)
	flush_barriers(commands, loc)
	commands.timestamp_destinations[commands.timestamp_count] = cpu_destination
	vk.CmdWriteTimestamp2(commands.command_buffer, to_vk_stage(stage), commands.timestamp_pool, commands.timestamp_count)
	commands.timestamp_count += 1
}

bind_pso :: proc(commands: ^Command_Buffer, pso: ^PSO, loc := #caller_location) {
	assert(commands != nil && pso != nil, "bind_pso requires a valid command buffer and PSO", loc)
	vk.CmdBindPipeline(commands.command_buffer, pso.bind_point, pso.pso)
}

set_texture_descriptor_heap :: proc(commands: ^Command_Buffer, heap: ^Texture_Descriptor_Heap, loc := #caller_location) {
	assert(commands != nil && heap != nil && commands.state == heap.state, "set_texture_descriptor_heap requires matching command buffer and heap", loc)
	if commands.bound_texture_heap == heap do return
	commands.bound_texture_heap = heap
	if !commands.state.descriptor_heap {
		bind_descriptor_buffers(commands)
		return
	}
	props := &commands.state.heap_properties
	bind_info := make_heap_bind_info(heap.storage.range.gpu, max(u64(props.imageDescriptorAlignment), u64(props.bufferDescriptorAlignment)), u64(props.minResourceHeapReservedRange), loc)
	vk.CmdBindResourceHeapEXT(commands.command_buffer, &bind_info)
}

set_sampler_descriptor_heap :: proc(commands: ^Command_Buffer, heap: ^Sampler_Descriptor_Heap, loc := #caller_location) {
	assert(commands != nil && heap != nil && commands.state == heap.state, "set_sampler_descriptor_heap requires matching command buffer and heap", loc)
	if commands.bound_sampler_heap == heap do return
	commands.bound_sampler_heap = heap
	if !commands.state.descriptor_heap {
		bind_descriptor_buffers(commands)
		return
	}
	props := &commands.state.heap_properties
	bind_info := make_heap_bind_info(heap.storage.range.gpu, u64(props.samplerDescriptorAlignment), u64(props.minSamplerHeapReservedRange), loc)
	vk.CmdBindSamplerHeapEXT(commands.command_buffer, &bind_info)
}

set_viewport :: proc(commands: ^Command_Buffer, viewport: Viewport, loc := #caller_location) {
	assert(commands != nil, "set_viewport called with a null command buffer", loc)
	vk_vp := vk.Viewport{
		x        = viewport.x,
		y        = viewport.y,
		width    = 1.0 if viewport.width == 0.0 else viewport.width,
		height   = 1.0 if viewport.height == 0.0 else viewport.height,
		minDepth = viewport.min_depth,
		maxDepth = 1.0 if (viewport.min_depth == 0.0 && viewport.max_depth == 0.0) else viewport.max_depth,
	}
	vk.CmdSetViewportWithCount(commands.command_buffer, 1, &vk_vp)
}

set_scissor :: proc(commands: ^Command_Buffer, scissor: Scissor, loc := #caller_location) {
	assert(commands != nil, "set_scissor called with a null command buffer", loc)
	vk_sc := vk.Rect2D{
		offset = {scissor.x, scissor.y},
		extent = {max(scissor.width, 1), max(scissor.height, 1)},
	}
	vk.CmdSetScissorWithCount(commands.command_buffer, 1, &vk_sc)
}

set_depth_stencil :: proc(commands: ^Command_Buffer, state: Depth_Stencil_State, loc := #caller_location) {
	assert(commands != nil, "set_depth_stencil called with a null command buffer", loc)
	cb := commands.command_buffer
	vk.CmdSetDepthTestEnable(cb, b32(state.depth_test))
	if state.depth_test {
		vk.CmdSetDepthWriteEnable(cb, b32(state.depth_write))
		vk.CmdSetDepthCompareOp(cb, to_vk_compare_op(state.depth_compare, .LESS_OR_EQUAL))
	}
	vk.CmdSetStencilTestEnable(cb, b32(state.stencil_test))
	if !state.stencil_test do return
	Face_Pair :: struct { mask: vk.StencilFaceFlags, face: Stencil_Face_State }
	for p in ([2]Face_Pair{{{.FRONT}, state.front}, {{.BACK}, state.back}}) {
		vk.CmdSetStencilOp(cb, p.mask, vk.StencilOp(p.face.fail), vk.StencilOp(p.face.pass), vk.StencilOp(p.face.depth_fail), to_vk_compare_op(p.face.compare, .ALWAYS))
		vk.CmdSetStencilReference(cb, p.mask, u32(p.face.reference))
	}
	vk.CmdSetStencilCompareMask(cb, {.FRONT, .BACK}, u32(state.stencil_read_mask.? or_else 0xff))
	vk.CmdSetStencilWriteMask(cb, {.FRONT, .BACK}, u32(state.stencil_write_mask.? or_else 0xff))
}

begin_render_pass :: proc(commands: ^Command_Buffer, desc: Rendering_Desc, flags: Rendering_Flags = {}, loc := #caller_location) {
	assert(commands != nil && len(desc.colors) <= MAX_COLOR_ATTACHMENTS, "begin_render_pass requires a valid command buffer and <= 8 color attachments", loc)
	flush_barriers(commands, loc)
	area_view := desc.colors[0].render_view if len(desc.colors) > 0 else (desc.depth.render_view if desc.depth.render_view != nil else desc.stencil.render_view)
	assert(area_view != nil, "begin_render_pass requires an attachment to determine the render area", loc)

	color_attachments: [MAX_COLOR_ATTACHMENTS]vk.RenderingAttachmentInfo
	for a, i in desc.colors {
		assert(a.render_view != nil, "begin_render_pass color attachment has nil render_view", loc)
		color_attachments[i] = make_rendering_attachment(a.render_view, a.load, a.store, {color = {float32 = a.clear}}, true)
	}
	depth_attachment   := make_rendering_attachment(desc.depth.render_view, desc.depth.load, desc.depth.store, {depthStencil = {depth = desc.depth.clear}}, false)
	stencil_attachment := make_rendering_attachment(desc.stencil.render_view, desc.stencil.load, desc.stencil.store, {depthStencil = {stencil = u32(desc.stencil.clear)}}, false)

	vk_flags: vk.RenderingFlags
	if .Suspending in flags do vk_flags += {.SUSPENDING}
	if .Resuming in flags   do vk_flags += {.RESUMING}
	rendering_info := vk.RenderingInfo{
		sType                = .RENDERING_INFO,
		flags                = vk_flags,
		renderArea           = {extent = {area_view.width, area_view.height}},
		layerCount           = 1,
		colorAttachmentCount = u32(len(desc.colors)),
		pColorAttachments    = &color_attachments[0] if len(desc.colors) > 0 else nil,
		pDepthAttachment     = &depth_attachment if desc.depth.render_view != nil else nil,
		pStencilAttachment   = &stencil_attachment if desc.stencil.render_view != nil else nil,
	}
	vk.CmdBeginRendering(commands.command_buffer, &rendering_info)

	set_viewport(commands, {width = f32(area_view.width), height = f32(area_view.height), max_depth = 1.0}, loc)
	set_scissor(commands, {width = area_view.width, height = area_view.height}, loc)
	set_depth_stencil(commands, {depth_compare = .Less_Equal, stencil_read_mask = 0xff, stencil_write_mask = 0xff}, loc)
}

end_render_pass :: proc(commands: ^Command_Buffer, loc := #caller_location) {
	assert(commands != nil, "end_render_pass called with a null command buffer", loc)
	flush_barriers(commands, loc)
	vk.CmdEndRendering(commands.command_buffer)
}

// -----------------------------------------------------------------------------
// Draws, Dispatches, Copies & Barriers
// -----------------------------------------------------------------------------

draw :: proc(
	commands: ^Command_Buffer, root: Gpu_Ptr, vertex_count: u32,
	instance_count: u32 = 1, first_vertex: u32 = 0, first_instance: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil, "draw called with a null command buffer", loc)
	emit_root_pointer(commands, root, loc)
	vk.CmdDraw(commands.command_buffer, vertex_count, instance_count, first_vertex, first_instance)
}

@(private = "file")
draw_indexed_raw :: proc(
	commands: ^Command_Buffer, root, indices: Gpu_Ptr, type: Index_Type, index_count: u32,
	instance_count: u32 = 1, first_index: u32 = 0, vertex_offset: i32 = 0, first_instance: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indexed requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	vk.CmdDrawIndexed(commands.command_buffer, index_count, instance_count, first_index, vertex_offset, first_instance)
}

@(private = "file")
draw_indexed_slice :: #force_inline proc(
	commands: ^Command_Buffer, root: Gpu_Ptr, indices: Slice($T),
	instance_count: u32 = 1, first_index: u32 = 0, vertex_offset: i32 = 0, first_instance: u32 = 0,
	loc := #caller_location,
) where T == u16 || T == u32 {
	draw_indexed_raw(commands, root, indices.gpu, .Uint16 when T == u16 else .Uint32, u32(slice_len(indices)), instance_count, first_index, vertex_offset, first_instance, loc)
}

draw_indexed :: proc {
	draw_indexed_raw,
	draw_indexed_slice,
}

@(private = "file")
draw_indirect_impl :: proc(
	commands: ^Command_Buffer, arguments: Gpu_Ptr, draw_count, stride: u32,
	$INDEXED: bool, loc := #caller_location,
) {
	default_stride :: u32(size_of(vk.DrawIndexedIndirectCommand)) when INDEXED else u32(size_of(vk.DrawIndirectCommand))
	actual_stride := default_stride if stride == 0 else stride
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		when INDEXED { vk.CmdDrawIndexedIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset), draw_count, actual_stride) }
		else         { vk.CmdDrawIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset), draw_count, actual_stride) }
		return
	}
	info := vk.DrawIndirect2InfoKHR{
		sType        = .DRAW_INDIRECT_2_INFO_KHR,
		addressRange = {address = vk.DeviceAddress(uintptr(arguments.ptr)), size = vk.DeviceSize(arguments.size), stride = vk.DeviceSize(actual_stride)},
		addressFlags = ADDRESS_FLAGS,
		drawCount    = draw_count,
	}
	when INDEXED { vk.CmdDrawIndexedIndirect2KHR(commands.command_buffer, &info) }
	else         { vk.CmdDrawIndirect2KHR(commands.command_buffer, &info) }
}

@(private = "file")
draw_indirect_count_impl :: proc(
	commands: ^Command_Buffer, arguments, count: Gpu_Ptr, max_draw_count, stride: u32,
	$INDEXED: bool, loc := #caller_location,
) {
	assert(commands.state.caps.draw_indirect_count, "draw_indirect_count requires Device_Caps.draw_indirect_count", loc)
	assert(count.size >= size_of(u32), "draw_indirect_count requires count.size >= 4 bytes", loc)
	default_stride :: u32(size_of(vk.DrawIndexedIndirectCommand)) when INDEXED else u32(size_of(vk.DrawIndirectCommand))
	actual_stride := default_stride if stride == 0 else stride
	if commands.state.buffer_map != nil {
		arg_buf, arg_off := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		cnt_buf, cnt_off := buffer_map_resolve(commands.state.buffer_map, count, loc)
		when INDEXED { vk.CmdDrawIndexedIndirectCount(commands.command_buffer, arg_buf, vk.DeviceSize(arg_off), cnt_buf, vk.DeviceSize(cnt_off), max_draw_count, actual_stride) }
		else         { vk.CmdDrawIndirectCount(commands.command_buffer, arg_buf, vk.DeviceSize(arg_off), cnt_buf, vk.DeviceSize(cnt_off), max_draw_count, actual_stride) }
		return
	}
	info := vk.DrawIndirectCount2InfoKHR{
		sType             = .DRAW_INDIRECT_COUNT_2_INFO_KHR,
		addressRange      = {address = vk.DeviceAddress(uintptr(arguments.ptr)), size = vk.DeviceSize(arguments.size), stride = vk.DeviceSize(actual_stride)},
		addressFlags      = ADDRESS_FLAGS,
		countAddressRange = {address = vk.DeviceAddress(uintptr(count.ptr)), size = vk.DeviceSize(count.size)},
		countAddressFlags = ADDRESS_FLAGS,
		maxDrawCount      = max_draw_count,
	}
	when INDEXED { vk.CmdDrawIndexedIndirectCount2KHR(commands.command_buffer, &info) }
	else         { vk.CmdDrawIndirectCount2KHR(commands.command_buffer, &info) }
}

draw_indirect :: proc(commands: ^Command_Buffer, root, arguments: Gpu_Ptr, draw_count: u32 = 1, stride: u32 = 0, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "draw_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	draw_indirect_impl(commands, arguments, draw_count, stride, false, loc)
}

@(private = "file")
draw_indexed_indirect_raw :: proc(commands: ^Command_Buffer, root, indices: Gpu_Ptr, type: Index_Type, arguments: Gpu_Ptr, draw_count: u32 = 1, stride: u32 = 0, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "draw_indexed_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	draw_indirect_impl(commands, arguments, draw_count, stride, true, loc)
}

@(private = "file")
draw_indexed_indirect_slice :: #force_inline proc(commands: ^Command_Buffer, root: Gpu_Ptr, indices: Slice($T), arguments: Gpu_Ptr, draw_count: u32 = 1, stride: u32 = 0, loc := #caller_location) where T == u16 || T == u32 {
	draw_indexed_indirect_raw(commands, root, indices.gpu, .Uint16 when T == u16 else .Uint32, arguments, draw_count, stride, loc)
}

draw_indexed_indirect :: proc {
	draw_indexed_indirect_raw,
	draw_indexed_indirect_slice,
}

draw_indirect_count :: proc(commands: ^Command_Buffer, root, arguments, count: Gpu_Ptr, max_draw_count: u32, stride: u32 = 0, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "draw_indirect_count requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	draw_indirect_count_impl(commands, arguments, count, max_draw_count, stride, false, loc)
}

@(private = "file")
draw_indexed_indirect_count_raw :: proc(commands: ^Command_Buffer, root, indices: Gpu_Ptr, type: Index_Type, arguments, count: Gpu_Ptr, max_draw_count: u32, stride: u32 = 0, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "draw_indexed_indirect_count requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	draw_indirect_count_impl(commands, arguments, count, max_draw_count, stride, true, loc)
}

@(private = "file")
draw_indexed_indirect_count_slice :: #force_inline proc(commands: ^Command_Buffer, root: Gpu_Ptr, indices: Slice($T), arguments, count: Gpu_Ptr, max_draw_count: u32, stride: u32 = 0, loc := #caller_location) where T == u16 || T == u32 {
	draw_indexed_indirect_count_raw(commands, root, indices.gpu, .Uint16 when T == u16 else .Uint32, arguments, count, max_draw_count, stride, loc)
}

draw_indexed_indirect_count :: proc {
	draw_indexed_indirect_count_raw,
	draw_indexed_indirect_count_slice,
}

dispatch :: proc(commands: ^Command_Buffer, root: Gpu_Ptr, group_count: [3]u32, loc := #caller_location) {
	assert(commands != nil, "dispatch called with a null command buffer", loc)
	emit_root_pointer(commands, root, loc)
	vk.CmdDispatch(commands.command_buffer, group_count.x, group_count.y, group_count.z)
}

dispatch_indirect :: proc(commands: ^Command_Buffer, root, arguments: Gpu_Ptr, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "dispatch_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		vk.CmdDispatchIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset))
		return
	}
	info := vk.DispatchIndirect2InfoKHR{
		sType        = .DISPATCH_INDIRECT_2_INFO_KHR,
		addressRange = {address = vk.DeviceAddress(uintptr(arguments.ptr)), size = vk.DeviceSize(arguments.size)},
		addressFlags = ADDRESS_FLAGS,
	}
	vk.CmdDispatchIndirect2KHR(commands.command_buffer, &info)
}

@(private = "file")
copy_memory_raw :: proc(commands: ^Command_Buffer, source, destination: Gpu_Ptr, byte_count: u64 = 0, loc := #caller_location) {
	assert(commands != nil && commands.state != nil, "copy_memory requires a valid command buffer", loc)
	flush_barriers(commands, loc)
	bytes := source.size if byte_count == 0 else byte_count
	assert(bytes > 0 && bytes <= source.size && bytes <= destination.size, "copy_memory requires 0 < bytes <= min(source.size, destination.size)", loc)
	if commands.state.buffer_map != nil {
		src_buf, src_off := buffer_map_resolve(commands.state.buffer_map, {source.ptr, bytes}, loc)
		dst_buf, dst_off := buffer_map_resolve(commands.state.buffer_map, {destination.ptr, bytes}, loc)
		region := vk.BufferCopy2{sType = .BUFFER_COPY_2, srcOffset = vk.DeviceSize(src_off), dstOffset = vk.DeviceSize(dst_off), size = vk.DeviceSize(bytes)}
		info   := vk.CopyBufferInfo2{sType = .COPY_BUFFER_INFO_2, srcBuffer = src_buf, dstBuffer = dst_buf, regionCount = 1, pRegions = &region}
		vk.CmdCopyBuffer2(commands.command_buffer, &info)
		return
	}
	region := vk.DeviceMemoryCopyKHR{
		sType    = .DEVICE_MEMORY_COPY_KHR,
		srcRange = {address = vk.DeviceAddress(uintptr(source.ptr)), size = vk.DeviceSize(bytes)},
		srcFlags = ADDRESS_FLAGS,
		dstRange = {address = vk.DeviceAddress(uintptr(destination.ptr)), size = vk.DeviceSize(bytes)},
		dstFlags = ADDRESS_FLAGS,
	}
	info := vk.CopyDeviceMemoryInfoKHR{sType = .COPY_DEVICE_MEMORY_INFO_KHR, regionCount = 1, pRegions = &region}
	vk.CmdCopyMemoryKHR(commands.command_buffer, &info)
}

@(private = "file")
copy_memory_ptr :: #force_inline proc(commands: ^Command_Buffer, source, destination: Ptr($T), loc := #caller_location) {
	copy_memory_raw(commands, source.gpu, destination.gpu, u64(size_of(T)), loc)
}

@(private = "file")
copy_memory_slice :: #force_inline proc(commands: ^Command_Buffer, source, destination: Slice($T), loc := #caller_location) {
	copy_memory_raw(commands, source.gpu, destination.gpu, u64(min(slice_len(source), slice_len(destination))) * u64(size_of(T)), loc)
}

copy_memory :: proc {
	copy_memory_raw,
	copy_memory_ptr,
	copy_memory_slice,
}

@(private = "file")
copy_memory_image_impl :: proc(
	commands: ^Command_Buffer, memory: Gpu_Ptr, texture: ^Texture, copy_desc: Texture_Copy_Desc,
	$TO_TEXTURE: bool, loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil && texture != nil, "copy memory/texture requires valid command buffer and texture", loc)
	flush_barriers(commands, loc)
	region := make_texture_copy_region(texture.width, texture.height, texture.depth, texture.layer_count, texture.format, copy_desc, memory, loc)
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, memory, loc)
		buf_region := buffer_texture_copy_region(region, offset)
		when TO_TEXTURE {
			info := vk.CopyBufferToImageInfo2{sType = .COPY_BUFFER_TO_IMAGE_INFO_2, srcBuffer = buffer, dstImage = texture.image, dstImageLayout = .GENERAL, regionCount = 1, pRegions = &buf_region}
			vk.CmdCopyBufferToImage2(commands.command_buffer, &info)
		} else {
			info := vk.CopyImageToBufferInfo2{sType = .COPY_IMAGE_TO_BUFFER_INFO_2, srcImage = texture.image, srcImageLayout = .GENERAL, dstBuffer = buffer, regionCount = 1, pRegions = &buf_region}
			vk.CmdCopyImageToBuffer2(commands.command_buffer, &info)
		}
		return
	}
	info := vk.CopyDeviceMemoryImageInfoKHR{sType = .COPY_DEVICE_MEMORY_IMAGE_INFO_KHR, image = texture.image, regionCount = 1, pRegions = &region}
	when TO_TEXTURE { vk.CmdCopyMemoryToImageKHR(commands.command_buffer, &info) }
	else            { vk.CmdCopyImageToMemoryKHR(commands.command_buffer, &info) }
}

copy_memory_to_texture :: proc(commands: ^Command_Buffer, source: Gpu_Ptr, destination: ^Texture, copy_desc: Texture_Copy_Desc = {}, loc := #caller_location) {
	copy_memory_image_impl(commands, source, destination, copy_desc, true, loc)
}

copy_texture_to_memory :: proc(commands: ^Command_Buffer, source: ^Texture, destination: Gpu_Ptr, copy_desc: Texture_Copy_Desc = {}, loc := #caller_location) {
	copy_memory_image_impl(commands, destination, source, copy_desc, false, loc)
}

copy_texture :: proc(commands: ^Command_Buffer, source, destination: ^Texture, copy_desc: Texture_To_Texture_Copy_Desc = {}, loc := #caller_location) {
	assert(commands != nil && commands.state != nil && source != nil && destination != nil, "copy_texture requires valid command buffer and textures", loc)
	assert(source.state == commands.state && destination.state == commands.state, "copy_texture textures must belong to the command buffer's device", loc)
	flush_barriers(commands, loc)

	src_mip := mip_extent(source.width, source.height, source.depth, copy_desc.src_mip_level)
	dst_mip := mip_extent(destination.width, destination.height, destination.depth, copy_desc.dst_mip_level)
	so, do_ := copy_desc.src_offset, copy_desc.dst_offset
	assert(so.x < src_mip.x && so.y < src_mip.y && so.z < src_mip.z, "copy_texture src_offset out of bounds", loc)
	assert(do_.x < dst_mip.x && do_.y < dst_mip.y && do_.z < dst_mip.z, "copy_texture dst_offset out of bounds", loc)
	assert(copy_desc.src_base_slice < source.layer_count && copy_desc.dst_base_slice < destination.layer_count, "copy_texture slice index out of bounds", loc)

	ext := [3]u32{
		(src_mip.x - so.x) if copy_desc.extent.x == 0 else copy_desc.extent.x,
		(src_mip.y - so.y) if copy_desc.extent.y == 0 else copy_desc.extent.y,
		(src_mip.z - so.z) if copy_desc.extent.z == 0 else copy_desc.extent.z,
	}
	assert(ext.x > 0 && ext.y > 0 && ext.z > 0, "copy_texture extent must be non-zero", loc)
	assert(ext.x <= src_mip.x - so.x && ext.y <= src_mip.y - so.y && ext.z <= src_mip.z - so.z, "copy_texture extent exceeds source mip bounds", loc)
	assert(ext.x <= dst_mip.x - do_.x && ext.y <= dst_mip.y - do_.y && ext.z <= dst_mip.z - do_.z, "copy_texture extent exceeds destination mip bounds", loc)

	rem_slices := min(source.layer_count - copy_desc.src_base_slice, destination.layer_count - copy_desc.dst_base_slice)
	slices := rem_slices if copy_desc.slice_count == 0 else copy_desc.slice_count
	assert(slices > 0 && slices <= rem_slices, "copy_texture slice_count out of bounds", loc)

	region := vk.ImageCopy2{
		sType          = .IMAGE_COPY_2,
		srcSubresource = {aspectMask = copy_texture_aspects(source.format, copy_desc.aspect), mipLevel = copy_desc.src_mip_level, baseArrayLayer = copy_desc.src_base_slice, layerCount = slices},
		srcOffset      = {i32(so.x), i32(so.y), i32(so.z)},
		dstSubresource = {aspectMask = copy_texture_aspects(destination.format, copy_desc.aspect), mipLevel = copy_desc.dst_mip_level, baseArrayLayer = copy_desc.dst_base_slice, layerCount = slices},
		dstOffset      = {i32(do_.x), i32(do_.y), i32(do_.z)},
		extent         = {ext.x, ext.y, ext.z},
	}
	info := vk.CopyImageInfo2{
		sType = .COPY_IMAGE_INFO_2, srcImage = source.image, srcImageLayout = .GENERAL,
		dstImage = destination.image, dstImageLayout = .GENERAL, regionCount = 1, pRegions = &region,
	}
	vk.CmdCopyImage2(commands.command_buffer, &info)
}

barrier :: proc(commands: ^Command_Buffer, before: Stage, before_access: Access, after: Stage, after_access: Access, loc := #caller_location) {
	assert(commands != nil, "barrier called with a null command buffer", loc)
	// Merge consecutive barriers into one VkMemoryBarrier2 to preserve dependency chains without redundant calls.
	p := &commands.pending_barrier
	p.sType          = .MEMORY_BARRIER_2
	p.srcStageMask  += to_vk_stage(before)
	p.srcAccessMask += to_vk_access(before_access, commands.state.descriptor_heap)
	p.dstStageMask  += to_vk_stage(after)
	p.dstAccessMask += to_vk_access(after_access, commands.state.descriptor_heap)
}
