package wvk

import "core:sync"
import vk "vendor:vulkan"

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
	pool.allocator    = allocator
	pool.state        = device
	pool.family_index = q.family_index
	pool.queue_flags  = q.flags
	pool.timestamps   = q.timestamps
	pool_info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT},
		queueFamilyIndex = q.family_index,
	}
	if err := vk_check(vk.CreateCommandPool(device.device, &pool_info, nil, &pool.command_pool), "vkCreateCommandPool", 0, loc); err != nil {
		free(pool, allocator, loc)
		return nil, err
	}
	return pool, nil
}

destroy_command_pool :: proc(pool: ^Command_Pool, loc := #caller_location) {
	if pool == nil do return
	allocator := pool.allocator
	for pool.first != nil {
		commands := pool.first
		assert(commands.swapchain == nil, "an acquired swapchain image must be presented before destroying its command pool", loc)
		pool.first = commands.next
		if commands.timestamp_pool != 0 {
			vk.DestroyQueryPool(pool.state.device, commands.timestamp_pool, nil)
		}
		delete(commands.timestamp_destinations, allocator, loc)
		delete(commands.timestamp_results, allocator, loc)
		free(commands, allocator, loc)
	}
	vk.DestroyCommandPool(pool.state.device, pool.command_pool, nil)
	free(pool, allocator, loc)
}

reset_command_pool :: proc(pool: ^Command_Pool, loc := #caller_location) -> Error {
	assert(pool != nil && pool.state != nil && pool.command_pool != 0, "reset_command_pool requires a valid command pool", loc)
	for commands := pool.first; commands != nil; commands = commands.next {
		assert(commands.swapchain == nil, "an acquired swapchain image must be presented before resetting its command pool", loc)
		commands.submitted = false
		commands.timestamp_count = 0
	}
	vk_check(vk.ResetCommandPool(pool.state.device, pool.command_pool, {}), "vkResetCommandPool", 0, loc) or_return
	pool.next_buffer = pool.first
	return nil
}

read_timestamps :: proc(pool: ^Command_Pool, loc := #caller_location) -> Error {
	assert(pool != nil && pool.state != nil, "read_timestamps requires a valid command pool", loc)
	for commands := pool.first; commands != nil; commands = commands.next {
		if !commands.submitted || commands.timestamp_count == 0 do continue
		vk_check(vk.GetQueryPoolResults(
			pool.state.device,
			commands.timestamp_pool,
			0,
			commands.timestamp_count,
			int(size_of(u64) * commands.timestamp_count),
			raw_data(commands.timestamp_results),
			size_of(u64),
			{._64},
		), "vkGetQueryPoolResults", 0, loc) or_return
		for index: u32 = 0; index < commands.timestamp_count; index += 1 {
			commands.timestamp_destinations[index]^ = commands.timestamp_results[index]
		}
		commands.timestamp_count = 0
	}
	return nil
}

begin_commands :: proc(pool: ^Command_Pool, loc := #caller_location) -> (cmd: ^Command_Buffer, err: Error) {
	assert(pool != nil && pool.state != nil && pool.command_pool != 0, "begin_commands requires a valid command pool", loc)
	reused := pool.next_buffer != nil
	commands := pool.next_buffer
	if reused {
		pool.next_buffer = commands.next
	} else {
		commands = new(Command_Buffer, pool.allocator, loc) or_return
		commands.state = pool.state
		commands.command_pool = pool.command_pool
		commands.family_index = pool.family_index
		commands.queue_flags = pool.queue_flags
		allocate_info := vk.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = pool.command_pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		if err := vk_check(vk.AllocateCommandBuffers(pool.state.device, &allocate_info, &commands.command_buffer), "vkAllocateCommandBuffers", 0, loc); err != nil {
			free(commands, pool.allocator, loc)
			return nil, err
		}
		if pool.timestamps {
			query_info := vk.QueryPoolCreateInfo {
				sType      = .QUERY_POOL_CREATE_INFO,
				queryType  = .TIMESTAMP,
				queryCount = pool.state.timestamp_query_count,
			}
			if err := vk_check(vk.CreateQueryPool(pool.state.device, &query_info, nil, &commands.timestamp_pool), "vkCreateQueryPool", 0, loc); err != nil {
				vk.FreeCommandBuffers(pool.state.device, pool.command_pool, 1, &commands.command_buffer)
				free(commands, pool.allocator, loc)
				return nil, err
			}
			dests, dest_err := make([]^u64, pool.state.timestamp_query_count, pool.allocator, loc)
			if dest_err != nil {
				vk.DestroyQueryPool(pool.state.device, commands.timestamp_pool, nil)
				vk.FreeCommandBuffers(pool.state.device, pool.command_pool, 1, &commands.command_buffer)
				free(commands, pool.allocator, loc)
				return nil, dest_err
			}
			results, res_err := make([]u64, pool.state.timestamp_query_count, pool.allocator, loc)
			if res_err != nil {
				delete(dests, pool.allocator, loc)
				vk.DestroyQueryPool(pool.state.device, commands.timestamp_pool, nil)
				vk.FreeCommandBuffers(pool.state.device, pool.command_pool, 1, &commands.command_buffer)
				free(commands, pool.allocator, loc)
				return nil, res_err
			}
			commands.timestamp_destinations = dests
			commands.timestamp_results = results
		}
		if pool.last != nil {
			pool.last.next = commands
		} else {
			pool.first = commands
		}
		pool.last = commands
	}
	assert(commands.swapchain == nil, "command buffer still holds an unpresented swapchain", loc)
	begin_info := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if err := vk_check(vk.BeginCommandBuffer(commands.command_buffer, &begin_info), "vkBeginCommandBuffer", 0, loc); err != nil {
		if reused {
			pool.next_buffer = commands
		}
		return nil, err
	}
	commands.timestamp_count = 0
	commands.bound_texture_heap = nil
	commands.bound_sampler_heap = nil
	commands.pending_barrier = {}
	commands.acquire_barrier = {}
	commands.submitted = false
	commands.has_epilogue = false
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
			allocate_info := vk.CommandBufferAllocateInfo {
				sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
				commandPool        = commands.command_pool,
				level              = .PRIMARY,
				commandBufferCount = 1,
			}
			vk_check(vk.AllocateCommandBuffers(commands.state.device, &allocate_info, &commands.epilogue), "vkAllocateCommandBuffers (epilogue)", 0, loc) or_return
		}
		begin_info := vk.CommandBufferBeginInfo {
			sType = .COMMAND_BUFFER_BEGIN_INFO,
			flags = {.ONE_TIME_SUBMIT},
		}
		command_buffer = commands.epilogue
		vk_check(vk.BeginCommandBuffer(command_buffer, &begin_info), "vkBeginCommandBuffer (epilogue)", 0, loc) or_return
		commands.has_epilogue = true
		swapchain := commands.swapchain
		assert(swapchain.acquired && swapchain.transition_commands == commands, "swapchain transition commands mismatch", loc)
		barrier_info := [1]vk.ImageMemoryBarrier2{{
			sType               = .IMAGE_MEMORY_BARRIER_2,
			srcStageMask        = {.COLOR_ATTACHMENT_OUTPUT},
			srcAccessMask       = {.COLOR_ATTACHMENT_WRITE},
			dstStageMask        = {},
			dstAccessMask       = {},
			oldLayout           = SWAPCHAIN_RENDER_LAYOUT,
			newLayout           = .PRESENT_SRC_KHR,
			srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
			image               = swapchain.images[swapchain.image_index],
			subresourceRange = {
				aspectMask = {.COLOR},
				levelCount = 1,
				layerCount = 1,
			},
		}}
		record_image_barriers(command_buffer, barrier_info[:], loc)
	}
	return vk_check(vk.EndCommandBuffer(command_buffer), "vkEndCommandBuffer", 0, loc)
}

submit :: proc(
	device: ^Device,
	desc: Submit_Desc,
	queue: Queue = .Main,
	loc := #caller_location,
) -> Error {
	assert(device != nil, "submit called with a null device", loc)
	when ODIN_DEBUG {
		for cmd in desc.commands {
			assert(cmd != nil && cmd.swapchain == nil, "swapchain commands require submit_and_present", loc)
		}
	}
	return submit_commands(device, desc, queue, 0, 0, 0, loc)
}

submit_and_present :: proc(
	device: ^Device,
	desc: Submit_Desc,
	loc := #caller_location,
) -> Error {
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

	fence_info := vk.SwapchainPresentFenceInfoKHR {
		sType          = .SWAPCHAIN_PRESENT_FENCE_INFO_KHR,
		swapchainCount = 1,
		pFences        = &present_context.presented,
	}
	present_mode := swapchain.present_mode
	mode_info := vk.SwapchainPresentModeInfoKHR {
		sType          = .SWAPCHAIN_PRESENT_MODE_INFO_KHR,
		pNext          = &fence_info,
		swapchainCount = 1,
		pPresentModes  = &present_mode,
	}
	present_info := vk.PresentInfoKHR {
		sType              = .PRESENT_INFO_KHR,
		pNext              = &mode_info if device.swapchain_maintenance else nil,
		waitSemaphoreCount = 1,
		pWaitSemaphores    = &rendered_sem,
		swapchainCount     = 1,
		pSwapchains        = &swapchain.handle,
		pImageIndices      = &swapchain.image_index,
	}

	main_q := device_queue(device, .Main)
	sync.mutex_lock(&main_q.mutex)
	result := vk.QueuePresentKHR(main_q.queue, &present_info)
	sync.mutex_unlock(&main_q.mutex)

	present_context.present_pending = true
	present_context.swapchain = swapchain.handle
	swapchain.present_context = nil
	swapchain.acquired = false
	device.acquired_swapchain = nil
	device.next_present_context = (device.next_present_context + 1) % device.present_context_count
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
// Command Recording (Timestamps, Descriptors, Dynamic State, Rendering, Draws, Dispatches, Copies)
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
	reserved_align := max(u64(props.imageDescriptorAlignment), u64(props.bufferDescriptorAlignment))
	bind_info := make_heap_bind_info(heap.storage.range.gpu, reserved_align, u64(props.minResourceHeapReservedRange), loc)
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
	vk_viewport := vk.Viewport {
		x        = viewport.x,
		y        = viewport.y,
		width    = 1.0 if viewport.width == 0.0 else viewport.width,
		height   = 1.0 if viewport.height == 0.0 else viewport.height,
		minDepth = viewport.min_depth,
		maxDepth = 1.0 if (viewport.min_depth == 0.0 && viewport.max_depth == 0.0) else viewport.max_depth,
	}
	vk.CmdSetViewportWithCount(commands.command_buffer, 1, &vk_viewport)
}

set_scissor :: proc(commands: ^Command_Buffer, scissor: Scissor, loc := #caller_location) {
	assert(commands != nil, "set_scissor called with a null command buffer", loc)
	vk_scissor := vk.Rect2D {
		offset = {x = scissor.x, y = scissor.y},
		extent = {
			width  = 1 if scissor.width == 0 else scissor.width,
			height = 1 if scissor.height == 0 else scissor.height,
		},
	}
	vk.CmdSetScissorWithCount(commands.command_buffer, 1, &vk_scissor)
}

set_depth_stencil :: proc(commands: ^Command_Buffer, state: Depth_Stencil_State, loc := #caller_location) {
	assert(commands != nil, "set_depth_stencil called with a null command buffer", loc)

	vk.CmdSetDepthTestEnable(commands.command_buffer, b32(state.depth_test))
	if state.depth_test {
		vk.CmdSetDepthWriteEnable(commands.command_buffer, b32(state.depth_write))
		vk.CmdSetDepthCompareOp(commands.command_buffer, to_vk_compare_op(state.depth_compare, .LESS_OR_EQUAL))
	}
	vk.CmdSetStencilTestEnable(commands.command_buffer, b32(state.stencil_test))
	if !state.stencil_test do return

	vk.CmdSetStencilOp(
		commands.command_buffer,
		{.FRONT},
		vk.StencilOp(state.front.fail),
		vk.StencilOp(state.front.pass),
		vk.StencilOp(state.front.depth_fail),
		to_vk_compare_op(state.front.compare, .ALWAYS),
	)
	vk.CmdSetStencilOp(
		commands.command_buffer,
		{.BACK},
		vk.StencilOp(state.back.fail),
		vk.StencilOp(state.back.pass),
		vk.StencilOp(state.back.depth_fail),
		to_vk_compare_op(state.back.compare, .ALWAYS),
	)
	vk.CmdSetStencilCompareMask(commands.command_buffer, {.FRONT, .BACK}, u32(state.stencil_read_mask.? or_else 0xff))
	vk.CmdSetStencilWriteMask(commands.command_buffer, {.FRONT, .BACK}, u32(state.stencil_write_mask.? or_else 0xff))
	vk.CmdSetStencilReference(commands.command_buffer, {.FRONT}, u32(state.front.reference))
	vk.CmdSetStencilReference(commands.command_buffer, {.BACK}, u32(state.back.reference))
}

begin_render_pass :: proc(
	commands: ^Command_Buffer,
	desc: Rendering_Desc,
	flags: Rendering_Flags = {},
	loc := #caller_location,
) {
	assert(commands != nil && len(desc.colors) <= MAX_COLOR_ATTACHMENTS, "begin_render_pass requires a valid command buffer and <= 8 color attachments", loc)
	flush_barriers(commands, loc)
	area_view: ^Render_View = nil
	if len(desc.colors) > 0 {
		area_view = desc.colors[0].render_view
	} else if desc.depth.render_view != nil {
		area_view = desc.depth.render_view
	} else {
		area_view = desc.stencil.render_view
	}
	assert(area_view != nil, "begin_render_pass requires an attachment to determine the render area", loc)

	color_attachments: [dynamic; MAX_COLOR_ATTACHMENTS]vk.RenderingAttachmentInfo
	for attachment in desc.colors {
		assert(attachment.render_view != nil, "begin_render_pass color attachment has nil render_view", loc)
		append(&color_attachments, vk.RenderingAttachmentInfo{
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = attachment.render_view.view,
			imageLayout = SWAPCHAIN_RENDER_LAYOUT if attachment.render_view.swapchain_view else .GENERAL,
			loadOp      = vk.AttachmentLoadOp(attachment.load),
			storeOp     = vk.AttachmentStoreOp(attachment.store),
			clearValue = {
				color = {
					float32 = attachment.clear,
				},
			},
		})
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = desc.depth.render_view.view if desc.depth.render_view != nil else 0,
		imageLayout = DEPTH_RENDER_LAYOUT if (desc.depth.render_view != nil && desc.depth.render_view.depth_only_attachment) else .GENERAL,
		loadOp      = vk.AttachmentLoadOp(desc.depth.load),
		storeOp     = vk.AttachmentStoreOp(desc.depth.store),
		clearValue = {
			depthStencil = {
				depth = desc.depth.clear,
			},
		},
	}
	stencil_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = desc.stencil.render_view.view if desc.stencil.render_view != nil else 0,
		imageLayout = DEPTH_RENDER_LAYOUT if (desc.stencil.render_view != nil && desc.stencil.render_view.depth_only_attachment) else .GENERAL,
		loadOp      = vk.AttachmentLoadOp(desc.stencil.load),
		storeOp     = vk.AttachmentStoreOp(desc.stencil.store),
		clearValue = {
			depthStencil = {
				stencil = u32(desc.stencil.clear),
			},
		},
	}
	vk_flags: vk.RenderingFlags
	if .Suspending in flags do vk_flags += {.SUSPENDING}
	if .Resuming in flags   do vk_flags += {.RESUMING}
	rendering_info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		flags                = vk_flags,
		renderArea           = {extent = {width = area_view.width, height = area_view.height}},
		layerCount           = 1,
		colorAttachmentCount = u32(len(color_attachments)),
		pColorAttachments    = raw_data(color_attachments[:]) if len(color_attachments) > 0 else nil,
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

draw :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	vertex_count: u32,
	instance_count: u32 = 1,
	first_vertex: u32 = 0,
	first_instance: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil, "draw called with a null command buffer", loc)
	emit_root_pointer(commands, root, loc)
	vk.CmdDraw(commands.command_buffer, vertex_count, instance_count, first_vertex, first_instance)
}

draw_indexed_raw :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Gpu_Ptr,
	type: Index_Type,
	index_count: u32,
	instance_count: u32 = 1,
	first_index: u32 = 0,
	vertex_offset: i32 = 0,
	first_instance: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indexed requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	vk.CmdDrawIndexed(commands.command_buffer, index_count, instance_count, first_index, vertex_offset, first_instance)
}

draw_indexed_slice :: #force_inline proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Slice($T),
	instance_count: u32 = 1,
	first_index: u32 = 0,
	vertex_offset: i32 = 0,
	first_instance: u32 = 0,
	loc := #caller_location,
) {
	#assert(T == u16 || T == u32)
	idx_type: Index_Type = .Uint16 when T == u16 else .Uint32
	draw_indexed_raw(commands, root, indices.gpu, idx_type, u32(slice_len(indices)), instance_count, first_index, vertex_offset, first_instance, loc)
}

draw_indexed :: proc {
	draw_indexed_raw,
	draw_indexed_slice,
}

draw_indirect :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	arguments: Gpu_Ptr,
	draw_count: u32 = 1,
	stride: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	actual_stride := u32(size_of(vk.DrawIndirectCommand)) if stride == 0 else stride
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		vk.CmdDrawIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset), draw_count, actual_stride)
		return
	}
	info := vk.DrawIndirect2InfoKHR {
		sType = .DRAW_INDIRECT_2_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(arguments.ptr)),
			size    = vk.DeviceSize(arguments.size),
			stride  = vk.DeviceSize(actual_stride),
		},
		addressFlags = ADDRESS_FLAGS,
		drawCount    = draw_count,
	}
	vk.CmdDrawIndirect2KHR(commands.command_buffer, &info)
}

draw_indexed_indirect_raw :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Gpu_Ptr,
	type: Index_Type,
	arguments: Gpu_Ptr,
	draw_count: u32 = 1,
	stride: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indexed_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	actual_stride := u32(size_of(vk.DrawIndexedIndirectCommand)) if stride == 0 else stride
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		vk.CmdDrawIndexedIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset), draw_count, actual_stride)
		return
	}
	info := vk.DrawIndirect2InfoKHR {
		sType = .DRAW_INDIRECT_2_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(arguments.ptr)),
			size    = vk.DeviceSize(arguments.size),
			stride  = vk.DeviceSize(actual_stride),
		},
		addressFlags = ADDRESS_FLAGS,
		drawCount    = draw_count,
	}
	vk.CmdDrawIndexedIndirect2KHR(commands.command_buffer, &info)
}

draw_indexed_indirect_slice :: #force_inline proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Slice($T),
	arguments: Gpu_Ptr,
	draw_count: u32 = 1,
	stride: u32 = 0,
	loc := #caller_location,
) {
	#assert(T == u16 || T == u32)
	idx_type: Index_Type = .Uint16 when T == u16 else .Uint32
	draw_indexed_indirect_raw(commands, root, indices.gpu, idx_type, arguments, draw_count, stride, loc)
}

draw_indexed_indirect :: proc {
	draw_indexed_indirect_raw,
	draw_indexed_indirect_slice,
}

draw_indirect_count :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	arguments: Gpu_Ptr,
	count: Gpu_Ptr,
	max_draw_count: u32,
	stride: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indirect_count requires a valid command buffer", loc)
	assert(commands.state.caps.draw_indirect_count, "draw_indirect_count requires Device_Caps.draw_indirect_count", loc)
	assert(count.size >= size_of(u32), "draw_indirect_count requires count.size >= 4 bytes", loc)
	emit_root_pointer(commands, root, loc)
	actual_stride := u32(size_of(vk.DrawIndirectCommand)) if stride == 0 else stride
	if commands.state.buffer_map != nil {
		arg_buffer, arg_offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		cnt_buffer, cnt_offset := buffer_map_resolve(commands.state.buffer_map, count, loc)
		vk.CmdDrawIndirectCount(commands.command_buffer, arg_buffer, vk.DeviceSize(arg_offset), cnt_buffer, vk.DeviceSize(cnt_offset), max_draw_count, actual_stride)
		return
	}
	info := vk.DrawIndirectCount2InfoKHR {
		sType = .DRAW_INDIRECT_COUNT_2_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(arguments.ptr)),
			size    = vk.DeviceSize(arguments.size),
			stride  = vk.DeviceSize(actual_stride),
		},
		addressFlags = ADDRESS_FLAGS,
		countAddressRange = {
			address = vk.DeviceAddress(uintptr(count.ptr)),
			size    = vk.DeviceSize(count.size),
		},
		countAddressFlags = ADDRESS_FLAGS,
		maxDrawCount      = max_draw_count,
	}
	vk.CmdDrawIndirectCount2KHR(commands.command_buffer, &info)
}

draw_indexed_indirect_count_raw :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Gpu_Ptr,
	type: Index_Type,
	arguments: Gpu_Ptr,
	count: Gpu_Ptr,
	max_draw_count: u32,
	stride: u32 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "draw_indexed_indirect_count requires a valid command buffer", loc)
	assert(commands.state.caps.draw_indirect_count, "draw_indexed_indirect_count requires Device_Caps.draw_indirect_count", loc)
	assert(count.size >= size_of(u32), "draw_indexed_indirect_count requires count.size >= 4 bytes", loc)
	emit_root_pointer(commands, root, loc)
	bind_indices(commands, indices, type, loc)
	actual_stride := u32(size_of(vk.DrawIndexedIndirectCommand)) if stride == 0 else stride
	if commands.state.buffer_map != nil {
		arg_buffer, arg_offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		cnt_buffer, cnt_offset := buffer_map_resolve(commands.state.buffer_map, count, loc)
		vk.CmdDrawIndexedIndirectCount(commands.command_buffer, arg_buffer, vk.DeviceSize(arg_offset), cnt_buffer, vk.DeviceSize(cnt_offset), max_draw_count, actual_stride)
		return
	}
	info := vk.DrawIndirectCount2InfoKHR {
		sType = .DRAW_INDIRECT_COUNT_2_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(arguments.ptr)),
			size    = vk.DeviceSize(arguments.size),
			stride  = vk.DeviceSize(actual_stride),
		},
		addressFlags = ADDRESS_FLAGS,
		countAddressRange = {
			address = vk.DeviceAddress(uintptr(count.ptr)),
			size    = vk.DeviceSize(count.size),
		},
		countAddressFlags = ADDRESS_FLAGS,
		maxDrawCount      = max_draw_count,
	}
	vk.CmdDrawIndexedIndirectCount2KHR(commands.command_buffer, &info)
}

draw_indexed_indirect_count_slice :: #force_inline proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	indices: Slice($T),
	arguments: Gpu_Ptr,
	count: Gpu_Ptr,
	max_draw_count: u32,
	stride: u32 = 0,
	loc := #caller_location,
) {
	#assert(T == u16 || T == u32)
	idx_type: Index_Type = .Uint16 when T == u16 else .Uint32
	draw_indexed_indirect_count_raw(commands, root, indices.gpu, idx_type, arguments, count, max_draw_count, stride, loc)
}

draw_indexed_indirect_count :: proc {
	draw_indexed_indirect_count_raw,
	draw_indexed_indirect_count_slice,
}

dispatch :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	group_count: [3]u32,
	loc := #caller_location,
) {
	assert(commands != nil, "dispatch called with a null command buffer", loc)
	emit_root_pointer(commands, root, loc)
	vk.CmdDispatch(commands.command_buffer, group_count.x, group_count.y, group_count.z)
}

dispatch_indirect :: proc(
	commands: ^Command_Buffer,
	root: Gpu_Ptr,
	arguments: Gpu_Ptr,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "dispatch_indirect requires a valid command buffer", loc)
	emit_root_pointer(commands, root, loc)
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, arguments, loc)
		vk.CmdDispatchIndirect(commands.command_buffer, buffer, vk.DeviceSize(offset))
		return
	}
	info := vk.DispatchIndirect2InfoKHR {
		sType = .DISPATCH_INDIRECT_2_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(arguments.ptr)),
			size    = vk.DeviceSize(arguments.size),
		},
		addressFlags = ADDRESS_FLAGS,
	}
	vk.CmdDispatchIndirect2KHR(commands.command_buffer, &info)
}

copy_memory_raw :: proc(
	commands: ^Command_Buffer,
	source: Gpu_Ptr,
	destination: Gpu_Ptr,
	byte_count: u64 = 0,
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil, "copy_memory requires a valid command buffer", loc)
	flush_barriers(commands, loc)
	bytes := source.size if byte_count == 0 else byte_count
	assert(bytes > 0 && bytes <= source.size && bytes <= destination.size, "copy_memory requires 0 < bytes <= min(source.size, destination.size)", loc)
	if commands.state.buffer_map != nil {
		src_range := Gpu_Ptr{ptr = source.ptr, size = bytes}
		dst_range := Gpu_Ptr{ptr = destination.ptr, size = bytes}
		source_buffer, source_offset := buffer_map_resolve(commands.state.buffer_map, src_range, loc)
		destination_buffer, destination_offset := buffer_map_resolve(commands.state.buffer_map, dst_range, loc)
		region := vk.BufferCopy2 {
			sType     = .BUFFER_COPY_2,
			srcOffset = vk.DeviceSize(source_offset),
			dstOffset = vk.DeviceSize(destination_offset),
			size      = vk.DeviceSize(bytes),
		}
		info := vk.CopyBufferInfo2 {
			sType       = .COPY_BUFFER_INFO_2,
			srcBuffer   = source_buffer,
			dstBuffer   = destination_buffer,
			regionCount = 1,
			pRegions    = &region,
		}
		vk.CmdCopyBuffer2(commands.command_buffer, &info)
		return
	}
	region := vk.DeviceMemoryCopyKHR {
		sType = .DEVICE_MEMORY_COPY_KHR,
		srcRange = {
			address = vk.DeviceAddress(uintptr(source.ptr)),
			size    = vk.DeviceSize(bytes),
		},
		srcFlags = ADDRESS_FLAGS,
		dstRange = {
			address = vk.DeviceAddress(uintptr(destination.ptr)),
			size    = vk.DeviceSize(bytes),
		},
		dstFlags = ADDRESS_FLAGS,
	}
	info := vk.CopyDeviceMemoryInfoKHR {
		sType       = .COPY_DEVICE_MEMORY_INFO_KHR,
		regionCount = 1,
		pRegions    = &region,
	}
	vk.CmdCopyMemoryKHR(commands.command_buffer, &info)
}

copy_memory_ptr :: #force_inline proc(
	commands: ^Command_Buffer,
	source: Ptr($T),
	destination: Ptr(T),
	loc := #caller_location,
) {
	copy_memory_raw(commands, source.gpu, destination.gpu, u64(size_of(T)), loc)
}

copy_memory_slice :: #force_inline proc(
	commands: ^Command_Buffer,
	source: Slice($T),
	destination: Slice(T),
	loc := #caller_location,
) {
	count := min(slice_len(source), slice_len(destination))
	copy_memory_raw(commands, source.gpu, destination.gpu, u64(count) * u64(size_of(T)), loc)
}

copy_memory :: proc {
	copy_memory_raw,
	copy_memory_ptr,
	copy_memory_slice,
}

copy_memory_to_texture :: proc(
	commands: ^Command_Buffer,
	source: Gpu_Ptr,
	destination: ^Texture,
	copy_desc: Texture_Copy_Desc = {},
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil && destination != nil, "copy_memory_to_texture requires valid command buffer and texture", loc)
	flush_barriers(commands, loc)
	region := make_texture_copy_region(destination, copy_desc, source, loc)
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, source, loc)
		buffer_region := buffer_texture_copy_region(region, offset)
		info := vk.CopyBufferToImageInfo2 {
			sType          = .COPY_BUFFER_TO_IMAGE_INFO_2,
			srcBuffer      = buffer,
			dstImage       = destination.image,
			dstImageLayout = .GENERAL,
			regionCount    = 1,
			pRegions       = &buffer_region,
		}
		vk.CmdCopyBufferToImage2(commands.command_buffer, &info)
		return
	}
	info := vk.CopyDeviceMemoryImageInfoKHR {
		sType       = .COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
		image       = destination.image,
		regionCount = 1,
		pRegions    = &region,
	}
	vk.CmdCopyMemoryToImageKHR(commands.command_buffer, &info)
}

copy_texture_to_memory :: proc(
	commands: ^Command_Buffer,
	source: ^Texture,
	destination: Gpu_Ptr,
	copy_desc: Texture_Copy_Desc = {},
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil && source != nil, "copy_texture_to_memory requires valid command buffer and texture", loc)
	flush_barriers(commands, loc)
	region := make_texture_copy_region(source, copy_desc, destination, loc)
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, destination, loc)
		buffer_region := buffer_texture_copy_region(region, offset)
		info := vk.CopyImageToBufferInfo2 {
			sType          = .COPY_IMAGE_TO_BUFFER_INFO_2,
			srcImage       = source.image,
			srcImageLayout = .GENERAL,
			dstBuffer      = buffer,
			regionCount    = 1,
			pRegions       = &buffer_region,
		}
		vk.CmdCopyImageToBuffer2(commands.command_buffer, &info)
		return
	}
	info := vk.CopyDeviceMemoryImageInfoKHR {
		sType       = .COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
		image       = source.image,
		regionCount = 1,
		pRegions    = &region,
	}
	vk.CmdCopyImageToMemoryKHR(commands.command_buffer, &info)
}

copy_texture :: proc(
	commands: ^Command_Buffer,
	source: ^Texture,
	destination: ^Texture,
	copy_desc: Texture_To_Texture_Copy_Desc = {},
	loc := #caller_location,
) {
	assert(commands != nil && commands.state != nil && source != nil && destination != nil, "copy_texture requires valid command buffer and textures", loc)
	assert(source.state == commands.state && destination.state == commands.state, "copy_texture textures must belong to the command buffer's device", loc)
	flush_barriers(commands, loc)

	src_mip_w := max(source.width >> copy_desc.src_mip_level, 1)
	src_mip_h := max(source.height >> copy_desc.src_mip_level, 1)
	src_mip_d := max(source.depth >> copy_desc.src_mip_level, 1)
	dst_mip_w := max(destination.width >> copy_desc.dst_mip_level, 1)
	dst_mip_h := max(destination.height >> copy_desc.dst_mip_level, 1)
	dst_mip_d := max(destination.depth >> copy_desc.dst_mip_level, 1)

	assert(copy_desc.src_offset.x < src_mip_w && copy_desc.src_offset.y < src_mip_h && copy_desc.src_offset.z < src_mip_d, "copy_texture src_offset out of bounds", loc)
	assert(copy_desc.dst_offset.x < dst_mip_w && copy_desc.dst_offset.y < dst_mip_h && copy_desc.dst_offset.z < dst_mip_d, "copy_texture dst_offset out of bounds", loc)
	assert(copy_desc.src_base_slice < source.layer_count && copy_desc.dst_base_slice < destination.layer_count, "copy_texture slice index out of bounds", loc)

	extent := vk.Extent3D {
		width  = (src_mip_w - copy_desc.src_offset.x) if copy_desc.extent.x == 0 else copy_desc.extent.x,
		height = (src_mip_h - copy_desc.src_offset.y) if copy_desc.extent.y == 0 else copy_desc.extent.y,
		depth  = (src_mip_d - copy_desc.src_offset.z) if copy_desc.extent.z == 0 else copy_desc.extent.z,
	}
	assert(extent.width > 0 && extent.height > 0 && extent.depth > 0, "copy_texture extent must be non-zero", loc)
	assert(
		extent.width <= src_mip_w - copy_desc.src_offset.x &&
		extent.height <= src_mip_h - copy_desc.src_offset.y &&
		extent.depth <= src_mip_d - copy_desc.src_offset.z,
		"copy_texture extent exceeds source mip bounds",
		loc,
	)
	assert(
		extent.width <= dst_mip_w - copy_desc.dst_offset.x &&
		extent.height <= dst_mip_h - copy_desc.dst_offset.y &&
		extent.depth <= dst_mip_d - copy_desc.dst_offset.z,
		"copy_texture extent exceeds destination mip bounds",
		loc,
	)

	remaining_slices := min(source.layer_count - copy_desc.src_base_slice, destination.layer_count - copy_desc.dst_base_slice)
	slices := remaining_slices if copy_desc.slice_count == 0 else copy_desc.slice_count
	assert(slices > 0 && slices <= remaining_slices, "copy_texture slice_count out of bounds", loc)

	region := vk.ImageCopy2 {
		sType = .IMAGE_COPY_2,
		srcSubresource = {
			aspectMask     = copy_texture_aspects(source.format, copy_desc.aspect),
			mipLevel       = copy_desc.src_mip_level,
			baseArrayLayer = copy_desc.src_base_slice,
			layerCount     = slices,
		},
		srcOffset = {
			x = i32(copy_desc.src_offset.x),
			y = i32(copy_desc.src_offset.y),
			z = i32(copy_desc.src_offset.z),
		},
		dstSubresource = {
			aspectMask     = copy_texture_aspects(destination.format, copy_desc.aspect),
			mipLevel       = copy_desc.dst_mip_level,
			baseArrayLayer = copy_desc.dst_base_slice,
			layerCount     = slices,
		},
		dstOffset = {
			x = i32(copy_desc.dst_offset.x),
			y = i32(copy_desc.dst_offset.y),
			z = i32(copy_desc.dst_offset.z),
		},
		extent = extent,
	}
	info := vk.CopyImageInfo2 {
		sType          = .COPY_IMAGE_INFO_2,
		srcImage       = source.image,
		srcImageLayout = .GENERAL,
		dstImage       = destination.image,
		dstImageLayout = .GENERAL,
		regionCount    = 1,
		pRegions       = &region,
	}
	vk.CmdCopyImage2(commands.command_buffer, &info)
}

barrier :: proc(
	commands: ^Command_Buffer,
	before: Stage,
	before_access: Access,
	after: Stage,
	after_access: Access,
	loc := #caller_location,
) {
	assert(commands != nil, "barrier called with a null command buffer", loc)
	// Merge consecutive barriers into one VkMemoryBarrier2 to preserve dependency chains without redundant calls.
	pending := &commands.pending_barrier
	pending.sType          = .MEMORY_BARRIER_2
	pending.srcStageMask  += to_vk_stage(before)
	pending.srcAccessMask += to_vk_access(before_access, commands.state.descriptor_heap)
	pending.dstStageMask  += to_vk_stage(after)
	pending.dstAccessMask += to_vk_access(after_access, commands.state.descriptor_heap)
}
