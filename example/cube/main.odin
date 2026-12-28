package main

import "core:fmt"
import "core:math"
import "core:math/linalg"
import "core:mem"
import "core:slice"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"
import gpu "../.."

WIDTH               :: 500
HEIGHT              :: 500
TEXTURE_WIDTH       :: 256
TEXTURE_HEIGHT      :: 256
TEXTURE_BYTE_COUNT  :: TEXTURE_WIDTH * TEXTURE_HEIGHT * 4
DATA_HEAP_SIZE      :: 1024 * 1024
TEXTURE_HEAP_SIZE   :: 256 * 1024 * 1024
RADIANS_PER_FRAME   :: 4.0 * math.PI / 180.0

Mat4 :: matrix[4, 4]f32

Cube_Vertex :: struct {
	position: [4]f32,
	uv:       [2]f32,
}

Cube_Root_Arguments :: struct {
	vertices:                rawptr,
	root_alignment_padding0: [2]u32,
	transform:               Mat4,
}

#assert(size_of(Cube_Vertex) == 24)
#assert(size_of(Cube_Root_Arguments) == 80)

CUBE_SPV_VERT_WORDS :: #load("cube_vs.spv", []u32)
CUBE_SPV_FRAG_WORDS :: #load("cube_fs.spv", []u32)
LOGO_RGBA8          :: #load("lunarg_logo_256x256.rgba8")

CUBE_VERTICES := [24]Cube_Vertex{
	{position = {-1.0, -1.0, -1.0, 1.0}, uv = {0.0, 1.0}},
	{position = {-1.0, -1.0,  1.0, 1.0}, uv = {1.0, 1.0}},
	{position = {-1.0,  1.0,  1.0, 1.0}, uv = {1.0, 0.0}},
	{position = {-1.0,  1.0, -1.0, 1.0}, uv = {0.0, 0.0}},

	{position = {-1.0, -1.0, -1.0, 1.0}, uv = {1.0, 1.0}},
	{position = {-1.0,  1.0, -1.0, 1.0}, uv = {1.0, 0.0}},
	{position = { 1.0,  1.0, -1.0, 1.0}, uv = {0.0, 0.0}},
	{position = { 1.0, -1.0, -1.0, 1.0}, uv = {0.0, 1.0}},

	{position = {-1.0, -1.0, -1.0, 1.0}, uv = {1.0, 0.0}},
	{position = { 1.0, -1.0, -1.0, 1.0}, uv = {1.0, 1.0}},
	{position = { 1.0, -1.0,  1.0, 1.0}, uv = {0.0, 1.0}},
	{position = {-1.0, -1.0,  1.0, 1.0}, uv = {0.0, 0.0}},

	{position = {-1.0,  1.0, -1.0, 1.0}, uv = {1.0, 0.0}},
	{position = {-1.0,  1.0,  1.0, 1.0}, uv = {0.0, 0.0}},
	{position = { 1.0,  1.0,  1.0, 1.0}, uv = {0.0, 1.0}},
	{position = { 1.0,  1.0, -1.0, 1.0}, uv = {1.0, 1.0}},

	{position = { 1.0,  1.0, -1.0, 1.0}, uv = {1.0, 0.0}},
	{position = { 1.0,  1.0,  1.0, 1.0}, uv = {0.0, 0.0}},
	{position = { 1.0, -1.0,  1.0, 1.0}, uv = {0.0, 1.0}},
	{position = { 1.0, -1.0, -1.0, 1.0}, uv = {1.0, 1.0}},

	{position = {-1.0, -1.0,  1.0, 1.0}, uv = {0.0, 1.0}},
	{position = { 1.0, -1.0,  1.0, 1.0}, uv = {1.0, 1.0}},
	{position = { 1.0,  1.0,  1.0, 1.0}, uv = {1.0, 0.0}},
	{position = {-1.0,  1.0,  1.0, 1.0}, uv = {0.0, 0.0}},
}

CUBE_INDICES := [36]u16{
	0,  1,  2,  2,  3,  0,
	4,  5,  6,  6,  7,  4,
	8,  9,  10, 10, 11, 8,
	12, 13, 14, 14, 15, 12,
	16, 17, 18, 18, 19, 16,
	20, 21, 22, 22, 23, 20,
}

look_at_rh :: proc(eye, target, up: [3]f32) -> Mat4 {
	f := linalg.normalize(target - eye)
	s := linalg.normalize(linalg.cross(f, up))
	u := linalg.cross(s, f)
	return Mat4{
		 s.x,  s.y,  s.z, -linalg.dot(s, eye),
		 u.x,  u.y,  u.z, -linalg.dot(u, eye),
		-f.x, -f.y, -f.z,  linalg.dot(f, eye),
		 0.0,  0.0,  0.0,  1.0,
	}
}

perspective_rh_zo :: proc(fovy, aspect, near, far: f32) -> Mat4 {
	tan_half := math.tan(fovy * 0.5)
	m: Mat4
	m[0, 0] = 1.0 / (aspect * tan_half)
	m[1, 1] = 1.0 / tan_half
	m[2, 2] = far / (near - far)
	m[2, 3] = -(far * near) / (far - near)
	m[3, 2] = -1.0
	return m
}

rotation_y :: proc(angle: f32) -> Mat4 {
	c := math.cos(angle)
	s := math.sin(angle)
	return Mat4{
		 c,   0.0, s,   0.0,
		 0.0, 1.0, 0.0, 0.0,
		-s,   0.0, c,   0.0,
		 0.0, 0.0, 0.0, 1.0,
	}
}

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

create_sdl_surface :: proc(instance: vk.Instance, userdata: rawptr) -> vk.SurfaceKHR {
	window := (^sdl.Window)(userdata)
	surface: vk.SurfaceKHR
	if !sdl.Vulkan_CreateSurface(window, instance, nil, &surface) {
		fmt.eprintfln("SDL_Vulkan_CreateSurface failed: %s", sdl.GetError())
		return 0
	}
	return surface
}

pump_window :: proc(window: ^sdl.Window, device: ^gpu.Device) -> bool {
	event: sdl.Event
	for sdl.PollEvent(&event) {
		#partial switch event.type {
		case .QUIT:
			return false
		case .KEY_DOWN:
			if event.key.key == sdl.K_ESCAPE {
				return false
			}
		case .WINDOW_PIXEL_SIZE_CHANGED:
			gpu.set_drawable_extent(device, u32(max(event.window.data1, 0)), u32(max(event.window.data2, 0)))
		case .WINDOW_MINIMIZED:
			gpu.set_drawable_extent(device, 0, 0)
		case .WINDOW_RESTORED:
			w, h: i32
			if sdl.GetWindowSizeInPixels(window, &w, &h) {
				gpu.set_drawable_extent(device, u32(max(w, 0)), u32(max(h, 0)))
			}
		}
	}
	return true
}

main :: proc() {
	when ODIN_DEBUG {
		track: mem.Tracking_Allocator
		mem.tracking_allocator_init(&track, context.allocator)
		context.allocator = mem.tracking_allocator(&track)

		defer {
			if len(track.allocation_map) > 0 {
				fmt.eprintfln("=== %v allocations not freed: ===", len(track.allocation_map))
                for _, entry in track.allocation_map {
                    fmt.eprintfln("%v bytes @ %v", entry.size, entry.location)
                }
			}
            if len(track.bad_free_array) > 0 {
                fmt.eprintfln("=== %v incorrect frees: ===", len(track.bad_free_array))
                for entry in track.bad_free_array {
                    fmt.eprintfln("%p @ %v", entry.memory, entry.location)
                }
            }
            mem.tracking_allocator_destroy(&track)
		}
	}
	assert(len(LOGO_RGBA8) == TEXTURE_BYTE_COUNT)

	if !sdl.Init(sdl.INIT_VIDEO) {
		fmt.eprintfln("SDL_Init failed: %s", sdl.GetError())
		return
	}
	defer sdl.Quit()

	window := sdl.CreateWindow("wvk spinning textured cube", WIDTH, HEIGHT, sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE)
	if window == nil {
		fmt.eprintfln("SDL_CreateWindow failed: %s", sdl.GetError())
		return
	}
	defer sdl.DestroyWindow(window)

	ext_count: u32
	ext_ptr := sdl.Vulkan_GetInstanceExtensions(&ext_count)
	instance_extensions := ext_ptr[:ext_count] if ext_ptr != nil else nil

	pixel_w, pixel_h: i32 = WIDTH, HEIGHT
	sdl.GetWindowSizeInPixels(window, &pixel_w, &pixel_h)

	device, dev_err := gpu.create_device({
		present = gpu.Present_Setup{
			instance_extensions = instance_extensions,
			create_surface      = create_sdl_surface,
			userdata            = window,
			width               = u32(max(pixel_w, 0)),
			height              = u32(max(pixel_h, 0)),
		},
		swapchain_format = .Bgra8_Srgb,
	})
	if check_err(dev_err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	fmt.printfln("Using %s (unified_layouts=%v, swapchain_maint=%v, compute=%v, transfer=%v, present_modes=%v)",
		caps.device_name, caps.unified_image_layouts, caps.has_swapchain_maintenance,
		caps.has_dedicated_compute_queue, caps.has_dedicated_transfer_queue, gpu.get_supported_present_modes(device))

	cube_pso, pso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(CUBE_SPV_VERT_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(CUBE_SPV_FRAG_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Bgra8_Srgb}},
		depth_format  = .D32_Float,
		rasterization = {cull = .Clockwise},
	})
	if check_err(pso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(cube_pso)

	data_heap, dh_err := gpu.create_gpu_heap(device, DATA_HEAP_SIZE)
	if check_err(dh_err, "create_gpu_heap (data)") do return
	defer gpu.destroy_gpu_heap(data_heap)

	data_allocator := gpu.Bump_Allocator{range = data_heap.range}
	frame_ranges: [2]gpu.Mem_Ptr
	for i in 0 ..< 2 {
		r, r_err := gpu.bump_allocate(&data_allocator, 4096)
		if check_err(r_err, "bump_allocate (frame_range)") do return
		frame_ranges[i] = r
	}
	vertex_allocation, v_err := gpu.bump_allocate(&data_allocator, Cube_Vertex, len(CUBE_VERTICES))
	if check_err(v_err, "bump_allocate (vertices)") do return
	index_allocation, i_err := gpu.bump_allocate(&data_allocator, u16, len(CUBE_INDICES))
	if check_err(i_err, "bump_allocate (indices)") do return
	copy(vertex_allocation.cpu, CUBE_VERTICES[:])
	copy(index_allocation.cpu, CUBE_INDICES[:])

	texture_descriptor_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 1)
	if check_err(tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(texture_descriptor_heap)

	sampler_descriptor_heap, sdh_err := gpu.create_sampler_descriptor_heap(device, 1)
	if check_err(sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(sampler_descriptor_heap)

	texture_heap, th_err := gpu.create_texture_heap(device, TEXTURE_HEAP_SIZE)
	if check_err(th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(texture_heap)

	sem, sem_err := gpu.create_timeline_semaphore(device)
	if check_err(sem_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(sem)
	latest_completion := gpu.Timeline_Point{semaphore = sem}

	command_pools: [2]^gpu.Command_Pool
	defer {
		gpu.destroy_command_pool(command_pools[1])
		gpu.destroy_command_pool(command_pools[0])
	}
	for i in 0 ..< 2 {
		pool, p_err := gpu.create_command_pool(device, .Main)
		if check_err(p_err, "create_command_pool") do return
		command_pools[i] = pool
	}

	// Create and upload the 256x256 logo texture.
	logo_desc := gpu.Texture_Desc{
		extent = {TEXTURE_WIDTH, TEXTURE_HEIGHT, 1},
		format = .Rgba8_Srgb,
		usage  = {.Sampled, .Transfer_Destination},
	}
	logo_size_align, sa_err := gpu.get_texture_size_align(device, logo_desc)
	if check_err(sa_err, "get_texture_size_align") do return
	texture, tex_err := gpu.create_texture(device, logo_desc, texture_heap, 0)
	if check_err(tex_err, "create_texture (logo)") do return
	defer gpu.destroy_texture(texture)

	depth_heap_offset := ((logo_size_align.size + caps.texture_heap_alignment - 1) / caps.texture_heap_alignment) * caps.texture_heap_alignment

	upload_heap, uh_err := gpu.create_gpu_heap(device, TEXTURE_BYTE_COUNT, .Cpu_Visible)
	if check_err(uh_err, "create_gpu_heap (upload)") do return
	mem.copy(upload_heap.range.cpu, raw_data(LOGO_RGBA8), TEXTURE_BYTE_COUNT)

	texture_commands, tc_err := gpu.begin_commands(command_pools[0])
	if check_err(tc_err, "begin_commands (upload)") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	gpu.initialize_texture(texture_commands, texture)
	gpu.copy_memory_to_texture(texture_commands, upload_heap.range, texture)
	gpu.barrier(texture_commands, {.Transfer}, {.Transfer_Write}, {.All_Commands}, {.Shader_Read})
	if check_err(gpu.write_texture_descriptor(texture_descriptor_heap, 0, texture, .Sampled), "write_texture_descriptor") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	if check_err(gpu.write_sampler_descriptor(sampler_descriptor_heap, 0, {
		min_filter = .Nearest,
		mag_filter = .Nearest,
		address_u  = .Clamp_To_Edge,
		address_v  = .Clamp_To_Edge,
	}), "write_sampler_descriptor") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	if check_err(gpu.end_commands(texture_commands), "end_commands (upload)") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	latest_completion.value += 1
	if check_err(gpu.submit(device, {commands = {texture_commands}, completion = latest_completion}, .Main), "submit (upload)") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	if check_err(gpu.wait_timeline(latest_completion), "wait_timeline (upload)") {
		gpu.destroy_gpu_heap(upload_heap)
		return
	}
	gpu.destroy_gpu_heap(upload_heap)

	depth_texture: ^gpu.Texture
	depth_render_view: ^gpu.Render_View
	defer {
		gpu.destroy_render_view(depth_render_view)
		gpu.destroy_texture(depth_texture)
	}

	depth_extent: [2]u32
	frame_index: u64 = 0
	view := look_at_rh({0.0, 3.0, 5.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0})

	for pump_window(window, device) {
		if latest_completion.value >= 2 {
			if check_err(gpu.wait_timeline({
				semaphore = latest_completion.semaphore,
				value     = latest_completion.value - 1,
			}), "wait_timeline") { break }
		}

		frame_data := gpu.Bump_Allocator{range = frame_ranges[latest_completion.value % 2]}
		command_pool := command_pools[latest_completion.value % 2]
		if check_err(gpu.reset_command_pool(command_pool), "reset_command_pool") do break
		commands, cmd_err := gpu.begin_commands(command_pool)
		if check_err(cmd_err, "begin_commands") do break

		frame, acq_err := gpu.acquire(commands)
		if check_err(acq_err, "acquire") {
			_ = gpu.end_commands(commands)
			break
		}
		if frame.render_view == nil {
			_ = gpu.end_commands(commands)
			sdl.Delay(16)
			continue
		}

		// Window resize?
		if frame.extent.x != depth_extent.x || frame.extent.y != depth_extent.y {
			if depth_texture != nil {
				if check_err(gpu.wait_timeline(latest_completion), "wait_timeline (resize)") {
					_ = gpu.end_commands(commands)
					break
				}
			}
			gpu.destroy_render_view(depth_render_view)
			gpu.destroy_texture(depth_texture)
			depth_render_view = nil
			depth_texture = nil

			depth_desc := gpu.Texture_Desc{
				extent = {frame.extent.x, frame.extent.y, 1},
				format = .D32_Float,
				usage  = {.Depth_Stencil_Attachment},
			}
			dt, dt_err := gpu.create_texture(device, depth_desc, texture_heap, depth_heap_offset)
			if check_err(dt_err, "create_texture (depth)") {
				_ = gpu.end_commands(commands)
				break
			}
			depth_texture = dt
			gpu.initialize_texture(commands, depth_texture)
			dv, dv_err := gpu.create_render_view(depth_texture)
			if check_err(dv_err, "create_render_view (depth)") {
				_ = gpu.end_commands(commands)
				break
			}
			depth_render_view = dv
			depth_extent = frame.extent
		}

		// Render
		gpu.set_texture_descriptor_heap(commands, texture_descriptor_heap)
		gpu.set_sampler_descriptor_heap(commands, sampler_descriptor_heap)

		gpu.barrier(
			commands,
			{.Depth_Stencil_Tests}, {.Depth_Stencil_Write},
			{.Depth_Stencil_Tests}, {.Depth_Stencil_Write},
		)

		gpu.begin_render_pass(commands, {
			colors = {{
				render_view = frame.render_view,
				load        = .Clear,
				clear       = {0.2, 0.2, 0.2, 0.2},
			}},
			depth = {
				render_view = depth_render_view,
				load        = .Clear,
				store       = .Discard,
				clear       = 1.0,
			},
		})

		gpu.set_depth_stencil(commands, {depth_test = true, depth_write = true})
		gpu.bind_pso(commands, cube_pso)

		projection := perspective_rh_zo(45.0 * math.PI / 180.0, f32(frame.extent.x) / f32(frame.extent.y), 0.1, 100.0)
		projection[1, 1] = -projection[1, 1]

		root, root_err := gpu.bump_allocate(&frame_data, Cube_Root_Arguments)
		if check_err(root_err, "bump_allocate (root)") {
			gpu.end_render_pass(commands)
			_ = gpu.end_commands(commands)
			break
		}
		root.cpu^ = {
			vertices  = vertex_allocation.ptr,
			transform = projection * view * rotation_y(RADIANS_PER_FRAME * f32(frame_index)),
		}
		frame_index += 1

		gpu.draw_indexed(commands, root, index_allocation)

		gpu.end_render_pass(commands)
		if check_err(gpu.end_commands(commands), "end_commands") do break

		latest_completion.value += 1
		if check_err(gpu.submit_and_present(device, {
			commands   = {commands},
			completion = latest_completion,
		}), "submit_and_present") { break }
	}

	_ = gpu.wait_idle(device)
}
