#+vet !unused-imports
package main

import     "core:log"
import     "core:mem"
import     "core:slice"
import sdl "vendor:sdl3"
import vk  "vendor:vulkan"
import gpu "../.."

SCREEN_WIDTH       :: 800
SCREEN_HEIGHT      :: 600
FRAME_SIZE         :: (size_of(Root_Argument) + 15) &~ 15
DATA_HEAP_SIZE     :: FRAME_SIZE * 2 + ((size_of(TRIANGLE_VERTICES) + 15) &~ 15)
TRIANGLE_VERT_SPV  :: #load("triangle_vs.spv", []u32)
TRIANGLE_FRAG_SPV  :: #load("triangle_fs.spv", []u32)

Vertex :: struct {
	position: [3]f32,
	color:    [3]f32,
}
#assert(size_of(Vertex) == 24)

Root_Argument :: struct {
	vertices: rawptr,
}
#assert(size_of(Root_Argument) == 8)

TRIANGLE_VERTICES := [?]Vertex {
	{position = { 0.0, -0.5, 0.0}, color = {1, 0, 0}},
	{position = { 0.5,  0.5, 0.0}, color = {0, 1, 0}},
	{position = {-0.5,  0.5, 0.0}, color = {0, 0, 1}},
}

log_gpu_err :: proc(err: gpu.Error, context_msg: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	log.errorf("%s: %s", context_msg, gpu.format_error(err, buf[:]))
	return true
}

create_sdl_surface :: proc(instance: vk.Instance, userdata: rawptr) -> vk.SurfaceKHR {
	window := cast(^sdl.Window)(userdata)
	surface: vk.SurfaceKHR
	if !sdl.Vulkan_CreateSurface(window, instance, nil, &surface) {
		log.errorf("SDL_Vulkan_CreateSurface failed: %s", sdl.GetError())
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
		context.logger = log.create_console_logger(opt = {.Level, .Terminal_Color})
		defer log.destroy_console_logger(context.logger)

		track: mem.Tracking_Allocator
		mem.tracking_allocator_init(&track, context.allocator)
		context.allocator = mem.tracking_allocator(&track)

		defer {
			if len(track.allocation_map) > 0 {
				log.errorf("=== %v allocations not freed: ===", len(track.allocation_map))
				for _, entry in track.allocation_map {
					log.debugf("%v bytes @ %v", entry.size, entry.location)
				}
			}
			if len(track.bad_free_array) > 0 {
				log.errorf("=== %v incorrect frees: ===", len(track.bad_free_array))
				for entry in track.bad_free_array {
					log.debugf("%p @ %v", entry.memory, entry.location)
				}
			}
			mem.tracking_allocator_destroy(&track)
		}
	}

	if !sdl.Init(sdl.INIT_VIDEO) {
		log.errorf("SDL_Init failed: %s", sdl.GetError())
		return
	}
	defer sdl.Quit()

	window := sdl.CreateWindow("wvk triangle", SCREEN_WIDTH, SCREEN_HEIGHT, sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE)
	if window == nil {
		log.errorf("SDL_CreateWindow failed: %s", sdl.GetError())
		return
	}
	defer sdl.DestroyWindow(window)

	ext_count: u32
	ext_ptr := sdl.Vulkan_GetInstanceExtensions(&ext_count)
	instance_extensions := ext_ptr[:ext_count] if ext_ptr != nil else nil

	device, err := gpu.create_device({
		present = gpu.Present_Setup {
			instance_extensions = instance_extensions,
			create_surface      = create_sdl_surface,
			userdata            = window,
			width               = SCREEN_WIDTH,
			height              = SCREEN_HEIGHT,
		},
		swapchain_format = .Bgra8_Srgb,
	})
	if log_gpu_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	log.infof("Using %s", gpu.get_device_caps(device).device_name)

	triangle_pso, pso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(TRIANGLE_VERT_SPV), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(TRIANGLE_FRAG_SPV), entry_point = "fragmentMain"},
		color_targets = {{format = .Bgra8_Srgb}},
	})
	if log_gpu_err(pso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(triangle_pso)

	data_heap, heap_err := gpu.create_gpu_heap(device, DATA_HEAP_SIZE)
	if log_gpu_err(heap_err, "create_gpu_heap") do return
	defer gpu.destroy_gpu_heap(data_heap)

	data_allocator := gpu.Bump_Allocator{range = data_heap.range}
	frame_ranges: [2]gpu.Mem_Ptr
	for i in 0 ..< 2 {
		r, r_err := gpu.bump_allocate(&data_allocator, FRAME_SIZE)
		if log_gpu_err(r_err, "bump_allocate (frame_range)") do return
		frame_ranges[i] = r
	}
	vertex_allocation, v_err := gpu.bump_allocate(&data_allocator, Vertex, len(TRIANGLE_VERTICES))
	if log_gpu_err(v_err, "bump_allocate (vertices)") do return
	copy(vertex_allocation.cpu, TRIANGLE_VERTICES[:])

	command_pools: [2]^gpu.Command_Pool
	defer {
		gpu.destroy_command_pool(command_pools[1])
		gpu.destroy_command_pool(command_pools[0])
	}
	for i in 0 ..< 2 {
		pool, p_err := gpu.create_command_pool(device, .Main)
		if log_gpu_err(p_err, "create_command_pool") do return
		command_pools[i] = pool
	}

	sem, sem_err := gpu.create_timeline_semaphore(device)
	if log_gpu_err(sem_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(sem)
	latest_completion := gpu.Timeline_Point{semaphore = sem}

	for pump_window(window, device) {
		if latest_completion.value >= 2 {
			if log_gpu_err(gpu.wait_timeline({
				semaphore = latest_completion.semaphore,
				value     = latest_completion.value - 1,
			}), "wait_timeline") { break }
		}

		frame_data := gpu.Bump_Allocator{range = frame_ranges[latest_completion.value % 2]}
		command_pool := command_pools[latest_completion.value % 2]
		if log_gpu_err(gpu.reset_command_pool(command_pool), "reset_command_pool") do break
		commands, cmd_err := gpu.begin_commands(command_pool)
		if log_gpu_err(cmd_err, "begin_commands") do break

		frame, acq_err := gpu.acquire(commands)
		if log_gpu_err(acq_err, "acquire") {
			_ = gpu.end_commands(commands)
			break
		}
		if frame.render_view == nil {
			_ = gpu.end_commands(commands)
			sdl.Delay(16)
			continue
		}

		gpu.begin_render_pass(commands, {
			colors = {{
				render_view = frame.render_view,
				load        = .Clear,
				clear       = {0.2, 0.3, 0.3, 1.0},
			}},
		})
		gpu.bind_pso(commands, triangle_pso)

		root, root_err := gpu.bump_allocate(&frame_data, Root_Argument)
		if log_gpu_err(root_err, "bump_allocate (root)") {
			gpu.end_render_pass(commands)
			_ = gpu.end_commands(commands)
			break
		}
		root.cpu^ = {
			vertices = vertex_allocation.ptr,
		}
		gpu.draw(commands, root, 3)
		gpu.end_render_pass(commands)
		if log_gpu_err(gpu.end_commands(commands), "end_commands") do break

		latest_completion.value += 1
		if log_gpu_err(gpu.submit_and_present(device, {
			commands   = {commands},
			completion = latest_completion,
		}), "submit_and_present") { break }
	}

	_ = gpu.wait_idle(device)
}
