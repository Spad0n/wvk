/*
Modèle 1 de `manuel_nogpu.org` (§9.3) porté sur `new_wvk_hlsl` :
Enregistrement Multithread CPU -> 1 File GPU (Render Pass splitté `{.Suspending}` / `{.Resuming}`).

Quatre threads workers CPU enregistrent en parallèle 256 draws (64 quads rotatifs par quadrant /
par thread) dans un MÊME render pass dynamique :
  - Chaque worker possède son propre `Command_Pool` par frame en vol (`Queue.Main`).
  - Chaque worker réserve lock-free sa tranche de mémoire GPU via `bump_allocate_atomic`, puis
    utilise un `Bump_Allocator` local sans aucune contention.
  - Worker 0 démarre le render pass avec `{.Suspending}` (`load = .Clear`).
  - Workers 1..2 continuent avec `{.Resuming, .Suspending}`.
  - Worker 3 termine le render pass avec `{.Resuming}` (`store = .Store`).
  - Le thread principal soumet `[cmd_acquire, w0, w1, w2, w3]` en UN seul `submit_and_present`.

Usage :
  - Mode fenêtré SDL3 :  odin run new_wvk_hlsl/example/mt_split_render_pass
  - Mode headless CI  :  odin run new_wvk_hlsl/example/mt_split_render_pass -define:HEADLESS=true
  - Test profil mobile:  odin run new_wvk_hlsl/example/mt_split_render_pass -define:HEADLESS=true -define:WVK_MINIMAL_PROFILE=true
*/
package main

import "core:fmt"
import "core:math"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"
import gpu "../.."

HEADLESS        :: #config(HEADLESS, false)
HEADLESS_FRAMES :: 3

WIDTH              :: 720
HEIGHT             :: 720
WORKER_COUNT       :: 4
FRAMES_IN_FLIGHT   :: 2
GRID_DIM           :: 16 // 16x16 = 256 quads (64 par worker = 1 quadrant par thread)
QUADRANT_DIM       :: GRID_DIM / 2
WORKER_CHUNK_BYTES :: 16 * 1024 // Tranche réservée atomiquement par worker / frame
FRAME_HEAP_SIZE    :: 256 * 1024

QUADS_VS_WORDS :: #load("quads_vs.spv", []u32)
QUADS_FS_WORDS :: #load("quads_fs.spv", []u32)

Quad_Root :: struct {
	vertices:  rawptr,
	center:    [2]f32,
	scale_rot: [2]f32, // x = half_size, y = angle_rad
	color:     [4]f32,
}
#assert(size_of(Quad_Root) == 40)

UNIT_QUAD_VERTS := [4][2]f32{
	{-1.0, -1.0},
	{ 1.0, -1.0},
	{ 1.0,  1.0},
	{-1.0,  1.0},
}

UNIT_QUAD_INDICES := [6]u16{0, 1, 2, 2, 3, 0}

// Une couleur bien distincte par thread worker (1 quadrant par thread) :
WORKER_COLORS := [WORKER_COUNT][4]f32{
	{0.18, 0.78, 0.95, 1.0}, // Worker 0 : Haut-Gauche  (Cyan)
	{0.20, 0.86, 0.48, 1.0}, // Worker 1 : Haut-Droite  (Émeraude)
	{0.96, 0.66, 0.16, 1.0}, // Worker 2 : Bas-Gauche   (Ambre)
	{0.92, 0.28, 0.68, 1.0}, // Worker 3 : Bas-Droite   (Magenta)
}

Worker_Job :: struct {
	id:           int,
	pools:        [FRAMES_IN_FLIGHT]^gpu.Command_Pool, // Pools exclusifs à ce worker (Queue.Main)
	frame_slot:   u64,
	shared_alloc: ^gpu.Bump_Allocator,                 // Réservation lock-free via bump_allocate_atomic
	pso:          ^gpu.PSO,
	vertices:     rawptr,
	indices:      gpu.Slice(u16),
	pass_desc:    gpu.Rendering_Desc,
	time_sec:     f32,
	out_cmd:      ^gpu.Command_Buffer,
	out_err:      gpu.Error,
}

Worker_Pool :: struct {
	threads:  [WORKER_COUNT]^thread.Thread,
	jobs:     [WORKER_COUNT]Worker_Job,
	mutex:    sync.Mutex,
	start_cv: sync.Cond,
	wg:       sync.Wait_Group,
	epoch:    u64,
	shutdown: bool,
}

Worker_Thread_Arg :: struct {
	pool: ^Worker_Pool,
	id:   int,
}

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

record_worker_quadrant :: proc(job: ^Worker_Job) -> gpu.Error {
	// 1. Réservation atomique lock-free d'une tranche pour ce worker, puis Bump_Allocator local sans lock.
	chunk := gpu.bump_allocate_atomic(job.shared_alloc, WORKER_CHUNK_BYTES) or_return
	local := gpu.Bump_Allocator{range = chunk}

	pool := job.pools[job.frame_slot]
	gpu.reset_command_pool(pool) or_return
	cmd := gpu.begin_commands(pool) or_return

	// 2. Flags de Render Pass splitté :
	//    Worker 0         : {.Suspending}             (exécute load = .Clear)
	//    Workers 1 .. N-2 : {.Resuming, .Suspending}
	//    Worker N-1       : {.Resuming}               (exécute store = .Store)
	flags: gpu.Rendering_Flags
	if job.id > 0 do flags += {.Resuming}
	if job.id < WORKER_COUNT - 1 do flags += {.Suspending}

	// Chaque worker répète le même Rendering_Desc et re-binde son PSO dans son Command_Buffer.
	gpu.begin_render_pass(cmd, job.pass_desc, flags)
	gpu.bind_pso(cmd, job.pso)

	row_base := (job.id / 2) * QUADRANT_DIM
	col_base := (job.id % 2) * QUADRANT_DIM
	cell_step :: 2.0 / f32(GRID_DIM)
	half_size :: f32(0.048)

	for r in 0 ..< QUADRANT_DIM {
		for c in 0 ..< QUADRANT_DIM {
			row := row_base + r
			col := col_base + c
			cx := -1.0 + (f32(col) + 0.5) * cell_step
			cy := -1.0 + (f32(row) + 0.5) * cell_step
			angle := job.time_sec * 1.4 + f32(row + col) * 0.22

			root, root_err := gpu.bump_allocate(&local, Quad_Root)
			if root_err != nil {
				gpu.end_render_pass(cmd)
				_ = gpu.end_commands(cmd)
				return root_err
			}
			root.cpu^ = {
				vertices  = job.vertices,
				center    = {cx, cy},
				scale_rot = {half_size, angle},
				color     = WORKER_COLORS[job.id],
			}
			gpu.draw_indexed(cmd, root, job.indices)
		}
	}

	gpu.end_render_pass(cmd)
	gpu.end_commands(cmd) or_return
	job.out_cmd = cmd
	return nil
}

worker_thread_main :: proc(arg: Worker_Thread_Arg) {
	wp := arg.pool
	id := arg.id
	last_epoch: u64 = 0

	for {
		sync.mutex_lock(&wp.mutex)
		for wp.epoch == last_epoch && !wp.shutdown {
			sync.cond_wait(&wp.start_cv, &wp.mutex)
		}
		if wp.shutdown {
			sync.mutex_unlock(&wp.mutex)
			return
		}
		last_epoch = wp.epoch
		sync.mutex_unlock(&wp.mutex)

		wp.jobs[id].out_err = record_worker_quadrant(&wp.jobs[id])
		sync.wait_group_done(&wp.wg)
	}
}

worker_pool_start :: proc(
	wp: ^Worker_Pool,
	device: ^gpu.Device,
	pso: ^gpu.PSO,
	vertices: rawptr,
	indices: gpu.Slice(u16),
) -> gpu.Error {
	for id in 0 ..< WORKER_COUNT {
		wp.jobs[id].id = id
		wp.jobs[id].pso = pso
		wp.jobs[id].vertices = vertices
		wp.jobs[id].indices = indices
		for s in 0 ..< FRAMES_IN_FLIGHT {
			wp.jobs[id].pools[s] = gpu.create_command_pool(device, .Main) or_return
		}
		wp.threads[id] = thread.create_and_start_with_poly_data(Worker_Thread_Arg{pool = wp, id = id}, worker_thread_main)
	}
	return nil
}

worker_pool_dispatch :: proc(
	wp: ^Worker_Pool,
	frame_slot: u64,
	shared_alloc: ^gpu.Bump_Allocator,
	pass_desc: gpu.Rendering_Desc,
	time_sec: f32,
) -> gpu.Error {
	for id in 0 ..< WORKER_COUNT {
		wp.jobs[id].frame_slot = frame_slot
		wp.jobs[id].shared_alloc = shared_alloc
		wp.jobs[id].pass_desc = pass_desc
		wp.jobs[id].time_sec = time_sec
		wp.jobs[id].out_cmd = nil
		wp.jobs[id].out_err = nil
	}
	sync.wait_group_add(&wp.wg, WORKER_COUNT)
	sync.mutex_lock(&wp.mutex)
	wp.epoch += 1
	sync.cond_broadcast(&wp.start_cv)
	sync.mutex_unlock(&wp.mutex)
	sync.wait_group_wait(&wp.wg)

	for id in 0 ..< WORKER_COUNT {
		if wp.jobs[id].out_err != nil {
			return wp.jobs[id].out_err
		}
	}
	return nil
}

worker_pool_destroy :: proc(wp: ^Worker_Pool) {
	sync.mutex_lock(&wp.mutex)
	wp.shutdown = true
	sync.cond_broadcast(&wp.start_cv)
	sync.mutex_unlock(&wp.mutex)

	for id in 0 ..< WORKER_COUNT {
		if wp.threads[id] != nil {
			thread.join(wp.threads[id])
			thread.destroy(wp.threads[id])
		}
		for s in 0 ..< FRAMES_IN_FLIGHT {
			gpu.destroy_command_pool(wp.jobs[id].pools[s])
		}
	}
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
			if event.key.key == sdl.K_ESCAPE do return false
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
	when HEADLESS {
		run_headless()
	} else {
		run_windowed()
	}
}

run_windowed :: proc() {
	if !sdl.Init(sdl.INIT_VIDEO) {
		fmt.eprintfln("SDL_Init failed: %s", sdl.GetError())
		return
	}
	defer sdl.Quit()

	window := sdl.CreateWindow("new_wvk_hlsl — Modèle 1 : Render Pass Splitté (4 threads CPU)", WIDTH, HEIGHT, sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE)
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

	device, err := gpu.create_device({
		present = gpu.Present_Setup{
			instance_extensions = instance_extensions,
			create_surface      = create_sdl_surface,
			userdata            = window,
			width               = u32(max(pixel_w, 0)),
			height              = u32(max(pixel_h, 0)),
		},
		swapchain_format = .Bgra8_Srgb,
	})
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	fmt.printfln("[mt_split_render_pass] GPU=%s | workers=%d | 256 draws/frame (64/thread)", caps.device_name, WORKER_COUNT)

	pso, pso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(QUADS_VS_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(QUADS_FS_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Bgra8_Srgb}},
		rasterization = {cull = .None},
	})
	if check_err(pso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(pso)

	static_heap, sh_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
	if check_err(sh_err, "create_gpu_heap (static)") do return
	defer gpu.destroy_gpu_heap(static_heap)
	static_alloc := gpu.Bump_Allocator{range = static_heap.range}

	verts, v_err := gpu.bump_allocate(&static_alloc, [2]f32, len(UNIT_QUAD_VERTS))
	if check_err(v_err, "bump_allocate (verts)") do return
	copy(verts.cpu, UNIT_QUAD_VERTS[:])
	indices, i_err := gpu.bump_allocate(&static_alloc, u16, len(UNIT_QUAD_INDICES))
	if check_err(i_err, "bump_allocate (indices)") do return
	copy(indices.cpu, UNIT_QUAD_INDICES[:])

	frame_heaps: [FRAMES_IN_FLIGHT]gpu.Gpu_Heap
	frame_allocs: [FRAMES_IN_FLIGHT]gpu.Bump_Allocator
	main_pools: [FRAMES_IN_FLIGHT]^gpu.Command_Pool
	defer {
		_ = gpu.wait_idle(device)
		for s in 0 ..< FRAMES_IN_FLIGHT {
			gpu.destroy_command_pool(main_pools[s])
			gpu.destroy_gpu_heap(frame_heaps[s])
		}
	}
	for s in 0 ..< FRAMES_IN_FLIGHT {
		fh, fh_err := gpu.create_gpu_heap(device, FRAME_HEAP_SIZE, .Cpu_Visible)
		if check_err(fh_err, "create_gpu_heap (frame)") do return
		frame_heaps[s] = fh
		frame_allocs[s] = gpu.Bump_Allocator{range = frame_heaps[s].range}
		mp, mp_err := gpu.create_command_pool(device, .Main)
		if check_err(mp_err, "create_command_pool (main)") do return
		main_pools[s] = mp
	}

	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if check_err(tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	wp: Worker_Pool
	defer worker_pool_destroy(&wp)
	if check_err(worker_pool_start(&wp, device, pso, verts.ptr, indices), "worker_pool_start") do return

	start_time := time.now()
	frame_index: u64 = 0

	for pump_window(window, device) {
		slot := frame_index % FRAMES_IN_FLIGHT
		if frame_index >= FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({semaphore = timeline, value = frame_index - FRAMES_IN_FLIGHT + 1}), "wait_timeline") do break
		}

		gpu.bump_reset(&frame_allocs[slot])
		if check_err(gpu.reset_command_pool(main_pools[slot]), "reset_command_pool") do break

		// Le thread principal acquiert la swapchain dans cmd_acquire (aucun draw dedans) :
		// l'épilogue interne de transition PRESENT_SRC_KHR s'exécutera automatiquement APRÈS w3 !
		cmd_acquire, acq_cmd_err := gpu.begin_commands(main_pools[slot])
		if check_err(acq_cmd_err, "begin_commands (acquire)") do break
		frame, acq_err := gpu.acquire(cmd_acquire)
		if check_err(acq_err, "acquire") {
			_ = gpu.end_commands(cmd_acquire)
			break
		}
		if frame.render_view == nil {
			_ = gpu.end_commands(cmd_acquire)
			time.sleep(16 * time.Millisecond)
			continue
		}
		if check_err(gpu.end_commands(cmd_acquire), "end_commands (acquire)") do break

		color_attachments := [1]gpu.Color_Attachment{{
			render_view = frame.render_view,
			load        = .Clear,
			store       = .Store,
			clear       = {0.06, 0.07, 0.10, 1.0},
		}}
		pass_desc := gpu.Rendering_Desc{colors = color_attachments[:]}

		elapsed := f32(time.duration_seconds(time.since(start_time)))
		if check_err(worker_pool_dispatch(&wp, slot, &frame_allocs[slot], pass_desc, elapsed), "worker_pool_dispatch") do break

		batch := [1 + WORKER_COUNT]^gpu.Command_Buffer{
			cmd_acquire,
			wp.jobs[0].out_cmd,
			wp.jobs[1].out_cmd,
			wp.jobs[2].out_cmd,
			wp.jobs[3].out_cmd,
		}
		frame_index += 1
		if check_err(gpu.submit_and_present(device, {
			commands   = batch[:],
			completion = {semaphore = timeline, value = frame_index},
		}), "submit_and_present") { break }
	}

	_ = gpu.wait_idle(device)
}

run_headless :: proc() {
	device, err := gpu.create_device()
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	fmt.printfln("[mt_split_render_pass HEADLESS] GPU=%s | workers=%d | frames=%d", caps.device_name, WORKER_COUNT, HEADLESS_FRAMES)

	pso, pso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(QUADS_VS_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(QUADS_FS_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = .Rgba8_Unorm}},
		rasterization = {cull = .None},
	})
	if check_err(pso_err, "create_graphics_pso") do return
	defer gpu.destroy_pso(pso)

	static_heap, sh_err := gpu.create_gpu_heap(device, 4096, .Cpu_Visible)
	if check_err(sh_err, "create_gpu_heap (static)") do return
	defer gpu.destroy_gpu_heap(static_heap)
	static_alloc := gpu.Bump_Allocator{range = static_heap.range}
	verts, v_err := gpu.bump_allocate(&static_alloc, [2]f32, len(UNIT_QUAD_VERTS))
	if check_err(v_err, "bump_allocate (verts)") do return
	copy(verts.cpu, UNIT_QUAD_VERTS[:])
	indices, i_err := gpu.bump_allocate(&static_alloc, u16, len(UNIT_QUAD_INDICES))
	if check_err(i_err, "bump_allocate (indices)") do return
	copy(indices.cpu, UNIT_QUAD_INDICES[:])

	tex_heap, th_err := gpu.create_texture_heap(device, 16 * 1024 * 1024)
	if check_err(th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)
	tex_alloc, ta_err := gpu.texture_allocator_init(device, tex_heap, 16)
	if check_err(ta_err, "texture_allocator_init") do return
	defer gpu.texture_allocator_destroy(&tex_alloc)

	color_tex, ct_err := gpu.texture_allocate(&tex_alloc, {
		extent = {WIDTH, HEIGHT, 1},
		format = .Rgba8_Unorm,
		usage  = {.Color_Attachment, .Transfer_Source},
	})
	if check_err(ct_err, "texture_allocate") do return
	defer gpu.texture_free(&tex_alloc, &color_tex)
	color_view, cv_err := gpu.create_render_view(color_tex.texture)
	if check_err(cv_err, "create_render_view") do return
	defer gpu.destroy_render_view(color_view)

	readback_heap, rb_err := gpu.create_gpu_heap(device, u64(WIDTH * HEIGHT * 4), .Readback)
	if check_err(rb_err, "create_gpu_heap (readback)") do return
	defer gpu.destroy_gpu_heap(readback_heap)
	rb_pixels := gpu.mem_as_slice(readback_heap.range, [4]u8, WIDTH * HEIGHT)

	frame_heaps: [FRAMES_IN_FLIGHT]gpu.Gpu_Heap
	frame_allocs: [FRAMES_IN_FLIGHT]gpu.Bump_Allocator
	main_pools: [FRAMES_IN_FLIGHT]^gpu.Command_Pool
	defer {
		_ = gpu.wait_idle(device)
		for s in 0 ..< FRAMES_IN_FLIGHT {
			gpu.destroy_command_pool(main_pools[s])
			gpu.destroy_gpu_heap(frame_heaps[s])
		}
	}
	for s in 0 ..< FRAMES_IN_FLIGHT {
		fh, fh_err := gpu.create_gpu_heap(device, FRAME_HEAP_SIZE, .Cpu_Visible)
		if check_err(fh_err, "create_gpu_heap (frame)") do return
		frame_heaps[s] = fh
		frame_allocs[s] = gpu.Bump_Allocator{range = frame_heaps[s].range}
		mp, mp_err := gpu.create_command_pool(device, .Main)
		if check_err(mp_err, "create_command_pool (main)") do return
		main_pools[s] = mp
	}

	timeline, tl_err := gpu.create_timeline_semaphore(device)
	if check_err(tl_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(timeline)

	wp: Worker_Pool
	defer worker_pool_destroy(&wp)
	if check_err(worker_pool_start(&wp, device, pso, verts.ptr, indices), "worker_pool_start") do return

	color_attachments := [1]gpu.Color_Attachment{{
		render_view = color_view,
		load        = .Clear,
		store       = .Store,
		clear       = {0.06, 0.07, 0.10, 1.0},
	}}
	pass_desc := gpu.Rendering_Desc{colors = color_attachments[:]}

	for f: u64 = 1; f <= HEADLESS_FRAMES; f += 1 {
		slot := (f - 1) % FRAMES_IN_FLIGHT
		if f > FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({semaphore = timeline, value = f - FRAMES_IN_FLIGHT}), "wait_timeline") do return
		}

		gpu.bump_reset(&frame_allocs[slot])
		if check_err(gpu.reset_command_pool(main_pools[slot]), "reset_command_pool") do return

		// 4 workers enregistrent leurs 64 draws chacun en parallèle dans le même render pass splitté
		if check_err(worker_pool_dispatch(&wp, slot, &frame_allocs[slot], pass_desc, f32(f) * 0.25), "worker_pool_dispatch") do return

		batch: [dynamic; WORKER_COUNT + 2]^gpu.Command_Buffer
		if f == 1 {
			cmd_init, init_err := gpu.begin_commands(main_pools[slot])
			if check_err(init_err, "begin_commands (init)") do return
			gpu.initialize_texture(cmd_init, color_tex.texture)
			if check_err(gpu.end_commands(cmd_init), "end_commands (init)") do return
			append(&batch, cmd_init)
		}
		for id in 0 ..< WORKER_COUNT {
			append(&batch, wp.jobs[id].out_cmd)
		}
		if f == HEADLESS_FRAMES {
			// Une seule barrière post-pass couvre tous les Command_Buffers des 4 workers !
			cmd_post, post_err := gpu.begin_commands(main_pools[slot])
			if check_err(post_err, "begin_commands (post)") do return
			gpu.barrier(cmd_post, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
			gpu.copy_texture_to_memory(cmd_post, color_tex.texture, rb_pixels)
			gpu.barrier(cmd_post, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
			if check_err(gpu.end_commands(cmd_post), "end_commands (post)") do return
			append(&batch, cmd_post)
		}

		if check_err(gpu.submit(device, {
			commands   = batch[:],
			completion = {semaphore = timeline, value = f},
		}, .Main), "submit") { return }
	}

	if check_err(gpu.wait_timeline({semaphore = timeline, value = HEADLESS_FRAMES}), "wait_timeline (final)") do return

	// Vérification exacte : le centre des tuiles (3,3), (3,11), (11,3), (11,11) se trouve à
	// ((col + 0.5) / GRID_DIM) * WIDTH = (2*col + 1) * WIDTH / (2 * GRID_DIM).
	sample_coords := [WORKER_COUNT][2]int{
		{(2 * 3  + 1) * WIDTH / (2 * GRID_DIM), (2 * 3  + 1) * HEIGHT / (2 * GRID_DIM)}, // Worker 0 (Haut-Gauche)
		{(2 * 11 + 1) * WIDTH / (2 * GRID_DIM), (2 * 3  + 1) * HEIGHT / (2 * GRID_DIM)}, // Worker 1 (Haut-Droite)
		{(2 * 3  + 1) * WIDTH / (2 * GRID_DIM), (2 * 11 + 1) * HEIGHT / (2 * GRID_DIM)}, // Worker 2 (Bas-Gauche)
		{(2 * 11 + 1) * WIDTH / (2 * GRID_DIM), (2 * 11 + 1) * HEIGHT / (2 * GRID_DIM)}, // Worker 3 (Bas-Droite)
	}
	for id in 0 ..< WORKER_COUNT {
		x := sample_coords[id].x
		y := sample_coords[id].y
		px := rb_pixels.cpu[y * WIDTH + x]
		exp := WORKER_COLORS[id]
		er := u8(math.round(exp.r * 255.0))
		eg := u8(math.round(exp.g * 255.0))
		eb := u8(math.round(exp.b * 255.0))
		assert(abs(int(px.r) - int(er)) <= 2 && abs(int(px.g) - int(eg)) <= 2 && abs(int(px.b) - int(eb)) <= 2,
			fmt.tprintf("Worker %d pixel mismatch at (%d,%d): got %v expected (%d,%d,%d)", id, x, y, px, er, eg, eb))
		fmt.printfln("  Worker %d quadrant OK (%d,%d) -> RGBA(%d, %d, %d, %d)", id, x, y, px.r, px.g, px.b, px.a)
	}
	fmt.println("OK : 4 threads CPU + Render Pass splitté validés sans erreur.")
}
