/*
Modèle 2 de `manuel_nogpu.org` (§9.4) porté sur `new_wvk_hlsl` :
Parallélisme Multi-Queue complet (`Queue.Transfer` + `Queue.Compute` + `Queue.Main`) piloté par
3 threads CPU indépendants, avec fallback mono-queue et synchronisation gérés nativement par `wvk`.

Architecture en pipeline à 3 étages (double buffering ping-pong) :
  - Thread Transfer (`gpu.Queue.Transfer`) :
      Met à jour `Sim_Params` dans `staging_params[slot]` (`.Cpu_Visible`) et copie vers
      `gpu_params[slot]` (`.Gpu_Only`), puis signale `copy_sem = f`.
  - Thread Async Compute (`gpu.Queue.Compute`) :
      Attend GPU `copy_sem >= f` (et `compute_sem >= f - 1`), simule 2048 particules depuis
      `particles[prev]` vers `particles[slot]` (`.Gpu_Only`), puis signale `compute_sem = f`.
  - Thread Principal Graphics (`gpu.Queue.Main`) :
      Attend GPU `compute_sem >= f`, rend les 2048 particules depuis `particles[slot]`
      en instancing (`draw_indexed`) pendant que Compute simule déjà la frame suivante,
      puis signale `gfx_sem = f`.

Usage :
  - Mode fenêtré SDL3 :  odin run new_wvk_hlsl/example/mt_multiqueue_pipeline
  - Mode headless CI  :  odin run new_wvk_hlsl/example/mt_multiqueue_pipeline -define:HEADLESS=true
  - Test fallback Main:  odin run new_wvk_hlsl/example/mt_multiqueue_pipeline -define:HEADLESS=true -define:WVK_MINIMAL_PROFILE=true
*/
#+vet !unused-imports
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
HEADLESS_FRAMES :: 8

WIDTH            :: 720
HEIGHT           :: 720
FRAMES_IN_FLIGHT :: 2
PARTICLE_COUNT   :: 2048
GROUP_SIZE       :: 64
GROUP_COUNT      :: (PARTICLE_COUNT + GROUP_SIZE - 1) / GROUP_SIZE

PARTICLES_CS_WORDS :: #load("particles_cs.spv", []u32)
PARTICLES_VS_WORDS :: #load("particles_vs.spv", []u32)
PARTICLES_FS_WORDS :: #load("particles_fs.spv", []u32)

Sim_Params :: struct {
	time:           f32,
	dt:             f32,
	attractor:      [2]f32,
	particle_count: u32,
	_pad:           u32,
}
#assert(size_of(Sim_Params) == 24)

Particle :: struct {
	pos:   [2]f32,
	vel:   [2]f32,
	color: [4]f32,
}
#assert(size_of(Particle) == 32)

Sim_Root :: struct {
	params:        rawptr,
	particles_in:  rawptr,
	particles_out: rawptr,
}
#assert(size_of(Sim_Root) == 24)

Draw_Root :: struct {
	particles:     rawptr,
	particle_size: f32,
	aspect:        f32,
}
#assert(size_of(Draw_Root) == 16)

QUAD_INDICES := [6]u16{0, 1, 2, 2, 3, 0}

Pipeline :: struct {
	device:            ^gpu.Device,
	sim_pso:           ^gpu.PSO,
	draw_pso:          ^gpu.PSO,

	copy_pools:        [FRAMES_IN_FLIGHT]^gpu.Command_Pool,
	compute_pools:     [FRAMES_IN_FLIGHT]^gpu.Command_Pool,
	gfx_pools:         [FRAMES_IN_FLIGHT]^gpu.Command_Pool,

	copy_sem:          ^gpu.Timeline_Semaphore,
	compute_sem:       ^gpu.Timeline_Semaphore,
	gfx_sem:           ^gpu.Timeline_Semaphore,

	staging_params:    [FRAMES_IN_FLIGHT]gpu.Ptr(Sim_Params),
	gpu_params:        [FRAMES_IN_FLIGHT]gpu.Ptr(Sim_Params),
	particles:         [FRAMES_IN_FLIGHT]gpu.Slice(Particle),
	sim_roots:         [FRAMES_IN_FLIGHT]gpu.Ptr(Sim_Root),
	draw_roots:        [FRAMES_IN_FLIGHT]gpu.Ptr(Draw_Root),
	indices:           gpu.Slice(u16),

	// Coordination légère entre les 3 étages CPU (garantit l'ordre de soumission et un arrêt propre).
	stage_mutex:       sync.Mutex,
	stage_cv:          sync.Cond,
	copy_submitted:    u64,
	compute_submitted: u64,
	gfx_submitted:     u64,
	stop:              bool,
}

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

signal_stop :: proc(p: ^Pipeline) {
	sync.mutex_lock(&p.stage_mutex)
	p.stop = true
	sync.cond_broadcast(&p.stage_cv)
	sync.mutex_unlock(&p.stage_mutex)
}

// --- Thread 1 : Queue.Transfer (DMA) — prépare les paramètres CPU et uploade vers .Gpu_Only ---
copy_thread_main :: proc(p: ^Pipeline) {
	f: u64 = 1
	for {
		// Garde au plus 1 frame d'avance sur Graphics pour ne pas dépasser FRAMES_IN_FLIGHT = 2.
		sync.mutex_lock(&p.stage_mutex)
		for !p.stop && f > p.gfx_submitted + 1 {
			sync.cond_wait(&p.stage_cv, &p.stage_mutex)
		}
		if p.stop {
			sync.mutex_unlock(&p.stage_mutex)
			return
		}
		sync.mutex_unlock(&p.stage_mutex)

		slot := f % FRAMES_IN_FLIGHT
		// Attendre que le compute qui lisait `gpu_params[slot]` (frame f-2) ait terminé.
		if f > FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({semaphore = p.compute_sem, value = f - FRAMES_IN_FLIGHT}), "copy wait_timeline") {
				signal_stop(p)
				return
			}
		}

		t := f32(f) * 0.016
		p.staging_params[slot].cpu^ = {
			time           = t,
			dt             = 0.016,
			attractor      = {math.cos(t * 1.1) * 0.45, math.sin(t * 1.7) * 0.45},
			particle_count = PARTICLE_COUNT,
		}

		pool := p.copy_pools[slot]
		if check_err(gpu.reset_command_pool(pool), "copy reset_command_pool") {
			signal_stop(p)
			return
		}
		cmd, cmd_err := gpu.begin_commands(pool)
		if check_err(cmd_err, "copy begin_commands") {
			signal_stop(p)
			return
		}
		gpu.copy_memory(cmd, p.staging_params[slot], p.gpu_params[slot])
		// Pas de gpu.barrier inter-queue : le Timeline_Semaphore assure la visibilité vers Compute !
		if check_err(gpu.end_commands(cmd), "copy end_commands") {
			signal_stop(p)
			return
		}

		if check_err(gpu.submit(p.device, {
			commands   = {cmd},
			completion = {semaphore = p.copy_sem, value = f},
		}, .Transfer), "copy submit") {
			signal_stop(p)
			return
		}

		sync.mutex_lock(&p.stage_mutex)
		p.copy_submitted = f
		sync.cond_broadcast(&p.stage_cv)
		sync.mutex_unlock(&p.stage_mutex)

		f += 1
	}
}

// --- Thread 2 : Queue.Compute — attend GPU `copy_sem == f`, simule les 2048 particules ---
compute_thread_main :: proc(p: ^Pipeline) {
	f: u64 = 1
	for {
		sync.mutex_lock(&p.stage_mutex)
		for p.copy_submitted < f && !p.stop {
			sync.cond_wait(&p.stage_cv, &p.stage_mutex)
		}
		if p.stop && p.copy_submitted < f {
			sync.mutex_unlock(&p.stage_mutex)
			return
		}
		sync.mutex_unlock(&p.stage_mutex)

		slot := f % FRAMES_IN_FLIGHT
		prev := (f - 1) % FRAMES_IN_FLIGHT

		// Attendre que Graphics qui lisait `particles[slot]` (frame f-2) ait terminé.
		if f > FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({semaphore = p.gfx_sem, value = f - FRAMES_IN_FLIGHT}), "compute wait_timeline") {
				signal_stop(p)
				return
			}
		}

		p.sim_roots[slot].cpu^ = {
			params        = p.gpu_params[slot].ptr,
			particles_in  = p.particles[prev].ptr,
			particles_out = p.particles[slot].ptr,
		}

		pool := p.compute_pools[slot]
		if check_err(gpu.reset_command_pool(pool), "compute reset_command_pool") {
			signal_stop(p)
			return
		}
		cmd, cmd_err := gpu.begin_commands(pool)
		if check_err(cmd_err, "compute begin_commands") {
			signal_stop(p)
			return
		}
		gpu.bind_pso(cmd, p.sim_pso)
		gpu.dispatch(cmd, p.sim_roots[slot], {GROUP_COUNT, 1, 1})
		if check_err(gpu.end_commands(cmd), "compute end_commands") {
			signal_stop(p)
			return
		}

		waits_buf: [2]gpu.Timeline_Point
		wait_count := 1
		waits_buf[0] = {semaphore = p.copy_sem, value = f}
		if f > 1 {
			waits_buf[1] = {semaphore = p.compute_sem, value = f - 1}
			wait_count = 2
		}

		if check_err(gpu.submit(p.device, {
			commands   = {cmd},
			waits      = waits_buf[:wait_count],
			completion = {semaphore = p.compute_sem, value = f},
		}, .Compute), "compute submit") {
			signal_stop(p)
			return
		}

		sync.mutex_lock(&p.stage_mutex)
		p.compute_submitted = f
		sync.cond_broadcast(&p.stage_cv)
		sync.mutex_unlock(&p.stage_mutex)

		f += 1
	}
}

init_particles_cpu :: proc(dst: []Particle) {
	for i in 0 ..< len(dst) {
		a := f32(i) * (2.0 * math.PI / f32(len(dst))) * 7.0
		r := 0.15 + 0.65 * (f32(i) / f32(len(dst)))
		dst[i] = {
			pos   = {math.cos(a) * r, math.sin(a) * r},
			vel   = {-math.sin(a) * 0.25, math.cos(a) * 0.25},
			color = {0.2, 0.7, 1.0, 1.0},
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
	present_setup: Maybe(gpu.Present_Setup) = nil
	color_format := gpu.Format.Rgba8_Unorm

	when !HEADLESS {
		if !sdl.Init(sdl.INIT_VIDEO) {
			fmt.eprintfln("SDL_Init failed: %s", sdl.GetError())
			return
		}
		defer sdl.Quit()

		window := sdl.CreateWindow("new_wvk_hlsl — Modèle 2 : Pipeline Multi-Queue (Transfer + Compute + Main)", WIDTH, HEIGHT, sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE)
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

		present_setup = gpu.Present_Setup{
			instance_extensions = instance_extensions,
			create_surface      = create_sdl_surface,
			userdata            = window,
			width               = u32(max(pixel_w, 0)),
			height              = u32(max(pixel_h, 0)),
		}
		color_format = .Bgra8_Srgb
	}

	// 1. Création device : les queues .Compute et .Transfer sont dédiées si disponibles,
	//    sinon repli transparent (avec synchronisation interne) sur .Main.
	device, err := gpu.create_device({
		present          = present_setup,
		swapchain_format = color_format,
	})
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	caps := gpu.get_device_caps(device)
	p: Pipeline
	p.device = device

	fmt.printfln(
		"[mt_multiqueue_pipeline%s] GPU=%s | compute=%s | transfer=%s",
		" HEADLESS" when HEADLESS else "",
		caps.device_name,
		"dedicated" if caps.has_dedicated_compute_queue else "fallback .Main",
		"dedicated" if caps.has_dedicated_transfer_queue else "fallback .Main",
	)

	// 2. Pipelines Compute + Graphics
	sim_pso, sim_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(PARTICLES_CS_WORDS),
		entry_point = "computeMain",
	})
	if check_err(sim_err, "create_compute_pso") do return
	p.sim_pso = sim_pso
	defer gpu.destroy_pso(p.sim_pso)

	draw_pso, draw_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(PARTICLES_VS_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(PARTICLES_FS_WORDS), entry_point = "fragmentMain"},
		color_targets = {{format = color_format}},
		rasterization = {cull = .None},
	})
	if check_err(draw_err, "create_graphics_pso") do return
	p.draw_pso = draw_pso
	defer gpu.destroy_pso(p.draw_pso)

	// 3. Heaps mémoire : staging/roots (.Cpu_Visible) + simulation (.Gpu_Only)
	cpu_heap, ch_err := gpu.create_gpu_heap(device, 256 * 1024, .Cpu_Visible)
	if check_err(ch_err, "create_gpu_heap (cpu)") do return
	defer gpu.destroy_gpu_heap(cpu_heap)
	cpu_alloc := gpu.Bump_Allocator{range = cpu_heap.range}

	gpu_heap, gh_err := gpu.create_gpu_heap(device, 256 * 1024, .Gpu_Only)
	if check_err(gh_err, "create_gpu_heap (gpu)") do return
	defer gpu.destroy_gpu_heap(gpu_heap)
	gpu_alloc := gpu.Bump_Allocator{range = gpu_heap.range}

	idx_alloc, idx_err := gpu.bump_allocate(&cpu_alloc, u16, len(QUAD_INDICES))
	if check_err(idx_err, "bump_allocate (indices)") do return
	copy(idx_alloc.cpu, QUAD_INDICES[:])
	p.indices = idx_alloc

	init_staging, is_err := gpu.bump_allocate(&cpu_alloc, Particle, PARTICLE_COUNT)
	if check_err(is_err, "bump_allocate (init_staging)") do return
	init_particles_cpu(init_staging.cpu)
	when HEADLESS {
		initial_p0 := init_staging.cpu[0].pos
	}

	for s in 0 ..< FRAMES_IN_FLIGHT {
		sp, sp_err := gpu.bump_allocate(&cpu_alloc, Sim_Params)
		if check_err(sp_err, "bump_allocate (staging_params)") do return
		sr, sr_err := gpu.bump_allocate(&cpu_alloc, Sim_Root)
		if check_err(sr_err, "bump_allocate (sim_roots)") do return
		dr, dr_err := gpu.bump_allocate(&cpu_alloc, Draw_Root)
		if check_err(dr_err, "bump_allocate (draw_roots)") do return
		gp, gp_err := gpu.bump_allocate(&gpu_alloc, Sim_Params)
		if check_err(gp_err, "bump_allocate (gpu_params)") do return
		pt, pt_err := gpu.bump_allocate(&gpu_alloc, Particle, PARTICLE_COUNT)
		if check_err(pt_err, "bump_allocate (particles)") do return
		p.staging_params[s] = sp
		p.sim_roots[s] = sr
		p.draw_roots[s] = dr
		p.gpu_params[s] = gp
		p.particles[s] = pt
	}

	// 4. Command pools par (Queue × frame en vol) + 1 Timeline_Semaphore par file
	defer {
		_ = gpu.wait_idle(device)
		gpu.destroy_timeline_semaphore(p.copy_sem)
		gpu.destroy_timeline_semaphore(p.compute_sem)
		gpu.destroy_timeline_semaphore(p.gfx_sem)
		for s in 0 ..< FRAMES_IN_FLIGHT {
			gpu.destroy_command_pool(p.copy_pools[s])
			gpu.destroy_command_pool(p.compute_pools[s])
			gpu.destroy_command_pool(p.gfx_pools[s])
		}
	}
	for s in 0 ..< FRAMES_IN_FLIGHT {
		cp, cp_err := gpu.create_command_pool(device, .Transfer)
		if check_err(cp_err, "create_command_pool (.Transfer)") do return
		cmpp, cmpp_err := gpu.create_command_pool(device, .Compute)
		if check_err(cmpp_err, "create_command_pool (.Compute)") do return
		gp, gp_err := gpu.create_command_pool(device, .Main)
		if check_err(gp_err, "create_command_pool (.Main)") do return
		p.copy_pools[s] = cp
		p.compute_pools[s] = cmpp
		p.gfx_pools[s] = gp
	}
	cs, cs_err := gpu.create_timeline_semaphore(device)
	if check_err(cs_err, "create_timeline_semaphore (copy)") do return
	cmps, cmps_err := gpu.create_timeline_semaphore(device)
	if check_err(cmps_err, "create_timeline_semaphore (compute)") do return
	gs, gs_err := gpu.create_timeline_semaphore(device)
	if check_err(gs_err, "create_timeline_semaphore (gfx)") do return
	p.copy_sem = cs
	p.compute_sem = cmps
	p.gfx_sem = gs

	// Cible offscreen + Readback utilisés uniquement en mode HEADLESS
	when HEADLESS {
		tex_heap: gpu.Texture_Heap
		tex_alloc: gpu.Texture_Allocator
		offscreen_tex: gpu.Placed_Texture
		offscreen_view: ^gpu.Render_View
		readback_heap: gpu.Gpu_Heap
		rb_particles: gpu.Slice(Particle)
		rb_pixels: gpu.Slice([4]u8)

		defer {
			_ = gpu.wait_idle(device)
			gpu.destroy_gpu_heap(readback_heap)
			gpu.destroy_render_view(offscreen_view)
			gpu.texture_free(&tex_alloc, &offscreen_tex)
			gpu.texture_allocator_destroy(&tex_alloc)
			gpu.destroy_texture_heap(tex_heap)
		}

		th, th_err := gpu.create_texture_heap(device, 16 * 1024 * 1024)
		if check_err(th_err, "create_texture_heap") do return
		tex_heap = th
		ta, ta_err := gpu.texture_allocator_init(device, tex_heap, 16)
		if check_err(ta_err, "texture_allocator_init") do return
		tex_alloc = ta
		ot, ot_err := gpu.texture_allocate(&tex_alloc, {
			extent = {WIDTH, HEIGHT, 1},
			format = .Rgba8_Unorm,
			usage  = {.Color_Attachment, .Transfer_Source},
		})
		if check_err(ot_err, "texture_allocate") do return
		offscreen_tex = ot
		ov, ov_err := gpu.create_render_view(offscreen_tex.texture)
		if check_err(ov_err, "create_render_view") do return
		offscreen_view = ov
		rh, rh_err := gpu.create_gpu_heap(device, u64(WIDTH * HEIGHT * 4) + u64(PARTICLE_COUNT * size_of(Particle)) + 4096, .Readback)
		if check_err(rh_err, "create_gpu_heap (readback)") do return
		readback_heap = rh
		rb_alloc := gpu.Bump_Allocator{range = readback_heap.range}
		rbp, rbp_err := gpu.bump_allocate(&rb_alloc, Particle, PARTICLE_COUNT)
		if check_err(rbp_err, "bump_allocate (rb_particles)") do return
		rbpx, rbpx_err := gpu.bump_allocate(&rb_alloc, [4]u8, WIDTH * HEIGHT)
		if check_err(rbpx_err, "bump_allocate (rb_pixels)") do return
		rb_particles = rbp
		rb_pixels = rbpx
	}

	// 5. Upload initial des 2048 particules dans les 2 buffers ping-pong (.Gpu_Only)
	{
		init_sem, init_sem_err := gpu.create_timeline_semaphore(device)
		if check_err(init_sem_err, "create_timeline_semaphore (init)") do return
		defer gpu.destroy_timeline_semaphore(init_sem)

		cmd, cmd_err := gpu.begin_commands(p.copy_pools[0])
		if check_err(cmd_err, "begin_commands (init)") do return
		gpu.copy_memory(cmd, init_staging, p.particles[0])
		gpu.copy_memory(cmd, init_staging, p.particles[1])
		when HEADLESS {
			gpu.initialize_texture(cmd, offscreen_tex.texture)
		}
		if check_err(gpu.end_commands(cmd), "end_commands (init)") do return
		if check_err(gpu.submit(device, {
			commands   = {cmd},
			completion = {semaphore = init_sem, value = 1},
		}, .Transfer), "submit (init)") { return }
		if check_err(gpu.wait_timeline({semaphore = init_sem, value = 1}), "wait_timeline (init)") do return
	}

	// 6. Lancement des 2 threads dédiés (.Transfer + .Compute)
	copy_thread := thread.create_and_start_with_poly_data(&p, copy_thread_main)
	compute_thread := thread.create_and_start_with_poly_data(&p, compute_thread_main)

	// 7. Boucle principale (Thread Graphics / Queue.Main)
	f: u64 = 1
	for {
		when HEADLESS {
			if f > HEADLESS_FRAMES do break
		} else {
			if !pump_window(window, device) do break
		}

		// Attendre que le thread Compute ait soumis la frame `f` (l'attente GPU réelle se fait via compute_sem)
		sync.mutex_lock(&p.stage_mutex)
		for p.compute_submitted < f && !p.stop {
			sync.cond_wait(&p.stage_cv, &p.stage_mutex)
		}
		stopped := p.stop && p.compute_submitted < f
		sync.mutex_unlock(&p.stage_mutex)
		if stopped do break

		slot := f % FRAMES_IN_FLIGHT
		if f > FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({semaphore = p.gfx_sem, value = f - FRAMES_IN_FLIGHT}), "gfx wait_timeline") do break
		}

		pool := p.gfx_pools[slot]
		if check_err(gpu.reset_command_pool(pool), "gfx reset_command_pool") do break
		cmd, cmd_err := gpu.begin_commands(pool)
		if check_err(cmd_err, "gfx begin_commands") do break

		when HEADLESS {
			p.draw_roots[slot].cpu^ = {
				particles     = p.particles[slot].ptr,
				particle_size = 0.014,
				aspect        = f32(WIDTH) / f32(HEIGHT),
			}
			gpu.begin_render_pass(cmd, {
				colors = {{
					render_view = offscreen_view,
					load        = .Clear,
					store       = .Store,
					clear       = {0.03, 0.04, 0.07, 1.0},
				}},
			})
			gpu.bind_pso(cmd, p.draw_pso)
			gpu.draw_indexed(cmd, p.draw_roots[slot], p.indices, PARTICLE_COUNT)
			gpu.end_render_pass(cmd)
			if f == HEADLESS_FRAMES {
				gpu.barrier(cmd, {.Color_Output}, {.Color_Write}, {.Transfer}, {.Transfer_Read})
				gpu.copy_texture_to_memory(cmd, offscreen_tex.texture, rb_pixels)
				gpu.copy_memory(cmd, p.particles[slot], rb_particles)
				gpu.barrier(cmd, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
			}
			if check_err(gpu.end_commands(cmd), "gfx end_commands") do break

			if check_err(gpu.submit(device, {
				commands   = {cmd},
				waits      = {{semaphore = p.compute_sem, value = f}},
				completion = {semaphore = p.gfx_sem, value = f},
			}, .Main), "gfx submit") { break }
		} else {
			frame, acq_err := gpu.acquire(cmd)
			if check_err(acq_err, "acquire") {
				_ = gpu.end_commands(cmd)
				break
			}
			if frame.render_view == nil {
				_ = gpu.end_commands(cmd)
				// Fenêtre minimisée : faire avancer `gfx_sem` sans bloquer Compute Thread.
				if check_err(gpu.submit(device, {
					waits      = {{semaphore = p.compute_sem, value = f}},
					completion = {semaphore = p.gfx_sem, value = f},
				}, .Main), "gfx submit (minimized)") { break }
				time.sleep(16 * time.Millisecond)
			} else {
				aspect := f32(frame.extent.x) / f32(max(frame.extent.y, 1))
				p.draw_roots[slot].cpu^ = {
					particles     = p.particles[slot].ptr,
					particle_size = 0.012,
					aspect        = aspect,
				}
				gpu.begin_render_pass(cmd, {
					colors = {{
						render_view = frame.render_view,
						load        = .Clear,
						store       = .Store,
						clear       = {0.03, 0.04, 0.07, 1.0},
					}},
				})
				gpu.bind_pso(cmd, p.draw_pso)
				gpu.draw_indexed(cmd, p.draw_roots[slot], p.indices, PARTICLE_COUNT)
				gpu.end_render_pass(cmd)
				if check_err(gpu.end_commands(cmd), "gfx end_commands") do break

				if check_err(gpu.submit_and_present(device, {
					commands   = {cmd},
					waits      = {{semaphore = p.compute_sem, value = f}},
					completion = {semaphore = p.gfx_sem, value = f},
				}), "submit_and_present") { break }
			}
		}

		// Signale au thread Transfer qu'il peut lancer la frame `f + 2` en parallèle !
		sync.mutex_lock(&p.stage_mutex)
		p.gfx_submitted = f
		sync.cond_broadcast(&p.stage_cv)
		sync.mutex_unlock(&p.stage_mutex)

		f += 1
	}

	// 8. Arrêt propre sans deadlock des 2 threads workers
	signal_stop(&p)

	thread.join(copy_thread)
	thread.destroy(copy_thread)
	thread.join(compute_thread)
	thread.destroy(compute_thread)

	_ = gpu.wait_idle(device)

	when HEADLESS {
		moved := math.hypot(rb_particles.cpu[0].pos.x - initial_p0.x, rb_particles.cpu[0].pos.y - initial_p0.y)
		assert(moved > 0.01, fmt.tprintf("Particle 0 did not move after %d frames (delta=%f)", HEADLESS_FRAMES, moved))

		lit_pixels := 0
		for px in rb_pixels.cpu {
			if px.r > 25 || px.g > 35 || px.b > 45 {
				lit_pixels += 1
			}
		}
		assert(lit_pixels > 500, fmt.tprintf("Expected visible particles in rendered frame, got only %d lit pixels", lit_pixels))
		fmt.printfln(
			"OK : %d frames pipelined sur 3 threads CPU | particule[0] déplacée de %.4f | %d pixels allumés.",
			HEADLESS_FRAMES,
			moved,
			lit_pixels,
		)
	}
}
