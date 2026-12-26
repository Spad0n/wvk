package main

import "core:fmt"
import "core:math"
import la "core:math/linalg"
import "core:mem"
import "core:slice"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"

import gpu "../.."
import wimgui "../sdl3"
import imgui "../../odin-imgui"

Mat4 :: matrix[4, 4]f32

WINDOW_WIDTH     :: 1280
WINDOW_HEIGHT    :: 720
FRAMES_IN_FLIGHT :: 2

CUBE_VS_WORDS :: #load("cube_vs.spv", []u32)
CUBE_FS_WORDS :: #load("cube_fs.spv", []u32)

Cube_Vertex :: struct {
	pos:    [3]f32,
	normal: [3]f32,
	uv:     [2]f32,
}
#assert(size_of(Cube_Vertex) == 32)

Cube_Root_Args :: struct {
	vertices:  rawptr,
	tex_index: u32,
	smp_index: u32,
	mvp:       Mat4,
	model:     Mat4,
	color:     [4]f32,
	sun_dir:   [3]f32,
	tex_mix:   f32,
}
#assert(size_of(Cube_Root_Args) == 176)

CUBE_VERTICES := [24]Cube_Vertex{
	// +Z front
	{{-0.5, -0.5,  0.5}, { 0,  0,  1}, {0, 1}},
	{{ 0.5, -0.5,  0.5}, { 0,  0,  1}, {1, 1}},
	{{ 0.5,  0.5,  0.5}, { 0,  0,  1}, {1, 0}},
	{{-0.5,  0.5,  0.5}, { 0,  0,  1}, {0, 0}},
	// -Z back
	{{ 0.5, -0.5, -0.5}, { 0,  0, -1}, {0, 1}},
	{{-0.5, -0.5, -0.5}, { 0,  0, -1}, {1, 1}},
	{{-0.5,  0.5, -0.5}, { 0,  0, -1}, {1, 0}},
	{{ 0.5,  0.5, -0.5}, { 0,  0, -1}, {0, 0}},
	// +X right
	{{ 0.5, -0.5,  0.5}, { 1,  0,  0}, {0, 1}},
	{{ 0.5, -0.5, -0.5}, { 1,  0,  0}, {1, 1}},
	{{ 0.5,  0.5, -0.5}, { 1,  0,  0}, {1, 0}},
	{{ 0.5,  0.5,  0.5}, { 1,  0,  0}, {0, 0}},
	// -X left
	{{-0.5, -0.5, -0.5}, {-1,  0,  0}, {0, 1}},
	{{-0.5, -0.5,  0.5}, {-1,  0,  0}, {1, 1}},
	{{-0.5,  0.5,  0.5}, {-1,  0,  0}, {1, 0}},
	{{-0.5,  0.5, -0.5}, {-1,  0,  0}, {0, 0}},
	// +Y top
	{{-0.5,  0.5,  0.5}, { 0,  1,  0}, {0, 1}},
	{{ 0.5,  0.5,  0.5}, { 0,  1,  0}, {1, 1}},
	{{ 0.5,  0.5, -0.5}, { 0,  1,  0}, {1, 0}},
	{{-0.5,  0.5, -0.5}, { 0,  1,  0}, {0, 0}},
	// -Y bottom
	{{-0.5, -0.5, -0.5}, { 0, -1,  0}, {0, 1}},
	{{ 0.5, -0.5, -0.5}, { 0, -1,  0}, {1, 1}},
	{{ 0.5, -0.5,  0.5}, { 0, -1,  0}, {1, 0}},
	{{-0.5, -0.5,  0.5}, { 0, -1,  0}, {0, 0}},
}

CUBE_INDICES := [36]u16{
	 0,  1,  2,  0,  2,  3,
	 4,  5,  6,  4,  6,  7,
	 8,  9, 10,  8, 10, 11,
	12, 13, 14, 12, 14, 15,
	16, 17, 18, 16, 18, 19,
	20, 21, 22, 20, 22, 23,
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

perspective_rh_zo :: proc(fovy_rad, aspect, near, far: f32) -> Mat4 {
	tan_half := math.tan(fovy_rad * 0.5)
	m: Mat4
	m[0, 0] = 1.0 / (aspect * tan_half)
	m[1, 1] = -1.0 / tan_half // Vulkan clip-space Y-down
	m[2, 2] = far / (near - far)
	m[3, 2] = -1.0
	m[2, 3] = -(far * near) / (far - near)
	return m
}

look_at_rh :: proc(eye, target, up: [3]f32) -> Mat4 {
	f := la.normalize(target - eye)
	s := la.normalize(la.cross(f, up))
	u := la.cross(s, f)
	m := Mat4(1)
	m[0, 0] =  s.x; m[0, 1] =  s.y; m[0, 2] =  s.z; m[0, 3] = -la.dot(s, eye)
	m[1, 0] =  u.x; m[1, 1] =  u.y; m[1, 2] =  u.z; m[1, 3] = -la.dot(u, eye)
	m[2, 0] = -f.x; m[2, 1] = -f.y; m[2, 2] = -f.z; m[2, 3] =  la.dot(f, eye)
	return m
}

// Generates a 128x128 colorful procedural checkerboard (RGBA8 sRGB).
fill_checker_pixels :: proc(pixels: []u8, width, height: u32) {
	for y in u32(0) ..< height {
		for x in u32(0) ..< width {
			tile_x := x / 16
			tile_y := y / 16
			odd := ((tile_x + tile_y) & 1) == 1
			u := f32(x) / f32(width)
			v := f32(y) / f32(height)

			r, g, b: u8
			if odd {
				r = u8(clamp(45.0 + u * 165.0, 0.0, 255.0))
				g = u8(clamp(120.0 + v * 115.0, 0.0, 255.0))
				b = u8(clamp(235.0 - u * 90.0, 0.0, 255.0))
			} else {
				r = 238
				g = 242
				b = 248
			}
			// Accent border lines
			if x % 16 == 0 || y % 16 == 0 {
				r = u8(u16(r) * 3 / 4)
				g = u8(u16(g) * 3 / 4)
				b = u8(u16(b) * 3 / 4)
			}
			idx := (y * width + x) * 4
			pixels[idx + 0] = r
			pixels[idx + 1] = g
			pixels[idx + 2] = b
			pixels[idx + 3] = 255
		}
	}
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

	if !sdl.Init(sdl.INIT_VIDEO) {
		fmt.eprintfln("SDL_Init failed: %s", sdl.GetError())
		return
	}
	defer sdl.Quit()

	window := sdl.CreateWindow(
		"wvk_imgui - Exemple autonome (Cube 3D + Dear ImGui)",
		WINDOW_WIDTH,
		WINDOW_HEIGHT,
		sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE,
	)
	if window == nil {
		fmt.eprintfln("SDL_CreateWindow failed: %s", sdl.GetError())
		return
	}
	defer sdl.DestroyWindow(window)

	ext_count: u32
	ext_ptr := sdl.Vulkan_GetInstanceExtensions(&ext_count)
	if ext_ptr == nil || ext_count == 0 {
		fmt.eprintfln("SDL_Vulkan_GetInstanceExtensions failed: %s", sdl.GetError())
		return
	}
	px_w, px_h: i32
	_ = sdl.GetWindowSizeInPixels(window, &px_w, &px_h)

	device, dev_err := gpu.create_device({
		present = gpu.Present_Setup{
			instance_extensions = slice.from_ptr(ext_ptr, int(ext_count)),
			create_surface      = create_sdl_surface,
			userdata            = window,
			width               = u32(max(px_w, 1)),
			height              = u32(max(px_h, 1)),
		},
		swapchain_format = .Bgra8_Srgb,
		present_mode     = .Fifo,
	})
	if check_err(dev_err, "create_device") do return
	defer gpu.destroy_device(device)

	// Pipeline 3D du cube
	color_target := [1]gpu.Color_Target_Desc{{format = .Bgra8_Srgb}}
	cube_pso, pso_err := gpu.create_graphics_pso(device, {
		vertex        = {code = slice.to_bytes(CUBE_VS_WORDS), entry_point = "vertexMain"},
		fragment      = {code = slice.to_bytes(CUBE_FS_WORDS), entry_point = "fragmentMain"},
		color_targets = color_target[:],
		depth_format  = .D32_Float,
		rasterization = {cull = .Clockwise},
	})
	if check_err(pso_err, "create_graphics_pso (cube)") do return
	defer gpu.destroy_pso(cube_pso)

	// Descripteurs du cube (independants de ceux de wvk_imgui)
	tex_desc_heap, tdh_err := gpu.create_texture_descriptor_heap(device, 8, 1)
	if check_err(tdh_err, "create_texture_descriptor_heap") do return
	defer gpu.destroy_texture_descriptor_heap(tex_desc_heap)

	smp_desc_heap, sdh_err := gpu.create_sampler_descriptor_heap(device, 2)
	if check_err(sdh_err, "create_sampler_descriptor_heap") do return
	defer gpu.destroy_sampler_descriptor_heap(smp_desc_heap)

	if check_err(gpu.write_sampler_descriptor(smp_desc_heap, 0, {
		min_filter = .Linear,
		mag_filter = .Linear,
		mip_filter = .Linear,
		address_u  = .Repeat,
		address_v  = .Repeat,
		address_w  = .Repeat,
	}), "write_sampler_descriptor") {
		return
	}

	// Heaps GPU (geometrie + staging + textures)
	data_heap, dh_err := gpu.create_gpu_heap(device, 2 * 1024 * 1024, .Cpu_Visible)
	if check_err(dh_err, "create_gpu_heap") do return
	defer gpu.destroy_gpu_heap(data_heap)

	data_bump := gpu.Bump_Allocator{range = data_heap.range}
	vtx_slice, v_err := gpu.bump_allocate(&data_bump, Cube_Vertex, len(CUBE_VERTICES))
	if check_err(v_err, "bump_allocate (cube vertices)") do return
	copy(vtx_slice.cpu, CUBE_VERTICES[:])

	idx_slice, i_err := gpu.bump_allocate(&data_bump, u16, len(CUBE_INDICES))
	if check_err(i_err, "bump_allocate (cube indices)") do return
	copy(idx_slice.cpu, CUBE_INDICES[:])

	frame_roots: [FRAMES_IN_FLIGHT]gpu.Ptr(Cube_Root_Args)
	for i in 0 ..< FRAMES_IN_FLIGHT {
		r_ptr, r_err := gpu.bump_allocate(&data_bump, Cube_Root_Args)
		if check_err(r_err, "bump_allocate (cube root)") do return
		frame_roots[i] = r_ptr
	}

	// Texture procedurale 128x128 partagee entre le cube 3D ET imgui.Image()
	CHECKER_SIZE :: u32(128)
	checker_staging, cs_err := gpu.bump_allocate(&data_bump, u8, CHECKER_SIZE * CHECKER_SIZE * 4)
	if check_err(cs_err, "bump_allocate (checker staging)") do return
	fill_checker_pixels(checker_staging.cpu, CHECKER_SIZE, CHECKER_SIZE)

	tex_heap, th_err := gpu.create_texture_heap(device, 32 * 1024 * 1024)
	if check_err(th_err, "create_texture_heap") do return
	defer gpu.destroy_texture_heap(tex_heap)

	tex_alloc, ta_err := gpu.texture_allocator_init(device, tex_heap, 16)
	if check_err(ta_err, "texture_allocator_init") do return
	defer gpu.texture_allocator_destroy(&tex_alloc)

	checker_tex, ct_err := gpu.texture_allocate(&tex_alloc, {
		type        = .Two_D,
		extent      = {CHECKER_SIZE, CHECKER_SIZE, 1},
		mip_levels  = 1,
		layer_count = 1,
		format      = .Rgba8_Srgb,
		usage       = {.Sampled, .Transfer_Destination},
	})
	if check_err(ct_err, "texture_allocate (checker)") do return
	defer gpu.texture_free(&tex_alloc, &checker_tex)

	if check_err(gpu.write_texture_descriptor(tex_desc_heap, 0, checker_tex.texture, .Sampled), "write_texture_descriptor (checker)") {
		return
	}

	// Command pools & Timeline semaphore
	sem, sem_err := gpu.create_timeline_semaphore(device, 0)
	if check_err(sem_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(sem)
	timeline := gpu.Timeline_Point{semaphore = sem, value = 0}

	pools: [FRAMES_IN_FLIGHT]^gpu.Command_Pool
	for i in 0 ..< FRAMES_IN_FLIGHT {
		p, p_err := gpu.create_command_pool(device, .Main)
		if check_err(p_err, "create_command_pool") do return
		pools[i] = p
	}
	defer {
		_ = gpu.wait_idle(device)
		for p in pools do gpu.destroy_command_pool(p)
	}

	// Upload initial de la texture damier
	{
		upload_cmd, uc_err := gpu.begin_commands(pools[0])
		if check_err(uc_err, "begin_commands (upload)") do return
		gpu.initialize_texture(upload_cmd, checker_tex.texture)
		gpu.copy_memory_to_texture(upload_cmd, checker_staging.gpu, checker_tex.texture)
		gpu.barrier(upload_cmd, {.Transfer}, {.Transfer_Write}, {.Fragment}, {.Shader_Read})
		if check_err(gpu.end_commands(upload_cmd), "end_commands (upload)") do return
		timeline.value += 1
		if check_err(gpu.submit(device, {commands = {upload_cmd}, completion = timeline}), "submit (upload)") do return
		if check_err(gpu.wait_timeline(timeline), "wait_timeline (upload)") do return
	}

	// Depth buffer redimensionnable
	depth_tex: gpu.Placed_Texture
	depth_view: ^gpu.Render_View
	depth_extent: [2]u32
	defer {
		_ = gpu.wait_idle(device)
		gpu.destroy_render_view(depth_view)
		gpu.texture_free(&tex_alloc, &depth_tex)
	}

	// Initialisation seamless de wvk_imgui (SDL3 + Vulkan 1.3)
	// Note : depth_format = .D32_Float car on dessine ImGui dans la meme passe que le cube 3D.
	ui, ui_err := wimgui.init(window, device, {
		color_format     = .Bgra8_Srgb,
		depth_format     = .D32_Float,
		frames_in_flight = FRAMES_IN_FLIGHT,
		enable_docking   = true,
		enable_keyboard  = true,
	})
	if check_err(ui_err, "wvk_imgui_sdl3.init") do return
	defer {
		_ = gpu.wait_idle(device)
		wimgui.destroy(&ui)
	}

	// Enregistrement de notre texture wvk pour l'afficher directement via imgui.Image()
	checker_imgui_ref, reg_err := wimgui.register_texture(&ui, checker_tex.texture, .Color)
	if check_err(reg_err, "wvk_imgui.register_texture") do return
	defer wimgui.unregister_texture(&ui, checker_imgui_ref)

	// Etat pilote en direct par Dear ImGui
	cube_color    := [3]f32{0.92, 0.56, 0.24}
	clear_color   := [3]f32{0.07, 0.09, 0.14}
	rot_speed     := f32(1.0)
	tex_mix       := f32(0.75)
	sun_azimuth   := f32(0.70)
	sun_elevation := f32(0.85)
	paused        := false
	show_demo     := false
	angle         := f32(0.0)

	last_ticks := sdl.GetTicksNS()
	running := true

	for running {
		event: sdl.Event
		for sdl.PollEvent(&event) {
			wimgui.process_event(&ui, &event)
			#partial switch event.type {
			case .QUIT:
				running = false
			case .KEY_DOWN:
				if event.key.scancode == .ESCAPE && !wimgui.want_capture_keyboard(&ui) {
					running = false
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
		if !running do break

		now := sdl.GetTicksNS()
		dt := clamp(f32(now - last_ticks) / 1e9, 0.0, 0.05)
		last_ticks = now
		if !paused {
			angle += dt * rot_speed
		}

		// 1. Construction de l'interface Dear ImGui
		wimgui.begin_frame(&ui)

		imgui.SetNextWindowPos({16, 16}, .FirstUseEver)
		imgui.SetNextWindowSize({340, 480}, .FirstUseEver)
		if imgui.Begin("wvk_imgui - Demo Controle Cube 3D") {
			io := imgui.GetIO()
			imgui.Text("FPS : %.1f (%.2f ms)", io.Framerate, 1000.0 / max(io.Framerate, 0.001))
			imgui.SeparatorText("Cube 3D")
			imgui.ColorEdit3("Couleur cube", &cube_color)
			imgui.ColorEdit3("Couleur fond", &clear_color)
			imgui.SliderFloat("Vitesse rotation", &rot_speed, -4.0, 4.0, "%.2f rad/s")
			imgui.SliderFloat("Mix texture", &tex_mix, 0.0, 1.0, "%.2f")
			imgui.Checkbox("Pause rotation", &paused)
			imgui.SameLine()
			if imgui.Button("Reset") {
				angle = 0.0
				rot_speed = 1.0
				cube_color = {0.92, 0.56, 0.24}
				tex_mix = 0.75
			}

			imgui.SeparatorText("Lumiere directionnelle")
			imgui.SliderFloat("Azimut soleil", &sun_azimuth, 0.0, math.TAU, "%.2f rad")
			imgui.SliderFloat("Hauteur soleil", &sun_elevation, 0.1, 1.45, "%.2f rad")

			imgui.SeparatorText("Texture wvk via imgui.Image()")
			imgui.Text("Damier procedural 128x128 (Rgba8_Srgb) :")
			imgui.Image(checker_imgui_ref, {128, 128})

			imgui.Separator()
			imgui.Checkbox("Afficher Dear ImGui Demo Window", &show_demo)
		}
		imgui.End()

		if show_demo {
			imgui.ShowDemoWindow(&show_demo)
		}

		// 2. Synchronisation frame in flight & acquisition swapchain
		if timeline.value >= FRAMES_IN_FLIGHT {
			if check_err(gpu.wait_timeline({
				semaphore = timeline.semaphore,
				value     = timeline.value - (FRAMES_IN_FLIGHT - 1),
			}), "wait_timeline") {
				break
			}
		}

		slot := timeline.value % FRAMES_IN_FLIGHT
		pool := pools[slot]
		if check_err(gpu.reset_command_pool(pool), "reset_command_pool") do break

		commands, cmd_err := gpu.begin_commands(pool)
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

		// Recreation du depth buffer si la fenetre a change de taille
		if frame.extent != depth_extent {
			if depth_extent.x != 0 {
				if check_err(gpu.wait_timeline(timeline), "wait_timeline (resize)") {
					_ = gpu.end_commands(commands)
					break
				}
			}
			gpu.destroy_render_view(depth_view)
			depth_view = nil
			gpu.texture_free(&tex_alloc, &depth_tex)

			d_tex, dt_err := gpu.texture_allocate(&tex_alloc, {
				type        = .Two_D,
				extent      = {frame.extent.x, frame.extent.y, 1},
				mip_levels  = 1,
				layer_count = 1,
				format      = .D32_Float,
				usage       = {.Depth_Stencil_Attachment},
			})
			if check_err(dt_err, "texture_allocate (depth)") {
				_ = gpu.end_commands(commands)
				break
			}
			d_view, dv_err := gpu.create_render_view(d_tex.texture)
			if check_err(dv_err, "create_render_view (depth)") {
				gpu.texture_free(&tex_alloc, &d_tex)
				_ = gpu.end_commands(commands)
				break
			}
			depth_tex = d_tex
			depth_view = d_view
			depth_extent = frame.extent
			gpu.initialize_texture(commands, depth_tex.texture)
		}

		// 3. Preparation Dear ImGui HORS render pass (uploads textures + vertices/indices)
		if check_err(wimgui.prepare(&ui, commands), "wvk_imgui.prepare") {
			_ = gpu.end_commands(commands)
			break
		}

		// 4. Mise a jour matrices du cube
		aspect := f32(frame.extent.x) / f32(max(frame.extent.y, 1))
		proj := gpu.surface_transform_matrix(frame.pre_transform) * perspective_rh_zo(la.to_radians(f32(55.0)), aspect, 0.1, 100.0)
		view := look_at_rh({0.0, 1.35, 3.1}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0})
		model := la.matrix4_rotate_f32(angle, {0, 1, 0}) * la.matrix4_rotate_f32(angle * 0.55, {1, 0, 0})
		sun_dir := la.normalize([3]f32{
			math.cos(sun_azimuth) * math.cos(sun_elevation),
			math.sin(sun_elevation),
			math.sin(sun_azimuth) * math.cos(sun_elevation),
		})

		frame_roots[slot].cpu^ = Cube_Root_Args{
			vertices  = vtx_slice.ptr,
			mvp       = proj * view * model,
			model     = model,
			color     = {cube_color.x, cube_color.y, cube_color.z, 1.0},
			sun_dir   = sun_dir,
			tex_index = 0,
			tex_mix   = tex_mix,
			smp_index = 0,
		}

		// 5. Render pass unique : Cube 3D + overlay Dear ImGui
		gpu.begin_render_pass(commands, {
			colors = {{
				render_view = frame.render_view,
				load        = .Clear,
				store       = .Store,
				clear       = {clear_color.x, clear_color.y, clear_color.z, 1.0},
			}},
			depth = {
				render_view = depth_view,
				load        = .Clear,
				store       = .Discard,
				clear       = 1.0,
			},
		})

		gpu.set_texture_descriptor_heap(commands, tex_desc_heap)
		gpu.set_sampler_descriptor_heap(commands, smp_desc_heap)
		gpu.set_depth_stencil(commands, {depth_test = true, depth_write = true, depth_compare = .Less_Equal})
		gpu.bind_pso(commands, cube_pso)
		gpu.draw_indexed(commands, frame_roots[slot], idx_slice)

		// Dessin Dear ImGui par-dessus la scene 3D
		wimgui.render(&ui, commands, frame.pre_transform)

		gpu.end_render_pass(commands)
		if check_err(gpu.end_commands(commands), "end_commands") do break

		timeline.value += 1
		if check_err(gpu.submit_and_present(device, {
			commands   = {commands},
			completion = timeline,
		}), "submit_and_present") {
			break
		}
	}
}
