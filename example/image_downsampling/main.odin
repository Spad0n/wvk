package main

import     "core:c"
import     "core:fmt"
import     "core:math"
import     "core:mem"
import     "core:slice"
import     "vendor:stb/image"
import gpu "../.."

COMPUTE_SPV_WORDS :: #load("compute.spv", []u32)
IMG_BUFFER        :: #load("einstein_2048.png", []u8)
FACTOR            :: 2

Root_Arguments :: struct {
	width_out:  u32,
	height_out: u32,
	width_in:   u32,
	height_in:  u32,
	factor:     u32,
	output:     rawptr,
	input:      rawptr,
}
#assert(size_of(Root_Arguments) == 40)
#assert(offset_of(Root_Arguments, output) == 24)
#assert(offset_of(Root_Arguments, input) == 32)

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

main :: proc() {
	device, err := gpu.create_device()
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	compute_pso, pso_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(COMPUTE_SPV_WORDS),
		entry_point = "main",
	})
	if check_err(pso_err, "create_compute_pso") do return
	defer gpu.destroy_pso(compute_pso)

	width, height, channels: i32
	img := image.load_from_memory(raw_data(IMG_BUFFER), i32(len(IMG_BUFFER)), &width, &height, &channels, 4)
	if img == nil {
		fmt.eprintln("Erreur lors du chargement de l'image")
		return
	}
	defer image.image_free(img)

	width_in   := u32(width)
	height_in  := u32(height)
	width_out  := width_in / FACTOR
	height_out := height_in / FACTOR

	size_in_bytes  := u64(width_in * height_in * 4)
	size_out_bytes := u64(width_out * height_out * 4)

	// On prévoit assez de place pour in_buffer + out_buffer + Root_Arguments (+ alignement 16 octets).
	heap_size := size_in_bytes + size_out_bytes + 1024
	heap, heap_err := gpu.create_gpu_heap(device, heap_size, .Cpu_Visible)
	if check_err(heap_err, "create_gpu_heap") do return
	defer gpu.destroy_gpu_heap(heap)

	sem, sem_err := gpu.create_timeline_semaphore(device)
	if check_err(sem_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(sem)
	latest_completion := gpu.Timeline_Point{semaphore = sem}

	command_pool, cp_err := gpu.create_command_pool(device, .Main)
	if check_err(cp_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(command_pool)

	L     := int(math.log2_f32(f32(width_in)))
	L_end := 3

	buffer: [512]byte
	buffer_allocator: mem.Arena
	mem.arena_init(&buffer_allocator, buffer[:])
	for L > L_end {
		mem.arena_free_all(&buffer_allocator)
		if check_err(gpu.reset_command_pool(command_pool), "reset_command_pool") do return

		commands, cmd_err := gpu.begin_commands(command_pool)
		if check_err(cmd_err, "begin_commands") do return

		bump_allocator := gpu.Bump_Allocator{range = heap.range}

		in_buffer, in_err := gpu.bump_allocate(&bump_allocator, u32, size_in_bytes / 4)
		if check_err(in_err, "bump_allocate (in_buffer)") do return
		mem.copy(raw_data(in_buffer.cpu), img, int(size_in_bytes))

		out_buffer, out_err := gpu.bump_allocate(&bump_allocator, u32, size_out_bytes / 4)
		if check_err(out_err, "bump_allocate (out_buffer)") do return

		gpu.bind_pso(commands, compute_pso)

		root, root_err := gpu.bump_allocate(&bump_allocator, Root_Arguments)
		if check_err(root_err, "bump_allocate (root)") do return
		root.cpu^ = {
			width_out  = width_out,
			height_out = height_out,
			width_in   = width_in,
			height_in  = height_in,
			factor     = FACTOR,
			output     = out_buffer.ptr,
			input      = in_buffer.ptr,
		}

		group_count := [3]u32 {
			(width_out + 7) / 8,
			(height_out + 7) / 8,
			1,
		}
		gpu.dispatch(commands, root, group_count)
		gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Host}, {.Host_Read})
		if check_err(gpu.end_commands(commands), "end_commands") do return

		latest_completion.value += 1
		if check_err(gpu.submit(device, {
			commands   = {commands},
			completion = latest_completion,
		}, .Main), "submit") { return }
		if check_err(gpu.wait_timeline(latest_completion), "wait_timeline") do return

		L -= 1

		output := fmt.caprintf("output-%d.png", L, allocator = mem.arena_allocator(&buffer_allocator))
		mem.copy(img, raw_data(out_buffer.cpu), int(size_out_bytes))
		if image.write_png(output, i32(width_out), i32(height_out), 4, img, c.ptrdiff_t(width_out * 4)) == 0 {
			fmt.eprintln("Erreur lors de l'écriture de output.png")
			return
		}
		fmt.printfln("Image générée : %s (%dx%d)", output, width_out, height_out)

		size_in_bytes = size_out_bytes
		width_in = width_out
		height_in = height_out
		width_out = width_in / FACTOR
		height_out = height_in / FACTOR
		size_out_bytes = u64(width_out * height_out * 4)
	}

	fmt.println("Done")
}
