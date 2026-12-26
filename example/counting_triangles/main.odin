package main

import     "core:fmt"
import     "core:slice"
import     "core:time"
import gpu "../.."

PUISSANCE2_SPV_WORDS :: #load("puissance2.spv", []u32)
REDUCTION_SPV_WORDS  :: #load("reduction.spv", []u32)

REDUCTION_LOCAL_SIZE :: 256

// Passer à true (ou -define:USE_DEMO=true) pour le graphe de démo 8x8, sinon matrice NxN (-define:N=512)
USE_DEMO :: #config(USE_DEMO, false)
CUSTOM_N :: #config(N, 16)
N        :: 8 when USE_DEMO else CUSTOM_N

Puissance2_Root :: struct {
	input:  rawptr,
	output: rawptr,
	temp:   rawptr,
	cols:   i32,
	rows:   i32,
}
#assert(size_of(Puissance2_Root) == 32)

Reduction_Root :: struct {
	input:  rawptr,
	output: rawptr,
	cols:   i32,
	rows:   i32,
	_pad:   [2]i32,
}
#assert(size_of(Reduction_Root) == 32)

Matrix :: struct {
	data: []i32,
	rows: int,
	cols: int,
}

matrix_make :: proc(rows, cols: int) -> Matrix {
	return Matrix{
		data = make([]i32, rows * cols),
		rows = rows,
		cols = cols,
	}
}

matrix_destroy :: proc(m: ^Matrix) {
	delete(m.data)
	m^ = {}
}

matrix_get :: #force_inline proc(m: Matrix, i, j: int) -> i32 {
	return m.data[i * m.cols + j]
}

matrix_set :: #force_inline proc(m: ^Matrix, i, j: int, val: i32) {
	m.data[i * m.cols + j] = val
}

matrix_mul :: proc(a, b: Matrix) -> Matrix {
	assert(a.cols == b.rows)
	result := matrix_make(a.rows, b.cols)
	for i in 0 ..< a.rows {
		for j in 0 ..< b.cols {
			sum: i32 = 0
			for k in 0 ..< a.cols {
				sum += matrix_get(a, i, k) * matrix_get(b, k, j)
			}
			matrix_set(&result, i, j, sum)
		}
	}
	return result
}

matrix_ntri :: proc(m: Matrix, sub: i32) -> i32 {
	result: i32 = 0
	limit := min(m.rows, m.cols)
	for i in 0 ..< limit {
		result += matrix_get(m, i, i)
	}
	return result / sub
}

// Produit la matrice d'adjacence 8x8 de démonstration.
demo :: proc(m: ^Matrix) {
	edges := [][2]int{
		{0, 1}, {0, 4}, {0, 6},
		{1, 0}, {1, 4}, {1, 5},
		{2, 4}, {2, 5}, {2, 6}, {2, 7},
		{3, 4},
		{4, 0}, {4, 1}, {4, 2}, {4, 3}, {4, 6},
		{5, 1}, {5, 2}, {5, 6},
		{6, 0}, {6, 2}, {6, 4}, {6, 5},
		{7, 2},
	}
	for e in edges {
		matrix_set(m, e[0], e[1], 1)
	}
}

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

main :: proc() {
	a := matrix_make(N, N)
	defer matrix_destroy(&a)

	when USE_DEMO {
		demo(&a)
	} else {
		for i in 0 ..< N {
			for j in 0 ..< N {
				matrix_set(&a, i, j, i32(i % 2))
			}
		}
	}

	fmt.printfln("N = %d", N)

	// --- Calcul CPU ---
	cpu_start := time.tick_now()
	a2 := matrix_mul(a, a)
	defer matrix_destroy(&a2)
	puissance_3 := matrix_mul(a2, a)
	defer matrix_destroy(&puissance_3)
	result_cpu := matrix_ntri(puissance_3, 6)
	cpu_ms := time.duration_milliseconds(time.tick_since(cpu_start))

	fmt.printfln("[CPU] ntri(6) = %d", result_cpu)
	fmt.printfln("[CPU] %.4f ms\n", cpu_ms)

	// --- Initialisation wvk ---
	device, err := gpu.create_device()
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	puissance2_pso, p2_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(PUISSANCE2_SPV_WORDS),
		entry_point = "main",
	})
	if check_err(p2_err, "create_compute_pso (puissance2)") do return
	defer gpu.destroy_pso(puissance2_pso)

	reduction_pso, red_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(REDUCTION_SPV_WORDS),
		entry_point = "main",
	})
	if check_err(red_err, "create_compute_pso (reduction)") do return
	defer gpu.destroy_pso(reduction_pso)

	matrix_elems       := u64(N * N)
	matrix_bytes       := matrix_elems * size_of(i32)
	num_groups         := u64((N + REDUCTION_LOCAL_SIZE - 1) / REDUCTION_LOCAL_SIZE)
	partial_sums_bytes := num_groups * size_of(i32)

	// On prévoit assez de place pour d_input + d_temp + d_output + d_partial_sums + les deux Root structs.
	heap_size := 3 * matrix_bytes + partial_sums_bytes + 1024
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

	// --- Calcul GPU ---
	gpu_start := time.tick_now()

	bump_allocator := gpu.Bump_Allocator{range = heap.range}

	d_input, in_err := gpu.bump_allocate(&bump_allocator, i32, matrix_elems)
	if check_err(in_err, "bump_allocate (d_input)") do return
	d_temp, tmp_err := gpu.bump_allocate(&bump_allocator, i32, matrix_elems)
	if check_err(tmp_err, "bump_allocate (d_temp)") do return
	d_output, out_err := gpu.bump_allocate(&bump_allocator, i32, matrix_elems)
	if check_err(out_err, "bump_allocate (d_output)") do return
	d_partial_sums, ps_err := gpu.bump_allocate(&bump_allocator, i32, num_groups)
	if check_err(ps_err, "bump_allocate (d_partial_sums)") do return

	copy(d_input.cpu, a.data)
	copy(d_temp.cpu, a.data)

	root_p2, rp2_err := gpu.bump_allocate(&bump_allocator, Puissance2_Root)
	if check_err(rp2_err, "bump_allocate (root_p2)") do return
	root_p2.cpu^ = {
		input  = d_input.ptr,
		output = d_output.ptr,
		temp   = d_temp.ptr,
		cols   = i32(N),
		rows   = i32(N),
	}

	root_red, rred_err := gpu.bump_allocate(&bump_allocator, Reduction_Root)
	if check_err(rred_err, "bump_allocate (root_red)") do return
	root_red.cpu^ = {
		input  = d_output.ptr,
		output = d_partial_sums.ptr,
		cols   = i32(N),
		rows   = i32(N),
	}

	commands, cmd_err := gpu.begin_commands(command_pool)
	if check_err(cmd_err, "begin_commands") do return

	// 1. Calcul de A^3 en deux passes de puissance_2 (A*A puis A^2*A)
	gpu.bind_pso(commands, puissance2_pso)
	p2_groups := [3]u32{
		(u32(N) + 7) / 8,
		(u32(N) + 7) / 8,
		1,
	}

	for i in 0 ..< 2 {
		gpu.dispatch(commands, root_p2, p2_groups)
		if i == 0 {
			// Copie d_output (A^2) vers d_temp avant la seconde multiplication
			gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Transfer}, {.Transfer_Read})
			gpu.copy_memory(commands, d_output, d_temp)
			gpu.barrier(commands, {.Transfer}, {.Transfer_Write}, {.Compute}, {.Shader_Read})
		}
	}

	// 2. Réduction de la diagonale de A^3 (d_output)
	gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Compute}, {.Shader_Read})
	gpu.bind_pso(commands, reduction_pso)
	gpu.dispatch(commands, root_red, {u32(num_groups), 1, 1})

	// Synchronisation avant lecture sur l'hôte
	gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Host}, {.Host_Read})
	if check_err(gpu.end_commands(commands), "end_commands") do return

	latest_completion.value += 1
	if check_err(gpu.submit(device, {
		commands   = {commands},
		completion = latest_completion,
	}, .Main), "submit") { return }
	if check_err(gpu.wait_timeline(latest_completion), "wait_timeline") do return

	final_sum: i32 = 0
	for val in d_partial_sums.cpu {
		final_sum += val
	}
	result_gpu := final_sum / 6
	gpu_ms := time.duration_milliseconds(time.tick_since(gpu_start))

	fmt.printfln("[GPU] ntri(6) = %d", result_gpu)
	fmt.printfln("[GPU] %.4f ms", gpu_ms)
	assert(result_gpu == result_cpu, "Le résultat GPU diffère du résultat CPU !")
}
