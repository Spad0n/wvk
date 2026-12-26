package main

import     "core:fmt"
import     "core:math"
import     "core:math/rand"
import     "core:slice"
import     "core:time"
import gpu "../.."

BITONIC_SORT_SPV_WORDS     :: #load("bitonic_sort_rows.spv", []u32)
TRANSPOSE_MATRIX_SPV_WORDS :: #load("transpose_matrix.spv",  []u32)

BITONIC_LOCAL_SIZE :: 256

// Passer -define:USE_DEMO=true pour la matrice 4x4 du TD, sinon matrice NxN (-define:N=512, puissance de 2)
USE_DEMO :: #config(USE_DEMO, false)
CUSTOM_N :: #config(N, 512)
N        :: 4 when USE_DEMO else CUSTOM_N

#assert(N > 0 && (N & (N - 1)) == 0, "N doit être une puissance de 2 pour le tri bitonique")

Sort_Mode :: enum i32 {
	Ascending = 0,
	Snake     = 1,
}

Bitonic_Sort_Root :: struct {
	mat:           rawptr,
	n:             i32,
	stage:         i32,
	pass_of_stage: i32,
	snake_mode:    i32,
	_pad:          [2]i32,
}
#assert(size_of(Bitonic_Sort_Root) == 32)
#assert(size_of(Bitonic_Sort_Root) % 16 == 0)

Transpose_Matrix_Root :: struct {
	input:  rawptr,
	output: rawptr,
	n:      i32,
	_pad:   [3]i32,
}
#assert(size_of(Transpose_Matrix_Root) == 32)
#assert(size_of(Transpose_Matrix_Root) % 16 == 0)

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

matrix_clone :: proc(m: Matrix) -> Matrix {
	out := matrix_make(m.rows, m.cols)
	copy(out.data, m.data)
	return out
}

matrix_get :: #force_inline proc(m: Matrix, i, j: int) -> i32 {
	return m.data[i * m.cols + j]
}

matrix_set :: #force_inline proc(m: ^Matrix, i, j: int, val: i32) {
	m.data[i * m.cols + j] = val
}

matrix_random :: proc(m: ^Matrix) {
	limit := m.rows * m.cols
	for i in 0 ..< len(m.data) {
		m.data[i] = i32(rand.int_max(limit))
	}
}

matrix_print :: proc(m: Matrix) {
	for i in 0 ..< m.rows {
		for j in 0 ..< m.cols {
			fmt.printf("%4d ", matrix_get(m, i, j))
		}
		fmt.println()
	}
}

demo :: proc(m: ^Matrix) {
	values := [16]i32{
		13,  1,  6,  5,
		16,  8,  3, 12,
		 7, 11,  4,  2,
		10, 15,  9, 14,
	}
	copy(m.data, values[:])
}

// --- Implémentation CPU (référence) ---

shear_sort_rows_cpu :: proc(m: ^Matrix) {
	n := m.cols
	for i in 0 ..< n {
		row := m.data[i * n : (i + 1) * n]
		if i % 2 == 0 {
			slice.sort(row)
		} else {
			slice.reverse_sort(row)
		}
	}
}

transpose_square_cpu :: proc(m: ^Matrix) {
	n := m.rows
	for i in 0 ..< n {
		for j in i + 1 ..< n {
			a := matrix_get(m^, i, j)
			b := matrix_get(m^, j, i)
			matrix_set(m, i, j, b)
			matrix_set(m, j, i, a)
		}
	}
}

shear_sort_cols_cpu :: proc(m: ^Matrix) {
	transpose_square_cpu(m)

	n := m.cols
	for i in 0 ..< n {
		row := m.data[i * n : (i + 1) * n]
		slice.sort(row)
	}

	transpose_square_cpu(m)
}

shear_sort_cpu :: proc(m: ^Matrix) {
	phases := int(math.ceil(math.log2(f64(m.rows)))) + 1
	for _ in 0 ..< phases {
		shear_sort_rows_cpu(m)
		shear_sort_cols_cpu(m)
	}
}

check_err :: proc(err: gpu.Error, op: string) -> bool {
	if err == nil do return false
	buf: [512]byte
	fmt.eprintfln("[wvk ERROR] %s: %s", op, gpu.format_error(err, buf[:]))
	return true
}

// --- Helper GPU ---

run_bitonic_sort_rows :: proc(
	commands: ^gpu.Command_Buffer,
	pso:      ^gpu.PSO,
	alloc:    ^gpu.Bump_Allocator,
	mat_gpu:  rawptr,
	n:        int,
	mode:     Sort_Mode,
) -> gpu.Error {
	total_elements := u32(n * n)
	groups := [3]u32{
		(total_elements + BITONIC_LOCAL_SIZE - 1) / BITONIC_LOCAL_SIZE,
		1,
		1,
	}

	gpu.bind_pso(commands, pso)

	for stage := 2; stage <= n; stage <<= 1 {
		for pass_of_stage := stage >> 1; pass_of_stage > 0; pass_of_stage >>= 1 {
			root := gpu.bump_allocate(alloc, Bitonic_Sort_Root) or_return
			root.cpu^ = {
				mat           = mat_gpu,
				n             = i32(n),
				stage         = i32(stage),
				pass_of_stage = i32(pass_of_stage),
				snake_mode    = i32(mode),
			}

			gpu.dispatch(commands, root, groups)
			gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Compute}, {.Shader_Read, .Shader_Write})
		}
	}
	return nil
}

main :: proc() {
	m_cpu := matrix_make(N, N)
	defer matrix_destroy(&m_cpu)

	when USE_DEMO {
		demo(&m_cpu)
	} else {
		matrix_random(&m_cpu)
	}

	m_gpu := matrix_clone(m_cpu)
	defer matrix_destroy(&m_gpu)

	fmt.printfln("N = %d", N)

	// --- Calcul CPU ---
	when N <= 512 {
		cpu_start := time.tick_now()
		shear_sort_cpu(&m_cpu)
		cpu_ms := time.duration_milliseconds(time.tick_since(cpu_start))
	}

	// --- Initialisation wvk ---
	device, err := gpu.create_device()
	if check_err(err, "create_device") do return
	defer gpu.destroy_device(device)

	bitonic_pso, bit_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(BITONIC_SORT_SPV_WORDS),
		entry_point = "main",
	})
	if check_err(bit_err, "create_compute_pso (bitonic)") do return
	defer gpu.destroy_pso(bitonic_pso)

	transpose_pso, tr_err := gpu.create_compute_pso(device, {
		code        = slice.to_bytes(TRANSPOSE_MATRIX_SPV_WORDS),
		entry_point = "main",
	})
	if check_err(tr_err, "create_compute_pso (transpose)") do return
	defer gpu.destroy_pso(transpose_pso)

	matrix_elems := u64(N * N)
	matrix_bytes := matrix_elems * size_of(i32)

	log2_n := int(math.ceil(math.log2(f64(N))))
	phases := log2_n + 1
	passes_per_sort := u64(log2_n * (log2_n + 1) / 2)
	total_bitonic_dispatches := u64(phases) * 2 * passes_per_sort

	// 1. Heap VRAM pure pour les matrices de travail (d_mat1, d_mat2)
	gpu_heap, gh_err := gpu.create_gpu_heap(device, 2 * matrix_bytes + 64, .Gpu_Only)
	if check_err(gh_err, "create_gpu_heap (gpu)") do return
	defer gpu.destroy_gpu_heap(gpu_heap)

	// 2. Petit heap Cpu_Visible uniquement pour les structs Root
	roots_heap_size := total_bitonic_dispatches * size_of(Bitonic_Sort_Root) +
		2 * size_of(Transpose_Matrix_Root) +
		1024
	roots_heap, rh_err := gpu.create_gpu_heap(device, roots_heap_size, .Cpu_Visible)
	if check_err(rh_err, "create_gpu_heap (roots)") do return
	defer gpu.destroy_gpu_heap(roots_heap)

	// 3. Heap de staging (.Readback) pour l'upload initial et le readback final via gpu.copy_memory
	staging_heap, sh_err := gpu.create_gpu_heap(device, matrix_bytes, .Readback)
	if check_err(sh_err, "create_gpu_heap (staging)") do return
	defer gpu.destroy_gpu_heap(staging_heap)

	sem, sem_err := gpu.create_timeline_semaphore(device)
	if check_err(sem_err, "create_timeline_semaphore") do return
	defer gpu.destroy_timeline_semaphore(sem)
	latest_completion := gpu.Timeline_Point{semaphore = sem}

	command_pool, cp_err := gpu.create_command_pool(device, .Main)
	if check_err(cp_err, "create_command_pool") do return
	defer gpu.destroy_command_pool(command_pool)

	// --- Calcul GPU ---
	gpu_start := time.tick_now()

	gpu_allocator := gpu.Bump_Allocator{range = gpu_heap.range}
	d_mat1, m1_err := gpu.bump_allocate(&gpu_allocator, i32, matrix_elems)
	if check_err(m1_err, "bump_allocate (d_mat1)") do return
	d_mat2, m2_err := gpu.bump_allocate(&gpu_allocator, i32, matrix_elems)
	if check_err(m2_err, "bump_allocate (d_mat2)") do return

	staging_slice := gpu.mem_as_slice(staging_heap.range, i32, matrix_elems)

	roots_allocator := gpu.Bump_Allocator{range = roots_heap.range}
	root_t_1_to_2, r12_err := gpu.bump_allocate(&roots_allocator, Transpose_Matrix_Root)
	if check_err(r12_err, "bump_allocate (root_t_1_to_2)") do return
	root_t_1_to_2.cpu^ = {
		input  = d_mat1.ptr,
		output = d_mat2.ptr,
		n      = i32(N),
	}

	root_t_2_to_1, r21_err := gpu.bump_allocate(&roots_allocator, Transpose_Matrix_Root)
	if check_err(r21_err, "bump_allocate (root_t_2_to_1)") do return
	root_t_2_to_1.cpu^ = {
		input  = d_mat2.ptr,
		output = d_mat1.ptr,
		n      = i32(N),
	}

	transpose_groups := [3]u32{
		(u32(N) + 7) / 8,
		(u32(N) + 7) / 8,
		1,
	}

	// Upload CPU -> staging
	copy(staging_slice.cpu, m_gpu.data)

	// Un submit + wait par phase pour éviter de dépasser le timeout GPU sur les grands N
	for p in 0 ..< phases {
		if check_err(gpu.reset_command_pool(command_pool), "reset_command_pool") do return
		commands, cmd_err := gpu.begin_commands(command_pool)
		if check_err(cmd_err, "begin_commands") do return

		if p == 0 {
			// Transfert staging -> VRAM (.Gpu_Only) avant la première phase
			gpu.copy_memory(commands, staging_slice, d_mat1)
			gpu.barrier(commands, {.Transfer}, {.Transfer_Write}, {.Compute}, {.Shader_Read, .Shader_Write})
		}

		// 1. Tri bitonique des lignes en mode serpent (snake)
		if check_err(run_bitonic_sort_rows(commands, bitonic_pso, &roots_allocator, d_mat1.ptr, N, .Snake), "run_bitonic_sort_rows (snake)") do return

		// 2. Transposition d_mat1 -> d_mat2 pour rendre les colonnes contiguës en mémoire (coalescing)
		gpu.bind_pso(commands, transpose_pso)
		gpu.dispatch(commands, root_t_1_to_2, transpose_groups)
		gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Compute}, {.Shader_Read, .Shader_Write})

		// 3. Tri bitonique croissant des colonnes (devenues des lignes dans d_mat2)
		if check_err(run_bitonic_sort_rows(commands, bitonic_pso, &roots_allocator, d_mat2.ptr, N, .Ascending), "run_bitonic_sort_rows (ascending)") do return

		// 4. Transposition inverse d_mat2 -> d_mat1
		gpu.bind_pso(commands, transpose_pso)
		gpu.dispatch(commands, root_t_2_to_1, transpose_groups)

		if p == phases - 1 {
			// Transfert VRAM (.Gpu_Only) -> staging puis synchronisation avant lecture CPU
			gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Transfer}, {.Transfer_Read})
			gpu.copy_memory(commands, d_mat1, staging_slice)
			gpu.barrier(commands, {.Transfer}, {.Transfer_Write}, {.Host}, {.Host_Read})
		} else {
			gpu.barrier(commands, {.Compute}, {.Shader_Write}, {.Compute}, {.Shader_Read, .Shader_Write})
		}

		if check_err(gpu.end_commands(commands), "end_commands") do return

		latest_completion.value += 1
		if check_err(gpu.submit(device, {
			commands   = {commands},
			completion = latest_completion,
		}, .Main), "submit") { return }
		if check_err(gpu.wait_timeline(latest_completion), "wait_timeline") do return
	}

	fmt.println("finished")
	readback_start := time.tick_now()
	copy(m_gpu.data, staging_slice.cpu)
	readback_ms := time.duration_milliseconds(time.tick_since(readback_start))
	gpu_ms := time.duration_milliseconds(time.tick_since(gpu_start))

	when N <= 16 {
		matrix_print(m_gpu)
		fmt.println()
	}

	when N <= 512 {
		fmt.printfln("[CPU] %.4f ms", cpu_ms)
	}
	fmt.printfln("[GPU] %.4f ms (dont copy readback: %.4f ms)", gpu_ms, readback_ms)

	when N <= 512 {
		assert(slice.equal(m_gpu.data, m_cpu.data), "Le résultat GPU diffère du résultat CPU !")
		fmt.println("OK : résultat GPU identique au résultat CPU")
	}
}
