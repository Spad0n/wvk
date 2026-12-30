package wvk

import "core:slice"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// GPU Memory & Idiomatic Odin Pointer / Slice Types
// -----------------------------------------------------------------------------

// Memory placement policy for `create_gpu_heap`.
Memory_Type :: enum u8 {
	Cpu_Visible, // Host-visible, coherent memory preferring device-local. Both `cpu` and `gpu` are valid.
	Gpu_Only,    // Device-local memory avoiding host-visible types. `range.cpu` is `nil`.
	Readback,    // Host-visible, coherent memory preferring `HOST_CACHED` for fast CPU reads.
}

/*
64-bit GPU device address interval (`ptr` + `size` in bytes) lying inside a single `Gpu_Heap`.

`ptr` is the raw 64-bit BDA pointer suitable for embedding directly in HLSL structs (`GpuPtr`).
*/
Gpu_Ptr :: struct {
	ptr:  rawptr,
	size: u64,
}

// Null / empty GPU pointer sentinel (also used for rootless draws and dispatches).
GPU_NULL :: Gpu_Ptr{}

/*
Untyped CPU + GPU memory range returned in `Gpu_Heap.range` and produced by `mem_subrange` / `ptr_advance`.

`cpu` is `nil` for `.Gpu_Only` heaps. Embeds `Gpu_Ptr` via `using` so it passes directly to commands.
*/
Mem_Ptr :: struct {
	cpu:       rawptr,
	using gpu: Gpu_Ptr,
}

/*
Typed pointer to a single element `T` in GPU memory (with optional CPU mapping).

`cpu` is `nil` for `.Gpu_Only` heaps. Embeds `Gpu_Ptr` via `using` so `root` passes directly to
`draw`, `dispatch`, `copy_memory`, etc., and `root.ptr` yields the 8-byte BDA address for shaders.
*/
Ptr :: struct($T: typeid) {
	cpu:       ^T,
	using gpu: Gpu_Ptr,
}

/*
Typed slice of contiguous `T` elements in GPU memory (with optional CPU slice).

For `.Cpu_Visible` and `.Readback` heaps, `cpu` is a standard Odin `[]T` slice usable directly with
`copy(s.cpu, ...)` and indexing `s.cpu[i]`. For `.Gpu_Only` heaps, `cpu` is `nil`; use `slice_len(s)`
which computes the element count from `s.size`.
*/
Slice :: struct($T: typeid) {
	cpu:       []T,
	using gpu: Gpu_Ptr,
}

/*
A raw GPU memory allocation returned by `create_gpu_heap`.

Copies alias the same allocation; pass one unchanged copy to `destroy_gpu_heap` exactly once.
When `VK_KHR_device_address_commands` is unavailable, at most 64 `Gpu_Heap`s may be live concurrently.
*/
Gpu_Heap :: struct {
	range: Mem_Ptr,
	owner: ^Gpu_Heap_Owner,
}

// -----------------------------------------------------------------------------
// GPU Heap Allocation & Destruction
// -----------------------------------------------------------------------------

@(private = "file")
memory_type_flags :: proc "contextless" (memory: Memory_Type) -> (required, preferred, avoided: vk.MemoryPropertyFlags, valid: bool) {
	switch memory {
	case .Cpu_Visible: return CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, {}, true
	case .Gpu_Only:    return {.DEVICE_LOCAL}, {}, {.HOST_VISIBLE}, true
	case .Readback:    return {.HOST_VISIBLE, .HOST_COHERENT}, {.HOST_CACHED}, {}, true
	}
	return {}, {}, {}, false
}

/*
Allocates a raw GPU memory heap (`Gpu_Heap`) with 64-bit Buffer Device Address support.

`heap.range` is an untyped `Mem_Ptr` carrying `cpu` (`nil` for `.Gpu_Only`), `ptr` (64-bit BDA
address), and `size` (bytes). Sub-slice or cast it with `mem_subrange`, `mem_as_ptr`, `mem_as_slice`,
or a higher-level allocator (`Bump_Allocator` / `Heap_Allocator`).
*/
create_gpu_heap :: proc(
	device: ^Device,
	#any_int byte_count: u64,
	memory: Memory_Type = .Cpu_Visible,
	loc := #caller_location,
) -> (res: Gpu_Heap, err: Error) {
	assert(device != nil, "create_gpu_heap called with a null device", loc)
	if byte_count == 0 do return {}, alloc_err(.Zero_Size, 0, loc)

	required, preferred, avoided, valid := memory_type_flags(memory)
	assert(valid, "create_gpu_heap received an invalid memory type", loc)
	if !valid do return {}, alloc_err(.Zero_Size, byte_count, loc)

	heap := new(Gpu_Heap_Owner, device.allocator, loc) or_return
	defer if err != nil {
		destroy_backing_buffer(device.device, heap.backing)
		free(heap, device.allocator, loc)
	}
	heap.state = device
	heap.backing = create_backing_buffer(
		device.device, &device.memory_properties, device.queue_families[:],
		vk.DeviceSize(byte_count), UNIVERSAL_BUFFER_USAGE, required, preferred, avoided, loc,
	) or_return

	if device.buffer_map != nil {
		heap.record = buffer_map_insert(device.buffer_map, u64(heap.backing.address), byte_count, u64(heap.backing.buffer))
		if heap.record == nil do return {}, alloc_err(.Heap_Map_Full, byte_count, loc)
	}
	return {
		range = {cpu = heap.backing.mapped, gpu = {ptr = rawptr(uintptr(heap.backing.address)), size = byte_count}},
		owner = heap,
	}, nil
}

// Destroys a `Gpu_Heap` created with `create_gpu_heap`. Safe to call with a zero-valued `Gpu_Heap`.
destroy_gpu_heap :: proc(heap: Gpu_Heap, loc := #caller_location) {
	if heap.owner == nil do return
	assert(heap.owner.state != nil, "destroy_gpu_heap called on an already-destroyed Gpu_Heap", loc)
	device := heap.owner.state
	if device.buffer_map != nil && heap.owner.record != nil {
		buffer_map_remove(device.buffer_map, heap.owner.record, loc)
	}
	destroy_backing_buffer(device.device, heap.owner.backing)
	heap.owner.state = nil
	free(heap.owner, device.allocator, loc)
}

// -----------------------------------------------------------------------------
// Idiomatic Pointer, Slice & Range Casting Helpers
// -----------------------------------------------------------------------------

// Advances `addr` forward by `offset` bytes, reducing `size` accordingly.
ptr_advance :: #force_inline proc(addr: Mem_Ptr, #any_int offset: u64, loc := #caller_location) -> Mem_Ptr {
	assert(offset <= addr.size, "ptr_advance offset exceeds Mem_Ptr size", loc)
	return mem_subrange(addr, offset, addr.size - offset, loc)
}

// Returns a sub-window `[offset ..< offset + byte_size]` inside `mem`.
mem_subrange :: #force_inline proc(mem: Mem_Ptr, #any_int offset: u64, #any_int byte_size: u64, loc := #caller_location) -> Mem_Ptr {
	assert(offset <= mem.size && byte_size <= mem.size - offset, "mem_subrange exceeds Mem_Ptr bounds", loc)
	res := mem
	if res.cpu != nil do res.cpu = rawptr(uintptr(res.cpu) + uintptr(offset))
	res.gpu.ptr  = rawptr(uintptr(res.gpu.ptr) + uintptr(offset))
	res.gpu.size = byte_size
	return res
}

@(private = "file")
aligned_subrange :: #force_inline proc "contextless" (mem: Mem_Ptr, offset, byte_size, align: u64, loc := #caller_location) -> Mem_Ptr {
	assert_contextless(offset <= mem.size && byte_size <= mem.size - offset, "memory cast exceeds Mem_Ptr bounds", loc)
	gpu_addr := uintptr(mem.gpu.ptr) + uintptr(offset)
	assert_contextless(gpu_addr % uintptr(align) == 0, "GPU address is not aligned for T", loc)
	cpu_ptr: rawptr
	if mem.cpu != nil {
		cpu_addr := uintptr(mem.cpu) + uintptr(offset)
		assert_contextless(cpu_addr % uintptr(align) == 0, "CPU address is not aligned for T", loc)
		cpu_ptr = rawptr(cpu_addr)
	}
	return {cpu = cpu_ptr, gpu = {ptr = rawptr(gpu_addr), size = byte_size}}
}

// Casts the subrange at `offset` inside `mem` to a typed single-element `Ptr(T)`.
mem_as_ptr :: #force_inline proc(mem: Mem_Ptr, $T: typeid, #any_int offset: u64 = 0, loc := #caller_location) -> Ptr(T) {
	assert(size_of(T) > 0, "mem_as_ptr requires a non-zero-sized type", loc)
	sub := aligned_subrange(mem, offset, u64(size_of(T)), u64(align_of(T)), loc)
	return {cpu = (^T)(sub.cpu), gpu = sub.gpu}
}

// Casts the subrange at `offset` inside `mem` to a typed `Slice(T)` of `count` elements.
mem_as_slice :: #force_inline proc(mem: Mem_Ptr, $T: typeid, #any_int count: u64, #any_int offset: u64 = 0, loc := #caller_location) -> Slice(T) {
	el_size := u64(size_of(T))
	assert(el_size > 0, "mem_as_slice requires a non-zero-sized element type", loc)
	assert(count <= max(u64) / el_size, "mem_as_slice byte count overflow", loc)
	sub := aligned_subrange(mem, offset, count * el_size, u64(align_of(T)), loc)
	cpu_slice: []T = slice.from_ptr((^T)(sub.cpu), int(count)) if (sub.cpu != nil && count > 0) else nil
	return {cpu = cpu_slice, gpu = sub.gpu}
}

// Returns the element count of `s` (works for both CPU-visible and `.Gpu_Only` slices).
slice_len :: #force_inline proc "contextless" (s: Slice($T)) -> int {
	return int(s.gpu.size / u64(size_of(T)))
}

// Returns a typed subslice `[start ..< end]` of `s` (`end == -1` means until the end).
// Safe for both CPU-visible and `.Gpu_Only` slices.
subslice :: #force_inline proc(s: Slice($T), #any_int start: int, #any_int end: int = -1, loc := #caller_location) -> Slice(T) {
	total := slice_len(s)
	end_clean := end if end != -1 else total
	assert(start >= 0 && end_clean >= start && end_clean <= total, "subslice range out of bounds", loc)
	res := s
	if res.cpu != nil do res.cpu = res.cpu[start:end_clean]
	res.gpu.ptr  = rawptr(uintptr(res.gpu.ptr) + uintptr(start) * size_of(T))
	res.gpu.size = u64(end_clean - start) * u64(size_of(T))
	return res
}

// Converts the start of `s` into a single-element `Ptr(T)` pointing to element `0`.
slice_to_ptr :: #force_inline proc(s: Slice($T), loc := #caller_location) -> Ptr(T) {
	assert(s.gpu.size >= u64(size_of(T)), "slice_to_ptr requires at least one element", loc)
	return {
		cpu = raw_data(s.cpu) if s.cpu != nil else nil,
		gpu = {ptr = s.gpu.ptr, size = u64(size_of(T))},
	}
}
