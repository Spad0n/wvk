package wvk

import "core:slice"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// GPU Heap Allocation & Destruction
// -----------------------------------------------------------------------------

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
	if byte_count == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}

	required: vk.MemoryPropertyFlags
	preferred: vk.MemoryPropertyFlags
	avoided: vk.MemoryPropertyFlags
	switch memory {
	case .Cpu_Visible:
		required  = CPU_VISIBLE_REQUIRED_PROPERTIES
		preferred = CPU_VISIBLE_PREFERRED_PROPERTIES
	case .Gpu_Only:
		required = {.DEVICE_LOCAL}
		avoided  = {.HOST_VISIBLE}
	case .Readback:
		required  = {.HOST_VISIBLE, .HOST_COHERENT}
		preferred = {.HOST_CACHED}
	case:
		assert(false, "create_gpu_heap received an invalid memory type", loc)
		return {}, alloc_err(.Zero_Size, byte_count, loc)
	}

	heap := new(Gpu_Heap_Owner, device.allocator, loc) or_return
	heap.state = device
	backing, buf_err := device_create_backing_buffer(device, vk.DeviceSize(byte_count), UNIVERSAL_BUFFER_USAGE, required, preferred, avoided, loc)
	if buf_err != nil {
		free(heap, device.allocator, loc)
		return {}, buf_err
	}
	heap.backing = backing
	if device.buffer_map != nil {
		heap.record = buffer_map_insert(device.buffer_map, u64(backing.address), byte_count, u64(backing.buffer))
		if heap.record == nil {
			device_destroy_backing_buffer(device, backing)
			free(heap, device.allocator, loc)
			return {}, alloc_err(.Heap_Map_Full, byte_count, loc)
		}
	}
	return Gpu_Heap{
		range = {
			cpu = backing.mapped,
			gpu = {
				ptr  = rawptr(uintptr(backing.address)),
				size = byte_count,
			},
		},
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
	device_destroy_backing_buffer(device, heap.owner.backing)
	heap.owner.state = nil
	free(heap.owner, device.allocator, loc)
}

// -----------------------------------------------------------------------------
// Idiomatic Pointer, Slice & Range Casting Helpers
// -----------------------------------------------------------------------------

// Advances `addr` forward by `offset` bytes, reducing `size` accordingly.
ptr_advance :: #force_inline proc(addr: Mem_Ptr, #any_int offset: u64, loc := #caller_location) -> Mem_Ptr {
	assert(offset <= addr.size, "ptr_advance offset exceeds Mem_Ptr size", loc)
	res := addr
	if res.cpu != nil {
		res.cpu = rawptr(uintptr(res.cpu) + uintptr(offset))
	}
	res.gpu.ptr = rawptr(uintptr(res.gpu.ptr) + uintptr(offset))
	res.gpu.size -= offset
	return res
}

// Returns a sub-window `[offset ..< offset + byte_size]` inside `mem`.
mem_subrange :: #force_inline proc(mem: Mem_Ptr, #any_int offset: u64, #any_int byte_size: u64, loc := #caller_location) -> Mem_Ptr {
	assert(offset <= mem.size && byte_size <= mem.size - offset, "mem_subrange exceeds Mem_Ptr bounds", loc)
	res := mem
	if res.cpu != nil {
		res.cpu = rawptr(uintptr(res.cpu) + uintptr(offset))
	}
	res.gpu.ptr = rawptr(uintptr(res.gpu.ptr) + uintptr(offset))
	res.gpu.size = byte_size
	return res
}

// Casts the subrange at `offset` inside `mem` to a typed single-element `Ptr(T)`.
mem_as_ptr :: #force_inline proc(mem: Mem_Ptr, $T: typeid, #any_int offset: u64 = 0, loc := #caller_location) -> Ptr(T) {
	byte_size := u64(size_of(T))
	assert(byte_size > 0, "mem_as_ptr requires a non-zero-sized type", loc)
	assert(offset <= mem.size && byte_size <= mem.size - offset, "mem_as_ptr exceeds Mem_Ptr bounds", loc)
	gpu_addr := uintptr(mem.gpu.ptr) + uintptr(offset)
	assert(gpu_addr % uintptr(align_of(T)) == 0, "mem_as_ptr GPU address is not aligned for T", loc)
	cpu_ptr: ^T = nil
	if mem.cpu != nil {
		cpu_addr := uintptr(mem.cpu) + uintptr(offset)
		assert(cpu_addr % uintptr(align_of(T)) == 0, "mem_as_ptr CPU address is not aligned for T", loc)
		cpu_ptr = (^T)(cpu_addr)
	}
	return Ptr(T){
		cpu = cpu_ptr,
		gpu = {
			ptr  = rawptr(gpu_addr),
			size = byte_size,
		},
	}
}

// Casts the subrange at `offset` inside `mem` to a typed `Slice(T)` of `count` elements.
mem_as_slice :: #force_inline proc(mem: Mem_Ptr, $T: typeid, #any_int count: u64, #any_int offset: u64 = 0, loc := #caller_location) -> Slice(T) {
	el_size := u64(size_of(T))
	assert(el_size > 0, "mem_as_slice requires a non-zero-sized element type", loc)
	assert(count <= max(u64) / el_size, "mem_as_slice byte count overflow", loc)
	byte_size := count * el_size
	assert(offset <= mem.size && byte_size <= mem.size - offset, "mem_as_slice exceeds Mem_Ptr bounds", loc)
	gpu_addr := uintptr(mem.gpu.ptr) + uintptr(offset)
	assert(gpu_addr % uintptr(align_of(T)) == 0, "mem_as_slice GPU address is not aligned for T", loc)
	cpu_slice: []T = nil
	if mem.cpu != nil && count > 0 {
		cpu_addr := uintptr(mem.cpu) + uintptr(offset)
		assert(cpu_addr % uintptr(align_of(T)) == 0, "mem_as_slice CPU address is not aligned for T", loc)
		cpu_slice = slice.from_ptr((^T)(cpu_addr), int(count))
	}
	return Slice(T){
		cpu = cpu_slice,
		gpu = {
			ptr  = rawptr(gpu_addr),
			size = byte_size,
		},
	}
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
	if res.cpu != nil {
		res.cpu = res.cpu[start:end_clean]
	}
	res.gpu.ptr = rawptr(uintptr(res.gpu.ptr) + uintptr(start) * size_of(T))
	res.gpu.size = u64(end_clean - start) * u64(size_of(T))
	return res
}

// Converts the start of `s` into a single-element `Ptr(T)` pointing to element `0`.
slice_to_ptr :: #force_inline proc(s: Slice($T), loc := #caller_location) -> Ptr(T) {
	assert(s.gpu.size >= u64(size_of(T)), "slice_to_ptr requires at least one element", loc)
	return Ptr(T){
		cpu = raw_data(s.cpu) if s.cpu != nil else nil,
		gpu = {
			ptr  = s.gpu.ptr,
			size = u64(size_of(T)),
		},
	}
}
