package wvk

import "core:sync"

// Fixed 16-byte alignment used for every suballocation returned by `Bump_Allocator`.
BUMP_ALLOCATOR_ALIGNMENT :: 16

/*
Linear, fixed-16-byte-aligned GPU/CPU suballocator over a `Mem_Ptr` (such as `Gpu_Heap.range` or a
per-frame subrange produced by `mem_subrange`).

The allocator does not grow and does not wrap like a ring buffer. Reclaim storage with
`bump_reset` only after all GPU submissions referencing prior allocations have completed.
*/
Bump_Allocator :: struct {
	range:  Mem_Ptr, // Backing memory range (`cpu` may be `nil` for `.Gpu_Only` heaps).
	offset: u64,     // Current byte offset into `range`.
}

/*
Suballocates `byte_size` raw bytes (16-byte aligned) from `alloc`, returning a `Mem_Ptr`.

Returns `Allocation_Error{.Zero_Size}` if `byte_size == 0`, or `Allocation_Error{.Out_Of_Space}`
if the remaining space in `alloc.range` is insufficient.
Not thread-safe: use `bump_allocate_atomic` when multiple threads share one allocator.
*/
bump_allocate_bytes :: proc(
	alloc: ^Bump_Allocator,
	#any_int byte_size: u64,
	loc := #caller_location,
) -> (res: Mem_Ptr, err: Error) {
	assert(alloc != nil, "bump_allocate called with a null Bump_Allocator", loc)
	if byte_size == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}
	assert(alloc.offset <= alloc.range.size, "Bump_Allocator offset exceeds range size", loc)
	remaining := alloc.range.size - alloc.offset
	if byte_size > remaining {
		return {}, alloc_err(.Out_Of_Space, byte_size, loc)
	}

	allocation_offset := alloc.offset
	aligned_size := (byte_size + BUMP_ALLOCATOR_ALIGNMENT - 1) & ~u64(BUMP_ALLOCATOR_ALIGNMENT - 1)
	alloc.offset = allocation_offset + min(aligned_size, remaining)
	return mem_subrange(alloc.range, allocation_offset, byte_size, loc), nil
}

// Suballocates a single 16-byte-aligned `Ptr(T)` from `alloc`.
bump_allocate_ptr :: proc(
	alloc: ^Bump_Allocator,
	$T: typeid,
	loc := #caller_location,
) -> (res: Ptr(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= BUMP_ALLOCATOR_ALIGNMENT)
	raw := bump_allocate_bytes(alloc, u64(size_of(T)), loc) or_return
	return mem_as_ptr(raw, T, 0, loc), nil
}

// Suballocates a 16-byte-aligned `Slice(T)` of `count` elements from `alloc`.
bump_allocate_slice :: proc(
	alloc: ^Bump_Allocator,
	$T: typeid,
	#any_int count: u64,
	loc := #caller_location,
) -> (res: Slice(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= BUMP_ALLOCATOR_ALIGNMENT)
	if count == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}
	el_size := u64(size_of(T))
	if count > max(u64) / el_size {
		return {}, alloc_err(.Out_Of_Space, max(u64), loc)
	}
	raw := bump_allocate_bytes(alloc, count * el_size, loc) or_return
	return mem_as_slice(raw, T, count, 0, loc), nil
}

/*
Suballocates from `alloc`, accepting:
- `(alloc, byte_size)` -> `(Mem_Ptr, Error)`
- `(alloc, T)` -> `(Ptr(T), Error)`
- `(alloc, T, count)` -> `(Slice(T), Error)`
*/
bump_allocate :: proc {
	bump_allocate_bytes,
	bump_allocate_ptr,
	bump_allocate_slice,
}

/*
Lock-free, relaxed-atomic variant of `bump_allocate_bytes` safe to call concurrently from multiple
worker threads sharing `alloc`.

Workers can reserve large `Mem_Ptr` chunks atomically and run a thread-local `Bump_Allocator` over
each chunk. Must not overlap non-atomic `bump_allocate` or `bump_reset` on the same `alloc`.
*/
bump_allocate_bytes_atomic :: proc(
	alloc: ^Bump_Allocator,
	#any_int byte_size: u64,
	loc := #caller_location,
) -> (res: Mem_Ptr, err: Error) {
	assert(alloc != nil, "bump_allocate_atomic called with a null Bump_Allocator", loc)
	if byte_size == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}

	allocation_offset := sync.atomic_load_explicit(&alloc.offset, .Relaxed)
	for {
		remaining := alloc.range.size - allocation_offset
		if byte_size > remaining {
			return {}, alloc_err(.Out_Of_Space, byte_size, loc)
		}

		aligned_size := (byte_size + BUMP_ALLOCATOR_ALIGNMENT - 1) & ~u64(BUMP_ALLOCATOR_ALIGNMENT - 1)
		next_offset := allocation_offset + min(aligned_size, remaining)

		if prev, ok := sync.atomic_compare_exchange_weak_explicit(
			&alloc.offset,
			allocation_offset,
			next_offset,
			.Relaxed,
			.Relaxed,
		); ok {
			return mem_subrange(alloc.range, allocation_offset, byte_size, loc), nil
		} else {
			allocation_offset = prev
		}
	}
}

// Lock-free atomic variant of `bump_allocate_ptr`.
bump_allocate_ptr_atomic :: proc(
	alloc: ^Bump_Allocator,
	$T: typeid,
	loc := #caller_location,
) -> (res: Ptr(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= BUMP_ALLOCATOR_ALIGNMENT)
	raw := bump_allocate_bytes_atomic(alloc, u64(size_of(T)), loc) or_return
	return mem_as_ptr(raw, T, 0, loc), nil
}

// Lock-free atomic variant of `bump_allocate_slice`.
bump_allocate_slice_atomic :: proc(
	alloc: ^Bump_Allocator,
	$T: typeid,
	#any_int count: u64,
	loc := #caller_location,
) -> (res: Slice(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= BUMP_ALLOCATOR_ALIGNMENT)
	if count == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}
	el_size := u64(size_of(T))
	if count > max(u64) / el_size {
		return {}, alloc_err(.Out_Of_Space, max(u64), loc)
	}
	raw := bump_allocate_bytes_atomic(alloc, count * el_size, loc) or_return
	return mem_as_slice(raw, T, count, 0, loc), nil
}

/*
Lock-free atomic suballocation from `alloc`, accepting:
- `(alloc, byte_size)` -> `(Mem_Ptr, Error)`
- `(alloc, T)` -> `(Ptr(T), Error)`
- `(alloc, T, count)` -> `(Slice(T), Error)`
*/
bump_allocate_atomic :: proc {
	bump_allocate_bytes_atomic,
	bump_allocate_ptr_atomic,
	bump_allocate_slice_atomic,
}

/*
Resets `alloc.offset` back to `0` so the backing range can be reused.

Requires exclusive access to `alloc`. Only call after all GPU submissions that read from previous
allocations in `alloc.range` have completed (via `wait_timeline` or `wait_idle`).
*/
bump_reset :: proc(alloc: ^Bump_Allocator, loc := #caller_location) {
	assert(alloc != nil, "bump_reset called with a null Bump_Allocator", loc)
	alloc.offset = 0
}
