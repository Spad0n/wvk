package wvk

// Fixed 16-byte alignment used for every suballocation returned by `Heap_Allocator`.
HEAP_ALLOCATOR_ALIGNMENT :: 16

// Maximum total byte span supported by a single `Heap_Allocator` (`u64(max(u32)) * 16`, ~64 GiB).
HEAP_ALLOCATOR_MAXIMUM_SIZE :: u64(max(u32)) * HEAP_ALLOCATOR_ALIGNMENT

// Maximum number of concurrent live allocations supported by `Heap_Allocator` / `Texture_Allocator`.
HEAP_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT :: (max(u32) - 1) / 2

// Sentinel token stored in an empty / failed / freed heap allocation.
HEAP_ALLOCATION_INVALID_TOKEN :: max(u32)

// Raw untyped suballocation returned by `heap_allocate(alloc, byte_size)`, embedding `Mem_Ptr`.
Heap_Mem :: struct {
	using mem: Mem_Ptr,
	token:     u32,
}

// Single-element typed suballocation returned by `heap_allocate(alloc, T)`, embedding `Ptr(T)`.
Heap_Ptr :: struct($T: typeid) {
	using data: Ptr(T),
	token:      u32,
}

// Typed slice suballocation returned by `heap_allocate(alloc, T, count)`, embedding `Slice(T)`.
Heap_Slice :: struct($T: typeid) {
	using data: Slice(T),
	token:      u32,
}

/*
Reusable, O(1) binned free-list suballocator with coalescing over a 16-byte-aligned `Mem_Ptr`
(backed by `Range_Allocator` in `range_allocator.odin`).

Not thread-safe: externally synchronize calls to `heap_allocate`, `heap_free`, `heap_reset`,
and `heap_allocator_destroy`. Always call `heap_allocator_destroy` when finished to release
the allocator's internal CPU metadata slices.
*/
Heap_Allocator :: struct {
	storage: Mem_Ptr,
	ranges:  Range_Allocator,
}

/*
Initializes a `Heap_Allocator` over `storage` supporting up to `max_allocations` concurrent
live allocations.

`storage` must expose at least one non-nil pointer (`cpu` or `ptr`), align every exposed pointer
to `HEAP_ALLOCATOR_ALIGNMENT` (16 bytes), and have `size` in
`HEAP_ALLOCATOR_ALIGNMENT..HEAP_ALLOCATOR_MAXIMUM_SIZE`.
*/
heap_allocator_init :: proc(
	storage: Mem_Ptr,
	max_allocations: u32,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: Heap_Allocator, err: Error) {
	assert(storage.cpu != nil || storage.ptr != nil, "heap_allocator_init requires at least one non-nil cpu or gpu pointer", loc)
	if storage.size == 0 do return {}, alloc_err(.Zero_Size, 0, loc)
	if storage.size < HEAP_ALLOCATOR_ALIGNMENT || storage.size > HEAP_ALLOCATOR_MAXIMUM_SIZE {
		return {}, alloc_err(.Incompatible_Placement, storage.size, loc)
	}
	assert(
		(storage.cpu == nil || uintptr(storage.cpu) % HEAP_ALLOCATOR_ALIGNMENT == 0) &&
		(storage.ptr == nil || uintptr(storage.ptr) % HEAP_ALLOCATOR_ALIGNMENT == 0),
		"heap_allocator_init storage pointers must be 16-byte aligned",
		loc,
	)
	ranges := range_allocator_init(storage.size, max_allocations, HEAP_ALLOCATOR_ALIGNMENT, allocator, loc) or_return
	return {storage = storage, ranges = ranges}, nil
}

// Frees internal CPU metadata owned by `alloc` and zeroes `alloc^`. Does not destroy the backing `Gpu_Heap`.
heap_allocator_destroy :: proc(alloc: ^Heap_Allocator, loc := #caller_location) {
	if alloc == nil do return
	range_allocator_destroy(&alloc.ranges, loc)
	alloc^ = {}
}

@(private = "file")
heap_allocate_bytes :: proc(alloc: ^Heap_Allocator, #any_int byte_size: u64, loc := #caller_location) -> (Heap_Mem, Error) {
	assert(alloc != nil, "heap_allocate called with a null Heap_Allocator", loc)
	if byte_size == 0 do return {token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Zero_Size, 0, loc)
	allocation := range_allocator_allocate(&alloc.ranges, byte_size, loc)
	if allocation.offset == RANGE_UNUSED_NODE {
		return {token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Out_Of_Space, byte_size, loc)
	}
	return {
		mem   = mem_subrange(alloc.storage, u64(allocation.offset) * alloc.ranges.element_size, byte_size, loc),
		token = allocation.token,
	}, nil
}

@(private = "file")
heap_allocate_ptr :: proc(alloc: ^Heap_Allocator, $T: typeid, loc := #caller_location) -> (Heap_Ptr(T), Error) {
	#assert(size_of(T) > 0 && align_of(T) <= HEAP_ALLOCATOR_ALIGNMENT)
	raw, err := heap_allocate_bytes(alloc, u64(size_of(T)), loc)
	if err != nil do return {token = HEAP_ALLOCATION_INVALID_TOKEN}, err
	return {data = mem_as_ptr(raw.mem, T, 0, loc), token = raw.token}, nil
}

@(private = "file")
heap_allocate_slice :: proc(alloc: ^Heap_Allocator, $T: typeid, #any_int count: u64, loc := #caller_location) -> (Heap_Slice(T), Error) {
	#assert(size_of(T) > 0 && align_of(T) <= HEAP_ALLOCATOR_ALIGNMENT)
	if count == 0 do return {token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Zero_Size, 0, loc)
	el_size := u64(size_of(T))
	if count > max(u64) / el_size do return {token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Out_Of_Space, max(u64), loc)
	raw, err := heap_allocate_bytes(alloc, count * el_size, loc)
	if err != nil do return {token = HEAP_ALLOCATION_INVALID_TOKEN}, err
	return {data = mem_as_slice(raw.mem, T, count, 0, loc), token = raw.token}, nil
}

/*
Suballocates from `alloc`, accepting:
- `(alloc, byte_size)` -> `(Heap_Mem, Error)`
- `(alloc, T)` -> `(Heap_Ptr(T), Error)`
- `(alloc, T, count)` -> `(Heap_Slice(T), Error)`
*/
heap_allocate :: proc {
	heap_allocate_bytes,
	heap_allocate_ptr,
	heap_allocate_slice,
}

@(private = "file")
heap_free_impl :: proc(alloc: ^Heap_Allocator, allocation: ^$A, loc := #caller_location) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN do return
	assert(alloc != nil, "heap_free called with a null Heap_Allocator", loc)
	range_allocator_free(&alloc.ranges, allocation.token, loc)
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
}

@(private = "file") heap_free_mem   :: proc(alloc: ^Heap_Allocator, a: ^Heap_Mem, loc := #caller_location)       { heap_free_impl(alloc, a, loc) }
@(private = "file") heap_free_ptr   :: proc(alloc: ^Heap_Allocator, a: ^Heap_Ptr($T), loc := #caller_location)   { heap_free_impl(alloc, a, loc) }
@(private = "file") heap_free_slice :: proc(alloc: ^Heap_Allocator, a: ^Heap_Slice($T), loc := #caller_location) { heap_free_impl(alloc, a, loc) }

// Frees any `Heap_Mem`, `Heap_Ptr(T)`, or `Heap_Slice(T)` by pointer and invalidates its token.
heap_free :: proc {
	heap_free_mem,
	heap_free_ptr,
	heap_free_slice,
}

// Resets `alloc` so its entire backing range is free again, invalidating every prior allocation.
heap_reset :: proc(alloc: ^Heap_Allocator, loc := #caller_location) {
	if alloc == nil do return
	range_allocator_reset(&alloc.ranges, loc)
}
