package wvk

import "base:intrinsics"
import "base:runtime"

// Fixed 16-byte alignment used for every suballocation returned by `Heap_Allocator`.
HEAP_ALLOCATOR_ALIGNMENT :: 16

// Maximum total byte span supported by a single `Heap_Allocator` (`u64(max(u32)) * 16`, ~64 GiB).
HEAP_ALLOCATOR_MAXIMUM_SIZE :: u64(max(u32)) * HEAP_ALLOCATOR_ALIGNMENT

// Maximum number of concurrent live allocations supported by `Heap_Allocator` / `Texture_Allocator`.
HEAP_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT :: (max(u32) - 1) / 2

// Sentinel token stored in an empty / failed / freed heap allocation.
HEAP_ALLOCATION_INVALID_TOKEN :: max(u32)

// -----------------------------------------------------------------------------
// Internal O(1) Binned Free-List Range Allocator
// (Shared package-privately between `Heap_Allocator` and `Texture_Allocator`.)
// -----------------------------------------------------------------------------

@(private = "package")
RANGE_UNUSED_NODE :: max(u32)
@(private = "package")
RANGE_TOP_BIN_COUNT :: 32
@(private = "package")
RANGE_BINS_PER_LEAF :: 8
@(private = "package")
RANGE_LEAF_BIN_COUNT :: RANGE_TOP_BIN_COUNT * RANGE_BINS_PER_LEAF

@(private = "file")
RANGE_MANTISSA_BITS :: 3
@(private = "file")
RANGE_MANTISSA_VALUE :: u32(1) << RANGE_MANTISSA_BITS
@(private = "file")
RANGE_MANTISSA_MASK :: RANGE_MANTISSA_VALUE - 1
@(private = "file")
RANGE_INVALID_BIN :: max(u32)

@(private = "package")
Range :: struct {
	offset: u32,
	token:  u32,
}

@(private = "package")
RANGE_EMPTY :: Range{
	offset = RANGE_UNUSED_NODE,
	token  = RANGE_UNUSED_NODE,
}

@(private = "package")
Range_Node :: struct {
	offset:            u32,
	size:              u32,
	bin_previous:      u32,
	bin_next:          u32,
	neighbor_previous: u32,
	neighbor_next:     u32,
	used:              bool,
}

@(private = "file")
RANGE_EMPTY_NODE :: Range_Node{
	bin_previous      = RANGE_UNUSED_NODE,
	bin_next          = RANGE_UNUSED_NODE,
	neighbor_previous = RANGE_UNUSED_NODE,
	neighbor_next     = RANGE_UNUSED_NODE,
}

@(private = "package")
Range_Allocator :: struct {
	element_size:     u64,
	capacity:         u32,
	max_allocations:  u32,
	allocation_count: u32,
	node_capacity:    u32,
	free_node_count:  u32,
	used_top_bins:    u32,
	used_leaf_bins:   [RANGE_TOP_BIN_COUNT]u8,
	bin_indices:      [RANGE_LEAF_BIN_COUNT]u32,
	nodes:            []Range_Node,
	free_nodes:       []u32,
	allocator:        runtime.Allocator,
}

@(private = "file")
range_size_to_bin_round_down :: #force_inline proc "contextless" (size: u32) -> u32 {
	if size < RANGE_MANTISSA_VALUE {
		return size
	}
	mantissa_start_bit := u32(31) - intrinsics.count_leading_zeros(size) - RANGE_MANTISSA_BITS
	return ((mantissa_start_bit + 1) << RANGE_MANTISSA_BITS) | ((size >> mantissa_start_bit) & RANGE_MANTISSA_MASK)
}

@(private = "file")
range_find_lowest_set_bit :: #force_inline proc "contextless" (bits: u32, first_bit: u32) -> u32 {
	if first_bit >= 32 {
		return RANGE_INVALID_BIN
	}
	masked := bits & (~u32(0) << first_bit)
	return RANGE_INVALID_BIN if masked == 0 else intrinsics.count_trailing_zeros(masked)
}

@(private = "file")
range_allocator_acquire_node :: proc(r: ^Range_Allocator, loc := #caller_location) -> u32 {
	assert(r.free_node_count != 0, "Range_Allocator node pool exhausted", loc)
	r.free_node_count -= 1
	return r.free_nodes[r.free_node_count]
}

@(private = "file")
range_allocator_release_node :: proc(r: ^Range_Allocator, node_index: u32, loc := #caller_location) {
	assert(r.free_node_count < r.node_capacity, "Range_Allocator free node overflow", loc)
	r.nodes[node_index] = RANGE_EMPTY_NODE
	r.free_nodes[r.free_node_count] = node_index
	r.free_node_count += 1
}

@(private = "file")
range_allocator_insert_free_node :: proc(r: ^Range_Allocator, node_index: u32) {
	node := &r.nodes[node_index]
	bin_index := range_size_to_bin_round_down(node.size)
	top_bin_index := bin_index / RANGE_BINS_PER_LEAF
	leaf_bin_index := bin_index % RANGE_BINS_PER_LEAF

	node.used = false
	node.bin_previous = RANGE_UNUSED_NODE
	node.bin_next = r.bin_indices[bin_index]
	if node.bin_next != RANGE_UNUSED_NODE {
		r.nodes[node.bin_next].bin_previous = node_index
	}
	r.bin_indices[bin_index] = node_index
	r.used_leaf_bins[top_bin_index] |= u8(u32(1) << leaf_bin_index)
	r.used_top_bins |= u32(1) << top_bin_index
}

@(private = "file")
range_allocator_remove_free_node :: proc(r: ^Range_Allocator, node_index: u32, loc := #caller_location) {
	node := &r.nodes[node_index]
	assert(!node.used, "Range_Allocator cannot remove an in-use node from free list", loc)

	if node.bin_previous != RANGE_UNUSED_NODE {
		r.nodes[node.bin_previous].bin_next = node.bin_next
		if node.bin_next != RANGE_UNUSED_NODE {
			r.nodes[node.bin_next].bin_previous = node.bin_previous
		}
	} else {
		bin_index := range_size_to_bin_round_down(node.size)
		top_bin_index := bin_index / RANGE_BINS_PER_LEAF
		leaf_bin_index := bin_index % RANGE_BINS_PER_LEAF

		assert(r.bin_indices[bin_index] == node_index, "Range_Allocator bin head mismatch", loc)
		r.bin_indices[bin_index] = node.bin_next
		if node.bin_next != RANGE_UNUSED_NODE {
			r.nodes[node.bin_next].bin_previous = RANGE_UNUSED_NODE
		} else {
			r.used_leaf_bins[top_bin_index] &= ~u8(u32(1) << leaf_bin_index)
			if r.used_leaf_bins[top_bin_index] == 0 {
				r.used_top_bins &= ~(u32(1) << top_bin_index)
			}
		}
	}

	node.bin_previous = RANGE_UNUSED_NODE
	node.bin_next = RANGE_UNUSED_NODE
}

@(private = "package")
range_allocator_init :: proc(
	byte_size: u64,
	allocation_limit: u32,
	allocation_element_size: u64,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: Range_Allocator, err: Error) {
	assert(
		allocation_element_size != 0 && (allocation_element_size & (allocation_element_size - 1)) == 0,
		"Range_Allocator element_size must be a non-zero power of two",
		loc,
	)
	assert(
		allocation_limit != 0 && allocation_limit <= HEAP_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT,
		"Range_Allocator allocation_limit out of range",
		loc,
	)
	if byte_size < allocation_element_size {
		return {}, alloc_err(.Incompatible_Placement, byte_size, loc)
	}
	element_capacity := byte_size / allocation_element_size
	if element_capacity > u64(max(u32)) {
		return {}, alloc_err(.Incompatible_Placement, byte_size, loc)
	}

	node_capacity := allocation_limit * 2 + 1
	nodes := make([]Range_Node, node_capacity, allocator, loc) or_return
	free_nodes, free_err := make([]u32, node_capacity, allocator, loc)
	if free_err != nil {
		delete(nodes, allocator, loc)
		return {}, free_err
	}

	r := Range_Allocator{
		element_size    = allocation_element_size,
		capacity        = u32(element_capacity),
		max_allocations = allocation_limit,
		node_capacity   = node_capacity,
		nodes           = nodes,
		free_nodes      = free_nodes,
		allocator       = allocator,
	}
	range_allocator_reset(&r, loc)
	return r, nil
}

@(private = "package")
range_allocator_destroy :: proc(r: ^Range_Allocator, loc := #caller_location) {
	if r == nil do return
	delete(r.nodes, r.allocator, loc)
	delete(r.free_nodes, r.allocator, loc)
	r^ = {}
}

@(private = "package")
range_allocator_reset :: proc(r: ^Range_Allocator, loc := #caller_location) {
	if len(r.nodes) == 0 do return
	assert(len(r.free_nodes) > 0 && r.capacity != 0 && r.max_allocations != 0, "Range_Allocator is uninitialized", loc)

	r.allocation_count = 0
	r.free_node_count = r.node_capacity
	r.used_top_bins = 0
	r.used_leaf_bins = {}
	for i in 0 ..< RANGE_LEAF_BIN_COUNT {
		r.bin_indices[i] = RANGE_UNUSED_NODE
	}
	for i: u32 = 0; i < r.node_capacity; i += 1 {
		r.nodes[i] = RANGE_EMPTY_NODE
		r.free_nodes[i] = i
	}

	node_index := range_allocator_acquire_node(r, loc)
	r.nodes[node_index].size = r.capacity
	range_allocator_insert_free_node(r, node_index)
}

@(private = "package")
range_allocator_allocate :: proc(r: ^Range_Allocator, byte_size: u64, loc := #caller_location) -> Range {
	assert(byte_size != 0, "Range_Allocator byte_size must be non-zero", loc)
	if len(r.nodes) == 0 || r.allocation_count == r.max_allocations {
		return RANGE_EMPTY
	}

	requested_elements := 1 + (byte_size - 1) / r.element_size
	if requested_elements > u64(r.capacity) {
		return RANGE_EMPTY
	}
	size := u32(requested_elements)
	approximate_bin_index := range_size_to_bin_round_down(size)
	node_index := r.bin_indices[approximate_bin_index]
	for node_index != RANGE_UNUSED_NODE && r.nodes[node_index].size < size {
		node_index = r.nodes[node_index].bin_next
	}

	if node_index == RANGE_UNUSED_NODE {
		minimum_bin_index := approximate_bin_index + 1
		top_bin_index := minimum_bin_index / RANGE_BINS_PER_LEAF
		leaf_bin_index := RANGE_INVALID_BIN
		if top_bin_index < RANGE_TOP_BIN_COUNT {
			leaf_bin_index = range_find_lowest_set_bit(u32(r.used_leaf_bins[top_bin_index]), minimum_bin_index % RANGE_BINS_PER_LEAF)
		}

		if leaf_bin_index == RANGE_INVALID_BIN {
			top_bin_index = range_find_lowest_set_bit(r.used_top_bins, top_bin_index + 1)
			if top_bin_index == RANGE_INVALID_BIN {
				return RANGE_EMPTY
			}
			leaf_bin_index = intrinsics.count_trailing_zeros(u32(r.used_leaf_bins[top_bin_index]))
		}
		node_index = r.bin_indices[top_bin_index * RANGE_BINS_PER_LEAF + leaf_bin_index]
	}

	node := &r.nodes[node_index]
	original_size := node.size
	original_next_neighbor := node.neighbor_next
	assert(original_size >= size, "Range_Allocator selected block smaller than request", loc)
	range_allocator_remove_free_node(r, node_index, loc)

	node.size = size
	node.used = true
	r.allocation_count += 1

	if original_size != size {
		remainder_index := range_allocator_acquire_node(r, loc)
		remainder := &r.nodes[remainder_index]
		remainder.offset = node.offset + size
		remainder.size = original_size - size
		remainder.neighbor_previous = node_index
		remainder.neighbor_next = original_next_neighbor
		if original_next_neighbor != RANGE_UNUSED_NODE {
			r.nodes[original_next_neighbor].neighbor_previous = remainder_index
		}
		node.neighbor_next = remainder_index
		range_allocator_insert_free_node(r, remainder_index)
	}

	return {offset = node.offset, token = node_index}
}

@(private = "package")
range_allocator_free :: proc(r: ^Range_Allocator, token: u32, loc := #caller_location) {
	assert(len(r.nodes) > 0 && token < r.node_capacity, "Range_Allocator invalid allocation token", loc)
	node := &r.nodes[token]
	assert(node.used, "Range_Allocator double free detected", loc)

	if node.neighbor_previous != RANGE_UNUSED_NODE && !r.nodes[node.neighbor_previous].used {
		previous_index := node.neighbor_previous
		previous := r.nodes[previous_index]
		range_allocator_remove_free_node(r, previous_index, loc)
		node.offset = previous.offset
		node.size += previous.size
		node.neighbor_previous = previous.neighbor_previous
		range_allocator_release_node(r, previous_index, loc)
	}

	if node.neighbor_next != RANGE_UNUSED_NODE && !r.nodes[node.neighbor_next].used {
		next_index := node.neighbor_next
		next := r.nodes[next_index]
		range_allocator_remove_free_node(r, next_index, loc)
		node.size += next.size
		node.neighbor_next = next.neighbor_next
		range_allocator_release_node(r, next_index, loc)
	}

	if node.neighbor_previous != RANGE_UNUSED_NODE {
		r.nodes[node.neighbor_previous].neighbor_next = token
	}
	if node.neighbor_next != RANGE_UNUSED_NODE {
		r.nodes[node.neighbor_next].neighbor_previous = token
	}

	range_allocator_insert_free_node(r, token)
	r.allocation_count -= 1
}

// -----------------------------------------------------------------------------
// Public Heap_Allocator API
// -----------------------------------------------------------------------------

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
(such as `Gpu_Heap.range` or a subrange of it).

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
	if storage.size == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}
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
	return Heap_Allocator{
		storage = storage,
		ranges  = ranges,
	}, nil
}

// Frees internal CPU metadata owned by `alloc` and zeroes `alloc^`. Does not destroy the backing `Gpu_Heap`.
heap_allocator_destroy :: proc(alloc: ^Heap_Allocator, loc := #caller_location) {
	if alloc == nil do return
	range_allocator_destroy(&alloc.ranges, loc)
	alloc^ = {}
}

// Suballocates `byte_size` raw bytes (16-byte aligned) from `alloc`.
heap_allocate_bytes :: proc(
	alloc: ^Heap_Allocator,
	#any_int byte_size: u64,
	loc := #caller_location,
) -> (res: Heap_Mem, err: Error) {
	assert(alloc != nil, "heap_allocate called with a null Heap_Allocator", loc)
	if byte_size == 0 {
		return Heap_Mem{token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Zero_Size, 0, loc)
	}
	allocation := range_allocator_allocate(&alloc.ranges, byte_size, loc)
	if allocation.offset == RANGE_UNUSED_NODE {
		return Heap_Mem{token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Out_Of_Space, byte_size, loc)
	}
	byte_offset := u64(allocation.offset) * alloc.ranges.element_size
	return Heap_Mem{
		mem   = mem_subrange(alloc.storage, byte_offset, byte_size, loc),
		token = allocation.token,
	}, nil
}

// Suballocates a single 16-byte-aligned `Heap_Ptr(T)` from `alloc`.
heap_allocate_ptr :: proc(
	alloc: ^Heap_Allocator,
	$T: typeid,
	loc := #caller_location,
) -> (res: Heap_Ptr(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= HEAP_ALLOCATOR_ALIGNMENT)
	raw, raw_err := heap_allocate_bytes(alloc, u64(size_of(T)), loc)
	if raw_err != nil {
		return Heap_Ptr(T){token = HEAP_ALLOCATION_INVALID_TOKEN}, raw_err
	}
	return Heap_Ptr(T){
		data  = mem_as_ptr(raw.mem, T, 0, loc),
		token = raw.token,
	}, nil
}

// Suballocates a 16-byte-aligned `Heap_Slice(T)` of `count` elements from `alloc`.
heap_allocate_slice :: proc(
	alloc: ^Heap_Allocator,
	$T: typeid,
	#any_int count: u64,
	loc := #caller_location,
) -> (res: Heap_Slice(T), err: Error) {
	#assert(size_of(T) > 0)
	#assert(align_of(T) <= HEAP_ALLOCATOR_ALIGNMENT)
	if count == 0 {
		return Heap_Slice(T){token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Zero_Size, 0, loc)
	}
	el_size := u64(size_of(T))
	if count > max(u64) / el_size {
		return Heap_Slice(T){token = HEAP_ALLOCATION_INVALID_TOKEN}, alloc_err(.Out_Of_Space, max(u64), loc)
	}
	raw, raw_err := heap_allocate_bytes(alloc, count * el_size, loc)
	if raw_err != nil {
		return Heap_Slice(T){token = HEAP_ALLOCATION_INVALID_TOKEN}, raw_err
	}
	return Heap_Slice(T){
		data  = mem_as_slice(raw.mem, T, count, 0, loc),
		token = raw.token,
	}, nil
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

// Returns a `Heap_Mem` back to `alloc`, coalesces adjacent free blocks, and clears `allocation^`.
heap_free_mem :: proc(alloc: ^Heap_Allocator, allocation: ^Heap_Mem, loc := #caller_location) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	assert(alloc != nil, "heap_free called with a null Heap_Allocator", loc)
	range_allocator_free(&alloc.ranges, allocation.token, loc)
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
}

// Returns a `Heap_Ptr(T)` back to `alloc`, coalesces adjacent free blocks, and clears `allocation^`.
heap_free_ptr :: proc(alloc: ^Heap_Allocator, allocation: ^Heap_Ptr($T), loc := #caller_location) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	assert(alloc != nil, "heap_free called with a null Heap_Allocator", loc)
	range_allocator_free(&alloc.ranges, allocation.token, loc)
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
}

// Returns a `Heap_Slice(T)` back to `alloc`, coalesces adjacent free blocks, and clears `allocation^`.
heap_free_slice :: proc(alloc: ^Heap_Allocator, allocation: ^Heap_Slice($T), loc := #caller_location) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	assert(alloc != nil, "heap_free called with a null Heap_Allocator", loc)
	range_allocator_free(&alloc.ranges, allocation.token, loc)
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
}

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
