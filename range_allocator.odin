#+private
package wvk

import "base:intrinsics"
import "base:runtime"

// -----------------------------------------------------------------------------
// O(1) Binned Free-List Range Allocator
// Shared privately between `Heap_Allocator` and `Texture_Allocator`.
// All non-allocating operations are `proc "contextless"` (honest explicit mutation).
// -----------------------------------------------------------------------------

RANGE_UNUSED_NODE   :: max(u32)
RANGE_TOP_BIN_COUNT :: 32
RANGE_BINS_PER_LEAF :: 8
RANGE_LEAF_BIN_COUNT :: RANGE_TOP_BIN_COUNT * RANGE_BINS_PER_LEAF

@(private = "file") RANGE_MANTISSA_BITS  :: 3
@(private = "file") RANGE_MANTISSA_VALUE :: u32(1) << RANGE_MANTISSA_BITS
@(private = "file") RANGE_MANTISSA_MASK  :: RANGE_MANTISSA_VALUE - 1
@(private = "file") RANGE_INVALID_BIN    :: max(u32)

Range :: struct {
	offset: u32,
	token:  u32,
}

RANGE_EMPTY :: Range{offset = RANGE_UNUSED_NODE, token = RANGE_UNUSED_NODE}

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
	if size < RANGE_MANTISSA_VALUE do return size
	mantissa_start_bit := u32(31) - intrinsics.count_leading_zeros(size) - RANGE_MANTISSA_BITS
	return ((mantissa_start_bit + 1) << RANGE_MANTISSA_BITS) | ((size >> mantissa_start_bit) & RANGE_MANTISSA_MASK)
}

@(private = "file")
range_find_lowest_set_bit :: #force_inline proc "contextless" (bits, first_bit: u32) -> u32 {
	if first_bit >= 32 do return RANGE_INVALID_BIN
	masked := bits & (~u32(0) << first_bit)
	return RANGE_INVALID_BIN if masked == 0 else intrinsics.count_trailing_zeros(masked)
}

@(private = "file")
range_allocator_acquire_node :: proc "contextless" (r: ^Range_Allocator, loc := #caller_location) -> u32 {
	assert_contextless(r.free_node_count != 0, "Range_Allocator node pool exhausted", loc)
	r.free_node_count -= 1
	return r.free_nodes[r.free_node_count]
}

@(private = "file")
range_allocator_release_node :: proc "contextless" (r: ^Range_Allocator, node_index: u32, loc := #caller_location) {
	assert_contextless(r.free_node_count < r.node_capacity, "Range_Allocator free node overflow", loc)
	r.nodes[node_index] = RANGE_EMPTY_NODE
	r.free_nodes[r.free_node_count] = node_index
	r.free_node_count += 1
}

@(private = "file")
range_allocator_insert_free_node :: proc "contextless" (r: ^Range_Allocator, node_index: u32) {
	node := &r.nodes[node_index]
	bin_index := range_size_to_bin_round_down(node.size)
	top_bin := bin_index / RANGE_BINS_PER_LEAF
	leaf_bin := bin_index % RANGE_BINS_PER_LEAF

	node.used = false
	node.bin_previous = RANGE_UNUSED_NODE
	node.bin_next = r.bin_indices[bin_index]
	if node.bin_next != RANGE_UNUSED_NODE {
		r.nodes[node.bin_next].bin_previous = node_index
	}
	r.bin_indices[bin_index] = node_index
	r.used_leaf_bins[top_bin] |= u8(u32(1) << leaf_bin)
	r.used_top_bins |= u32(1) << top_bin
}

@(private = "file")
range_allocator_remove_free_node :: proc "contextless" (r: ^Range_Allocator, node_index: u32, loc := #caller_location) {
	node := &r.nodes[node_index]
	assert_contextless(!node.used, "Range_Allocator cannot remove an in-use node from free list", loc)

	if node.bin_previous != RANGE_UNUSED_NODE {
		r.nodes[node.bin_previous].bin_next = node.bin_next
		if node.bin_next != RANGE_UNUSED_NODE {
			r.nodes[node.bin_next].bin_previous = node.bin_previous
		}
	} else {
		bin_index := range_size_to_bin_round_down(node.size)
		top_bin := bin_index / RANGE_BINS_PER_LEAF
		leaf_bin := bin_index % RANGE_BINS_PER_LEAF
		assert_contextless(r.bin_indices[bin_index] == node_index, "Range_Allocator bin head mismatch", loc)
		r.bin_indices[bin_index] = node.bin_next
		if node.bin_next != RANGE_UNUSED_NODE {
			r.nodes[node.bin_next].bin_previous = RANGE_UNUSED_NODE
		} else {
			r.used_leaf_bins[top_bin] &= ~u8(u32(1) << leaf_bin)
			if r.used_leaf_bins[top_bin] == 0 {
				r.used_top_bins &= ~(u32(1) << top_bin)
			}
		}
	}
	node.bin_previous = RANGE_UNUSED_NODE
	node.bin_next = RANGE_UNUSED_NODE
}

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
	if byte_size < allocation_element_size || byte_size / allocation_element_size > u64(max(u32)) {
		return {}, alloc_err(.Incompatible_Placement, byte_size, loc)
	}

	node_capacity := allocation_limit * 2 + 1
	nodes := make([]Range_Node, node_capacity, allocator, loc) or_return
	defer if err != nil do delete(nodes, allocator, loc)
	free_nodes := make([]u32, node_capacity, allocator, loc) or_return

	r := Range_Allocator{
		element_size    = allocation_element_size,
		capacity        = u32(byte_size / allocation_element_size),
		max_allocations = allocation_limit,
		node_capacity   = node_capacity,
		nodes           = nodes,
		free_nodes      = free_nodes,
		allocator       = allocator,
	}
	range_allocator_reset(&r, loc)
	return r, nil
}

range_allocator_destroy :: proc(r: ^Range_Allocator, loc := #caller_location) {
	if r == nil do return
	delete(r.nodes, r.allocator, loc)
	delete(r.free_nodes, r.allocator, loc)
	r^ = {}
}

range_allocator_reset :: proc "contextless" (r: ^Range_Allocator, loc := #caller_location) {
	if len(r.nodes) == 0 do return
	assert_contextless(len(r.free_nodes) > 0 && r.capacity != 0 && r.max_allocations != 0, "Range_Allocator is uninitialized", loc)

	r.allocation_count = 0
	r.free_node_count = r.node_capacity
	r.used_top_bins = 0
	r.used_leaf_bins = {}
	for &b in r.bin_indices do b = RANGE_UNUSED_NODE
	for i: u32 = 0; i < r.node_capacity; i += 1 {
		r.nodes[i] = RANGE_EMPTY_NODE
		r.free_nodes[i] = i
	}
	node_index := range_allocator_acquire_node(r, loc)
	r.nodes[node_index].size = r.capacity
	range_allocator_insert_free_node(r, node_index)
}

range_allocator_allocate :: proc "contextless" (r: ^Range_Allocator, byte_size: u64, loc := #caller_location) -> Range {
	assert_contextless(byte_size != 0, "Range_Allocator byte_size must be non-zero", loc)
	if len(r.nodes) == 0 || r.allocation_count == r.max_allocations do return RANGE_EMPTY

	requested_elements := 1 + (byte_size - 1) / r.element_size
	if requested_elements > u64(r.capacity) do return RANGE_EMPTY

	size := u32(requested_elements)
	approx_bin := range_size_to_bin_round_down(size)
	node_index := r.bin_indices[approx_bin]
	for node_index != RANGE_UNUSED_NODE && r.nodes[node_index].size < size {
		node_index = r.nodes[node_index].bin_next
	}

	if node_index == RANGE_UNUSED_NODE {
		min_bin := approx_bin + 1
		top_bin := min_bin / RANGE_BINS_PER_LEAF
		leaf_bin := range_find_lowest_set_bit(u32(r.used_leaf_bins[top_bin]), min_bin % RANGE_BINS_PER_LEAF) if top_bin < RANGE_TOP_BIN_COUNT else RANGE_INVALID_BIN
		if leaf_bin == RANGE_INVALID_BIN {
			top_bin = range_find_lowest_set_bit(r.used_top_bins, top_bin + 1)
			if top_bin == RANGE_INVALID_BIN do return RANGE_EMPTY
			leaf_bin = intrinsics.count_trailing_zeros(u32(r.used_leaf_bins[top_bin]))
		}
		node_index = r.bin_indices[top_bin * RANGE_BINS_PER_LEAF + leaf_bin]
	}

	node := &r.nodes[node_index]
	original_size := node.size
	original_next := node.neighbor_next
	assert_contextless(original_size >= size, "Range_Allocator selected block smaller than request", loc)
	range_allocator_remove_free_node(r, node_index, loc)

	node.size = size
	node.used = true
	r.allocation_count += 1

	if original_size != size {
		rem_idx := range_allocator_acquire_node(r, loc)
		rem := &r.nodes[rem_idx]
		rem.offset = node.offset + size
		rem.size = original_size - size
		rem.neighbor_previous = node_index
		rem.neighbor_next = original_next
		if original_next != RANGE_UNUSED_NODE {
			r.nodes[original_next].neighbor_previous = rem_idx
		}
		node.neighbor_next = rem_idx
		range_allocator_insert_free_node(r, rem_idx)
	}
	return {offset = node.offset, token = node_index}
}

range_allocator_free :: proc "contextless" (r: ^Range_Allocator, token: u32, loc := #caller_location) {
	assert_contextless(len(r.nodes) > 0 && token < r.node_capacity, "Range_Allocator invalid allocation token", loc)
	node := &r.nodes[token]
	assert_contextless(node.used, "Range_Allocator double free detected", loc)

	if prev := node.neighbor_previous; prev != RANGE_UNUSED_NODE && !r.nodes[prev].used {
		p := r.nodes[prev]
		range_allocator_remove_free_node(r, prev, loc)
		node.offset = p.offset
		node.size += p.size
		node.neighbor_previous = p.neighbor_previous
		range_allocator_release_node(r, prev, loc)
	}
	if next := node.neighbor_next; next != RANGE_UNUSED_NODE && !r.nodes[next].used {
		n := r.nodes[next]
		range_allocator_remove_free_node(r, next, loc)
		node.size += n.size
		node.neighbor_next = n.neighbor_next
		range_allocator_release_node(r, next, loc)
	}
	if node.neighbor_previous != RANGE_UNUSED_NODE do r.nodes[node.neighbor_previous].neighbor_next = token
	if node.neighbor_next != RANGE_UNUSED_NODE     do r.nodes[node.neighbor_next].neighbor_previous = token

	range_allocator_insert_free_node(r, token)
	r.allocation_count -= 1
}
