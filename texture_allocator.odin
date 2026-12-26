package wvk

// Maximum number of concurrent live textures supported by `Texture_Allocator`.
TEXTURE_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT :: HEAP_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT

/*
A texture placed inside a `Texture_Heap` by `texture_allocate`, paired with its allocator token.

Pass by pointer to `texture_free` on the same `Texture_Allocator` after all render views,
descriptor references, and GPU submissions using the texture have finished.
*/
Placed_Texture :: struct {
	texture: ^Texture,
	token:   u32,
}

/*
Reusable suballocator placing textures inside a `Texture_Heap` with automatic offset alignment
and coalescing of freed ranges (backed by the shared `Range_Allocator` in `heap_allocator.odin`).

Not thread-safe: externally synchronize calls to `texture_allocate`, `texture_free`, and
`texture_allocator_destroy`. Always call `texture_allocator_destroy` when finished to release
the allocator's internal CPU metadata slices.
*/
Texture_Allocator :: struct {
	device: ^Device,
	heap:   Texture_Heap,
	ranges: Range_Allocator,
}

/*
Initializes a `Texture_Allocator` over `heap` supporting up to `max_textures` live textures.

`max_textures` must be in `1..TEXTURE_ALLOCATOR_MAXIMUM_ALLOCATION_COUNT`, and `heap.size`
must be at least `get_device_caps(device).texture_heap_alignment`.
*/
texture_allocator_init :: proc(
	device: ^Device,
	heap: Texture_Heap,
	max_textures: u32,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: Texture_Allocator, err: Error) {
	assert(device != nil, "texture_allocator_init called with a null device", loc)
	assert(heap.owner != nil, "texture_allocator_init called with an empty Texture_Heap", loc)
	assert(heap.owner.state == device, "texture_allocator_init Texture_Heap belongs to a different device", loc)
	ranges := range_allocator_init(heap.size, max_textures, get_device_caps(device, loc).texture_heap_alignment, allocator, loc) or_return
	return Texture_Allocator{
		device = device,
		heap   = heap,
		ranges = ranges,
	}, nil
}

/*
Frees the internal CPU metadata owned by `alloc` and zeroes `alloc^`.

Does not destroy `alloc.heap` or any live `Placed_Texture` still allocated from `alloc`;
free all placed textures before destroying the allocator and its backing `Texture_Heap`.
*/
texture_allocator_destroy :: proc(alloc: ^Texture_Allocator, loc := #caller_location) {
	if alloc == nil do return
	range_allocator_destroy(&alloc.ranges, loc)
	alloc^ = {}
}

/*
Allocates space in `alloc.heap` and creates an uninitialized `Texture` matching `desc`.

Automatically handles textures whose alignment requirement exceeds `texture_heap_alignment` by
over-allocating the alignment padding inside the range block (reclaimed completely on `texture_free`).
Remember to call `initialize_texture(cmd, placed.texture)` before first GPU use.
*/
texture_allocate :: proc(
	alloc: ^Texture_Allocator,
	desc: Texture_Desc,
	loc := #caller_location,
) -> (placed: Placed_Texture, err: Error) {
	assert(alloc != nil && alloc.device != nil, "texture_allocate called on an uninitialized Texture_Allocator", loc)
	requirements := get_texture_size_align(alloc.device, desc, loc) or_return
	if requirements.size == 0 {
		return {}, alloc_err(.Zero_Size, 0, loc)
	}

	extra: u64 = 0
	if requirements.align > alloc.ranges.element_size {
		extra = requirements.align - alloc.ranges.element_size
	}
	if requirements.size > max(u64) - extra {
		return {}, alloc_err(.Out_Of_Space, max(u64), loc)
	}
	alloc_size := requirements.size + extra

	range := range_allocator_allocate(&alloc.ranges, alloc_size, loc)
	if range.offset == RANGE_UNUSED_NODE {
		return {}, alloc_err(.Out_Of_Space, alloc_size, loc)
	}

	base_offset := u64(range.offset) * alloc.ranges.element_size
	placed_offset := align_up(base_offset, max(requirements.align, 1), loc)
	texture, tex_err := create_texture(alloc.device, desc, alloc.heap, placed_offset, loc)
	if tex_err != nil {
		range_allocator_free(&alloc.ranges, range.token, loc)
		return {}, tex_err
	}
	return Placed_Texture{
		texture = texture,
		token   = range.token,
	}, nil
}

/*
Destroys `placed.texture`, returns its range to `alloc`, and zeroes `placed^`.

Safe to call on an empty `Placed_Texture{}` (`placed.texture == nil`). Call only after all
render views and GPU submissions referencing `placed.texture` have completed.
*/
texture_free :: proc(alloc: ^Texture_Allocator, placed: ^Placed_Texture, loc := #caller_location) {
	if placed == nil || placed.texture == nil {
		return
	}
	assert(alloc != nil, "texture_free called on a null Texture_Allocator", loc)
	range_allocator_free(&alloc.ranges, placed.token, loc)
	destroy_texture(placed.texture, loc)
	placed^ = {}
}
