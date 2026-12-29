package wvk

import "base:runtime"

// Maximum inline payload size (in bytes) supported by `delete_queue_defer_data`.
DELETE_QUEUE_INLINE_BYTES :: 128

// Maximum alignment (in bytes) supported for inline payloads in `Delete_Queue`.
DELETE_QUEUE_INLINE_ALIGN :: 16

@(private = "file")
DELETE_QUEUE_STORAGE_BYTES :: DELETE_QUEUE_INLINE_BYTES + 16 // Room for a `proc(^T)` header + up to 128-byte aligned payload.

@(private = "file")
Delete_Storage :: struct #align(DELETE_QUEUE_INLINE_ALIGN) {
	bytes: [DELETE_QUEUE_STORAGE_BYTES]byte,
}

@(private = "file")
Delete_Entry :: struct {
	retire_value: u64,
	callback:     proc(raw: rawptr),
	storage:      Delete_Storage,
}

/*
Fixed-capacity FIFO ring buffer of deferred GPU resource destructions synchronized to a
`Timeline_Semaphore`.

Zero heap allocations occur after `delete_queue_init`. Enqueue retired resources with
`delete_queue_defer` (with nondecreasing `retire_value`), call `delete_queue_tick` once per frame
to destroy resources whose GPU work has finished without stalling, and call `delete_queue_drain`
after `wait_idle` before `delete_queue_destroy` and `destroy_device`.
*/
Delete_Queue :: struct {
	timeline:  ^Timeline_Semaphore,
	entries:   []Delete_Entry,
	allocator: runtime.Allocator,
	capacity:  u32,
	head:      u32,
	tail:      u32,
	count:     u32,
	ticking:   bool,
}

/*
Initializes a `Delete_Queue` backed by `timeline` with a fixed capacity of `capacity` pending entries.

`timeline` must remain live whenever `delete_queue_tick` is called. Every queued callback must be
executed (via `delete_queue_tick` or `delete_queue_drain`) before calling `delete_queue_destroy`.
*/
delete_queue_init :: proc(
	timeline: ^Timeline_Semaphore,
	capacity: u32,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: Delete_Queue, err: Error) {
	assert(timeline != nil, "delete_queue_init requires a non-nil Timeline_Semaphore", loc)
	assert(capacity != 0, "delete_queue_init requires a non-zero capacity", loc)
	entries := make([]Delete_Entry, capacity, allocator, loc) or_return
	return Delete_Queue{
		timeline  = timeline,
		entries   = entries,
		allocator = allocator,
		capacity  = capacity,
	}, nil
}

/*
Releases the internal ring-buffer memory owned by `q` and zeroes `q^`.

Safe to call on `nil` or a zero-initialized `Delete_Queue`. Asserts that no pending callbacks remain
(call `delete_queue_drain` after `wait_idle` first).
*/
delete_queue_destroy :: proc(q: ^Delete_Queue, loc := #caller_location) {
	if q == nil do return
	assert(q.count == 0, "delete_queue destroyed with pending callbacks", loc)
	delete(q.entries, q.allocator, loc)
	q^ = {}
}

// Returns the number of deferred destructions currently waiting in `q`.
delete_queue_pending_count :: proc "contextless" (q: ^Delete_Queue) -> u32 {
	return 0 if q == nil else q.count
}

// Queries `q.timeline` without blocking and runs every queued callback whose `retire_value` has completed.
delete_queue_tick :: proc(q: ^Delete_Queue, loc := #caller_location) -> Error {
	assert(q != nil, "delete_queue_tick called with a null Delete_Queue", loc)
	if q.count == 0 do return nil
	assert(q.timeline != nil, "delete_queue_tick requires a live Timeline_Semaphore", loc)
	completed := timeline_completed_value(q.timeline, loc) or_return
	delete_queue_collect(q, completed, loc)
	return nil
}

/*
Runs every queued callback immediately without querying the timeline.

Call only after `wait_idle(device)` and before `destroy_device(device)` (and before destroying any
allocators referenced by queued callbacks).
*/
delete_queue_drain :: proc(q: ^Delete_Queue, loc := #caller_location) {
	assert(q != nil, "delete_queue_drain called with a null Delete_Queue", loc)
	if q.count == 0 do return
	delete_queue_collect(q, max(u64), loc)
}

@(private = "file")
delete_queue_push_slot :: proc(q: ^Delete_Queue, retire_value: u64, loc := #caller_location) -> ^Delete_Entry {
	assert(q != nil && q.capacity != 0, "delete_queue_defer called on an uninitialized Delete_Queue", loc)
	assert(q.count < q.capacity, "delete_queue capacity exhausted", loc)
	if q.count != 0 {
		last_index := q.capacity - 1 if q.tail == 0 else q.tail - 1
		assert(
			q.entries[last_index].retire_value <= retire_value,
			"delete_queue retire values must be nondecreasing",
			loc,
		)
	}
	entry := &q.entries[q.tail]
	entry^ = {retire_value = retire_value}
	q.tail = 0 if q.tail + 1 == q.capacity else q.tail + 1
	q.count += 1
	return entry
}

@(private = "file")
delete_queue_collect :: proc(q: ^Delete_Queue, completed_value: u64, loc := #caller_location) {
	assert(!q.ticking, "delete_queue callbacks cannot recursively collect the same queue", loc)
	q.ticking = true
	defer q.ticking = false

	for q.count != 0 {
		entry := &q.entries[q.head]
		if entry.retire_value > completed_value do break
		cb := entry.callback
		if cb != nil {
			cb(&entry.storage.bytes[0])
		}
		entry^ = {}
		q.head = 0 if q.head + 1 == q.capacity else q.head + 1
		q.count -= 1
	}
}

/*
Enqueues a typed inline payload (up to `DELETE_QUEUE_INLINE_BYTES`, aligned up to 16 bytes) and
callback to run once `q.timeline` reaches `retire_value`.

`retire_value` values must be enqueued in nondecreasing order and `q` must have spare capacity.
*/
delete_queue_defer_data :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	payload: $T,
	callback: proc(data: ^T),
	loc := #caller_location,
) {
	Wrapper :: struct {
		fn:      proc(data: ^T),
		payload: T,
	}
	#assert(size_of(T) <= DELETE_QUEUE_INLINE_BYTES)
	#assert(align_of(T) <= DELETE_QUEUE_INLINE_ALIGN)
	#assert(size_of(Wrapper) <= DELETE_QUEUE_STORAGE_BYTES)
	#assert(align_of(Wrapper) <= DELETE_QUEUE_INLINE_ALIGN)
	assert(callback != nil, "delete_queue_defer requires a non-nil callback", loc)
	entry := delete_queue_push_slot(q, retire_value, loc)
	(^Wrapper)(&entry.storage.bytes[0])^ = Wrapper{
		fn      = callback,
		payload = payload,
	}
	entry.callback = proc(raw: rawptr) {
		w := (^Wrapper)(raw)
		w.fn(&w.payload)
	}
}

// Enqueues a raw `userdata` pointer and callback to run once `q.timeline` reaches `retire_value`.
delete_queue_defer_raw :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	userdata: rawptr,
	callback: proc(userdata: rawptr),
	loc := #caller_location,
) {
	Raw_Wrapper :: struct {
		fn:       proc(userdata: rawptr),
		userdata: rawptr,
	}
	assert(callback != nil, "delete_queue_defer requires a non-nil callback", loc)
	entry := delete_queue_push_slot(q, retire_value, loc)
	(^Raw_Wrapper)(&entry.storage.bytes[0])^ = Raw_Wrapper{
		fn       = callback,
		userdata = userdata,
	}
	entry.callback = proc(raw: rawptr) {
		w := (^Raw_Wrapper)(raw)
		w.fn(w.userdata)
	}
}

// Defers `destroy_texture(texture)` until `retire_value` completes. Safe no-op when `texture == nil`.
delete_queue_defer_texture :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	texture: ^Texture,
	loc := #caller_location,
) {
	if texture == nil do return
	delete_queue_defer_data(q, retire_value, texture, proc(tex: ^^Texture) {
		destroy_texture(tex^)
	}, loc)
}

// Defers `texture_free(alloc, &placed)` until `retire_value` completes and zeroes `placed^` immediately.
delete_queue_defer_placed_texture :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	alloc: ^Texture_Allocator,
	placed: ^Placed_Texture,
	loc := #caller_location,
) {
	if placed == nil || placed.texture == nil do return
	assert(alloc != nil, "delete_queue_defer_placed_texture requires a non-nil Texture_Allocator", loc)
	Payload :: struct {
		alloc:  ^Texture_Allocator,
		placed: Placed_Texture,
	}
	val := placed^
	placed^ = {}
	delete_queue_defer_data(q, retire_value, Payload{alloc = alloc, placed = val}, proc(p: ^Payload) {
		texture_free(p.alloc, &p.placed)
	}, loc)
}

// Defers `destroy_render_view(view)` until `retire_value` completes. Safe no-op when `view == nil`.
delete_queue_defer_render_view :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	view: ^Render_View,
	loc := #caller_location,
) {
	if view == nil do return
	assert(!view.swapchain_view, "cannot defer destruction of a swapchain-owned Render_View", loc)
	delete_queue_defer_data(q, retire_value, view, proc(v: ^^Render_View) {
		destroy_render_view(v^)
	}, loc)
}

// Defers `destroy_gpu_heap(heap^)` until `retire_value` completes and zeroes `heap^` immediately.
delete_queue_defer_gpu_heap :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	heap: ^Gpu_Heap,
	loc := #caller_location,
) {
	if heap == nil || heap.owner == nil do return
	val := heap^
	heap^ = {}
	delete_queue_defer_data(q, retire_value, val, proc(h: ^Gpu_Heap) {
		destroy_gpu_heap(h^)
	}, loc)
}

// Defers `heap_free(alloc, &allocation)` until `retire_value` completes and invalidates `allocation^` immediately.
delete_queue_defer_heap_mem :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	alloc: ^Heap_Allocator,
	allocation: ^Heap_Mem,
	loc := #caller_location,
) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	assert(alloc != nil, "delete_queue_defer_heap_mem requires a non-nil Heap_Allocator", loc)
	Payload :: struct {
		alloc: ^Heap_Allocator,
		mem:   Heap_Mem,
	}
	val := allocation^
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
	delete_queue_defer_data(q, retire_value, Payload{alloc = alloc, mem = val}, proc(p: ^Payload) {
		heap_free(p.alloc, &p.mem)
	}, loc)
}

// Defers `heap_free(alloc, &allocation)` for a typed `Heap_Ptr(T)` and invalidates `allocation^` immediately.
delete_queue_defer_heap_ptr :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	alloc: ^Heap_Allocator,
	allocation: ^Heap_Ptr($T),
	loc := #caller_location,
) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	raw := Heap_Mem{mem = {cpu = allocation.cpu, gpu = allocation.gpu}, token = allocation.token}
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
	delete_queue_defer_heap_mem(q, retire_value, alloc, &raw, loc)
}

// Defers `heap_free(alloc, &allocation)` for a typed `Heap_Slice(T)` and invalidates `allocation^` immediately.
delete_queue_defer_heap_slice :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	alloc: ^Heap_Allocator,
	allocation: ^Heap_Slice($T),
	loc := #caller_location,
) {
	if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN {
		return
	}
	raw := Heap_Mem{mem = {cpu = raw_data(allocation.cpu), gpu = allocation.gpu}, token = allocation.token}
	allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
	delete_queue_defer_heap_mem(q, retire_value, alloc, &raw, loc)
}

// Defers `destroy_texture_heap(heap^)` until `retire_value` completes and zeroes `heap^` immediately.
delete_queue_defer_texture_heap :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	heap: ^Texture_Heap,
	loc := #caller_location,
) {
	if heap == nil || heap.owner == nil do return
	val := heap^
	heap^ = {}
	delete_queue_defer_data(q, retire_value, val, proc(h: ^Texture_Heap) {
		destroy_texture_heap(h^)
	}, loc)
}

// Defers `destroy_pso(pso)` until `retire_value` completes. Safe no-op when `pso == nil`.
delete_queue_defer_pso :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	pso: ^PSO,
	loc := #caller_location,
) {
	if pso == nil do return
	delete_queue_defer_data(q, retire_value, pso, proc(p: ^^PSO) {
		destroy_pso(p^)
	}, loc)
}

// Defers `destroy_command_pool(pool)` until `retire_value` completes. Safe no-op when `pool == nil`.
delete_queue_defer_command_pool :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	pool: ^Command_Pool,
	loc := #caller_location,
) {
	if pool == nil do return
	delete_queue_defer_data(q, retire_value, pool, proc(p: ^^Command_Pool) {
		destroy_command_pool(p^)
	}, loc)
}

// Defers `destroy_texture_descriptor_heap(heap)` until `retire_value` completes. Safe no-op when `heap == nil`.
delete_queue_defer_texture_descriptor_heap :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	heap: ^Texture_Descriptor_Heap,
	loc := #caller_location,
) {
	if heap == nil do return
	delete_queue_defer_data(q, retire_value, heap, proc(h: ^^Texture_Descriptor_Heap) {
		destroy_texture_descriptor_heap(h^)
	}, loc)
}

// Defers `destroy_sampler_descriptor_heap(heap)` until `retire_value` completes. Safe no-op when `heap == nil`.
delete_queue_defer_sampler_descriptor_heap :: proc(
	q: ^Delete_Queue,
	retire_value: u64,
	heap: ^Sampler_Descriptor_Heap,
	loc := #caller_location,
) {
	if heap == nil do return
	delete_queue_defer_data(q, retire_value, heap, proc(h: ^^Sampler_Descriptor_Heap) {
		destroy_sampler_descriptor_heap(h^)
	}, loc)
}

/*
Enqueues a deferred destruction or callback on `q` to run once `q.timeline` reaches `retire_value`.

Supports custom typed inline payloads, raw callbacks, and all standard `wvk` GPU resource handles.
*/
delete_queue_defer :: proc {
	delete_queue_defer_data,
	delete_queue_defer_raw,
	delete_queue_defer_texture,
	delete_queue_defer_placed_texture,
	delete_queue_defer_render_view,
	delete_queue_defer_gpu_heap,
	delete_queue_defer_heap_mem,
	delete_queue_defer_heap_ptr,
	delete_queue_defer_heap_slice,
	delete_queue_defer_texture_heap,
	delete_queue_defer_pso,
	delete_queue_defer_command_pool,
	delete_queue_defer_texture_descriptor_heap,
	delete_queue_defer_sampler_descriptor_heap,
}
