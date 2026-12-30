package wvk

import "base:runtime"

// Maximum inline payload size (in bytes) supported by `delete_queue_defer`.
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
	return {timeline = timeline, entries = entries, allocator = allocator, capacity = capacity}, nil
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
delete_queue_push_slot :: proc "contextless" (q: ^Delete_Queue, retire_value: u64, loc := #caller_location) -> ^Delete_Entry {
	assert_contextless(q != nil && q.capacity != 0, "delete_queue_defer called on an uninitialized Delete_Queue", loc)
	assert_contextless(q.count < q.capacity, "delete_queue capacity exhausted", loc)
	if q.count != 0 {
		last_index := q.capacity - 1 if q.tail == 0 else q.tail - 1
		assert_contextless(q.entries[last_index].retire_value <= retire_value, "delete_queue retire values must be nondecreasing", loc)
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
		if entry.callback != nil do entry.callback(&entry.storage.bytes[0])
		entry^ = {}
		q.head = 0 if q.head + 1 == q.capacity else q.head + 1
		q.count -= 1
	}
}

@(private = "file")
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
	#assert(size_of(T) <= DELETE_QUEUE_INLINE_BYTES && align_of(T) <= DELETE_QUEUE_INLINE_ALIGN)
	#assert(size_of(Wrapper) <= DELETE_QUEUE_STORAGE_BYTES && align_of(Wrapper) <= DELETE_QUEUE_INLINE_ALIGN)
	assert(callback != nil, "delete_queue_defer requires a non-nil callback", loc)
	entry := delete_queue_push_slot(q, retire_value, loc)
	(^Wrapper)(&entry.storage.bytes[0])^ = {fn = callback, payload = payload}
	entry.callback = proc(raw: rawptr) {
		w := (^Wrapper)(raw)
		w.fn(&w.payload)
	}
}

@(private = "file")
delete_queue_defer_raw :: proc(q: ^Delete_Queue, retire_value: u64, userdata: rawptr, callback: proc(userdata: rawptr), loc := #caller_location) {
	Raw :: struct { fn: proc(rawptr), userdata: rawptr }
	assert(callback != nil, "delete_queue_defer requires a non-nil callback", loc)
	delete_queue_defer_data(q, retire_value, Raw{callback, userdata}, proc(r: ^Raw) { r.fn(r.userdata) }, loc)
}

@(private = "file")
delete_queue_defer_handle :: proc(q: ^Delete_Queue, retire_value: u64, handle: $H, loc := #caller_location) {
	when H == ^Gpu_Heap || H == ^Texture_Heap {
		if handle == nil || handle.owner == nil do return
		val := handle^
		handle^ = {}
		when H == ^Gpu_Heap {
			delete_queue_defer_data(q, retire_value, val, proc(h: ^Gpu_Heap) { destroy_gpu_heap(h^) }, loc)
		} else {
			delete_queue_defer_data(q, retire_value, val, proc(h: ^Texture_Heap) { destroy_texture_heap(h^) }, loc)
		}
	} else {
		if handle == nil do return
		when H == ^Render_View {
			assert(!handle.swapchain_view, "cannot defer destruction of a swapchain-owned Render_View", loc)
		}
		delete_queue_defer_data(q, retire_value, handle, proc(p: ^H) {
			when H == ^Texture                      { destroy_texture(p^) }
			else when H == ^Render_View             { destroy_render_view(p^) }
			else when H == ^PSO                     { destroy_pso(p^) }
			else when H == ^Command_Pool            { destroy_command_pool(p^) }
			else when H == ^Texture_Descriptor_Heap { destroy_texture_descriptor_heap(p^) }
			else when H == ^Sampler_Descriptor_Heap { destroy_sampler_descriptor_heap(p^) }
			else { #panic("unsupported handle type in delete_queue_defer") }
		}, loc)
	}
}

@(private = "file")
delete_queue_defer_alloc :: proc(q: ^Delete_Queue, retire_value: u64, alloc: ^$A, allocation: ^$R, loc := #caller_location) {
	when A == Texture_Allocator && R == Placed_Texture {
		if allocation == nil || allocation.texture == nil do return
		assert(alloc != nil, "delete_queue_defer requires a non-nil Texture_Allocator", loc)
		Payload :: struct { alloc: ^Texture_Allocator, placed: Placed_Texture }
		val := allocation^
		allocation^ = {}
		delete_queue_defer_data(q, retire_value, Payload{alloc, val}, proc(p: ^Payload) { texture_free(p.alloc, &p.placed) }, loc)
	} else when A == Heap_Allocator {
		if allocation == nil || allocation.size == 0 || allocation.token == HEAP_ALLOCATION_INVALID_TOKEN do return
		assert(alloc != nil, "delete_queue_defer requires a non-nil Heap_Allocator", loc)
		Payload :: struct { alloc: ^Heap_Allocator, mem: Heap_Mem }
		when R == Heap_Mem {
			raw := allocation^
		} else {
			raw := Heap_Mem{mem = {gpu = allocation.gpu}, token = allocation.token}
		}
		allocation^ = {token = HEAP_ALLOCATION_INVALID_TOKEN}
		delete_queue_defer_data(q, retire_value, Payload{alloc, raw}, proc(p: ^Payload) { heap_free(p.alloc, &p.mem) }, loc)
	} else {
		#panic("unsupported allocator/resource pair in delete_queue_defer")
	}
}

/*
Enqueues a deferred destruction or callback on `q` to run once `q.timeline` reaches `retire_value`.

Supports custom typed inline payloads, raw callbacks, and all standard `wvk` GPU resource handles.
*/
delete_queue_defer :: proc {
	delete_queue_defer_data,
	delete_queue_defer_raw,
	delete_queue_defer_handle,
	delete_queue_defer_alloc,
}
