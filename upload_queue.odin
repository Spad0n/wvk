package wvk

import "base:runtime"
import "core:mem"
import "core:slice"

// Maximum number of staged copy/compute operations batched into a single `Upload_Queue` submission.
UPLOAD_QUEUE_OPERATION_LIMIT :: 4096

// Staging alignment in bytes used by `Upload_Queue` (matches `wvk`'s 16-byte GPU/root alignment).
UPLOAD_QUEUE_ALIGNMENT :: GPU_ALLOCATION_ALIGNMENT

// Default staging ring-buffer capacity in bytes (64 MiB).
UPLOAD_QUEUE_DEFAULT_CAPACITY :: 64 * 1024 * 1024

// Default maximum number of concurrently in-flight batches (matches 2 frames in flight).
UPLOAD_QUEUE_DEFAULT_MAX_PENDING_BATCHES :: 2

@(private = "file")
UPLOAD_QUEUE_ALL_GPU_ACCESS :: Access{
	.Shader_Read, .Shader_Write, .Transfer_Read, .Transfer_Write,
	.Color_Read, .Color_Write, .Depth_Stencil_Read, .Depth_Stencil_Write,
	.Indirect_Read, .Index_Read, .Descriptor_Read,
}

// Runtime utilization and submission counters returned by `upload_queue_stats`.
Upload_Queue_Stats :: struct {
	capacity:           u64,
	bytes_in_use:       u64,
	peak_bytes:         u64,
	submissions:        u64,
	waits:              u64,
	pending_batches:    u32,
	pending_operations: u32,
}

/*
Optional synchronous submission handoff callback registered via `upload_queue_set_submit_callback`.

The callback must submit `commands` exactly once before returning, using the supplied `queue` and
`completion` timeline point, and must not re-enter or mutate the `Upload_Queue`.
*/
Upload_Queue_Submit_Callback :: proc(
	userdata:   rawptr,
	device:     ^Device,
	commands:   ^Command_Buffer,
	completion: Timeline_Point,
	queue:      Queue,
	loc := #caller_location,
) -> Error

@(private = "file")
Upload_Queue_Batch :: struct {
	pool:  ^Command_Pool,
	end:   u64,
	value: u64,
}

/*
Fixed-capacity, ring-buffered CPU->GPU upload queue with automatic batching, oversized buffer and
texture splitting, compute-assisted uploads, timestamps, and cross-queue timeline synchronization.

Externally synchronize access to `Upload_Queue`. Destination and callback resource lifetimes remain
caller-owned. Order `initialize_texture` and prior resource use on the target queue before enqueuing
uploads, including any waits on other queues.
*/
Upload_Queue :: struct {
	device:              ^Device,
	allocator:           runtime.Allocator,
	heap:                Gpu_Heap,
	completion:          Timeline_Point,
	commands:            ^Command_Buffer,
	head:                u64,
	tail:                u64,
	batches:             []Upload_Queue_Batch,
	max_pending_batches: u32,
	queue:               Queue,
	upload_stages:       Stage,
	upload_access:       Access,
	queue_access:        Access,
	texture_granularity: [3]u32,
	retirement_first:    u32,
	retirement_count:    u32,
	operation_count:     u32,
	in_callback:         bool,
	submissions:         u64,
	waits:               u64,
	peak_bytes:          u64,
	submit_callback:     Upload_Queue_Submit_Callback,
	submit_userdata:     rawptr,
}

// Pure leaf: derives stage/access masks and texture copy granularity from queue role and caps.
@(private = "file")
compute_upload_queue_masks :: proc "contextless" (queue: Queue, caps: Device_Caps) -> (stages: Stage, upload_access, queue_access: Access, granularity: [3]u32) {
	if queue == .Transfer {
		gran := caps.copy_texture_granularity if caps.has_dedicated_transfer_queue else [3]u32{1, 1, 1}
		qa   := Access{.Transfer_Read, .Transfer_Write} if caps.has_dedicated_transfer_queue else UPLOAD_QUEUE_ALL_GPU_ACCESS
		return {.Transfer}, {.Transfer_Read, .Transfer_Write}, qa, gran
	}
	ua := Access{.Transfer_Read, .Transfer_Write, .Shader_Read, .Shader_Write, .Descriptor_Read}
	qa := (ua + {.Indirect_Read}) if (queue == .Compute && caps.has_dedicated_compute_queue) else UPLOAD_QUEUE_ALL_GPU_ACCESS
	return {.Transfer, .Compute}, ua, qa, {1, 1, 1}
}

@(private = "file")
assert_upload_queue_ready :: #force_inline proc(q: ^Upload_Queue, loc := #caller_location) {
	assert(q != nil && q.completion.semaphore != nil && !q.in_callback, "Upload_Queue is uninitialized or inside a compute callback", loc)
}

/*
Initializes an `Upload_Queue` with a fixed `.Cpu_Visible` staging ring of `capacity` bytes,
targeting `queue` (`.Main`, `.Compute`, or `.Transfer`) and up to `max_pending_batches` in-flight
batches.

`capacity` must be a positive multiple of `UPLOAD_QUEUE_ALIGNMENT` (16), and `max_pending_batches`
must be non-zero. Command pools are pre-warmed during initialization so steady-state uploads perform
zero GPU or host allocations.
*/
upload_queue_init :: proc(
	device: ^Device,
	capacity: u64 = UPLOAD_QUEUE_DEFAULT_CAPACITY,
	queue: Queue = .Main,
	max_pending_batches: u32 = UPLOAD_QUEUE_DEFAULT_MAX_PENDING_BATCHES,
	allocator := context.allocator,
	loc := #caller_location,
) -> (res: Upload_Queue, err: Error) {
	assert(device != nil, "upload_queue_init requires a non-nil Device", loc)
	assert(capacity >= UPLOAD_QUEUE_ALIGNMENT && capacity % UPLOAD_QUEUE_ALIGNMENT == 0, "upload_queue_init requires capacity to be a positive multiple of 16", loc)
	assert(max_pending_batches != 0, "upload_queue_init requires max_pending_batches > 0", loc)
	defer if err != nil do upload_queue_destroy(&res, loc)

	stages, upload_access, queue_access, gran := compute_upload_queue_masks(queue, get_device_caps(device, loc))
	res = {
		device              = device,
		allocator           = allocator,
		max_pending_batches = max_pending_batches,
		queue               = queue,
		upload_stages       = stages,
		upload_access       = upload_access,
		queue_access        = queue_access,
		texture_granularity = gran,
	}
	res.heap                 = create_gpu_heap(device, capacity, .Cpu_Visible, loc) or_return
	res.completion.semaphore = create_timeline_semaphore(device, 0, loc) or_return
	res.batches              = make([]Upload_Queue_Batch, max_pending_batches, allocator, loc) or_return

	for i: u32 = 0; i < max_pending_batches; i += 1 {
		pool := create_command_pool(device, queue, allocator, loc) or_return
		res.batches[i].pool = pool
		cmd := begin_commands(pool, loc) or_return
		end_commands(cmd, loc) or_return
		reset_command_pool(pool, loc) or_return
	}
	return res, nil
}

/*
Flushes and waits for all pending uploads, retrieves any pending timestamps, releases all GPU/CPU
resources owned by `q`, and zeroes `q^`.

Safe to call on `nil` or a zero-initialized `Upload_Queue`. Finish any external submissions waiting
on returned timeline points before calling `upload_queue_destroy`.
*/
upload_queue_destroy :: proc(q: ^Upload_Queue, loc := #caller_location) {
	if q == nil do return
	assert(!q.in_callback, "upload_queue_destroy cannot be called inside a compute upload callback", loc)
	if q.completion.semaphore != nil do _ = upload_queue_wait(q, loc)
	for &batch in q.batches do if batch.pool != nil do destroy_command_pool(batch.pool, loc)
	delete(q.batches, q.allocator, loc)
	destroy_gpu_heap(q.heap, loc)
	destroy_timeline_semaphore(q.completion.semaphore, loc)
	q^ = {}
}

// Retrieves timestamps and reclaims completed batches without waiting or flushing pending uploads.
upload_queue_reclaim :: proc(q: ^Upload_Queue, loc := #caller_location) -> Error {
	assert(q != nil && !q.in_callback, "upload_queue_reclaim called on an invalid Upload_Queue", loc)
	if q.retirement_count == 0 do return nil
	completed := timeline_completed_value(q.completion.semaphore, loc) or_return
	for q.retirement_count != 0 && q.batches[q.retirement_first].value <= completed {
		batch := &q.batches[q.retirement_first]
		q.tail = batch.end
		read_timestamps(batch.pool, loc) or_return
		reset_command_pool(batch.pool, loc) or_return
		q.retirement_first = (q.retirement_first + 1) % q.max_pending_batches
		q.retirement_count -= 1
	}
	return nil
}

@(private = "file")
upload_queue_wait_oldest :: proc(q: ^Upload_Queue, loc := #caller_location) -> Error {
	assert(q.retirement_count != 0, "upload_queue_wait_oldest requires at least one pending batch", loc)
	wait_timeline({semaphore = q.completion.semaphore, value = q.batches[q.retirement_first].value}, loc) or_return
	q.waits += 1
	return upload_queue_reclaim(q, loc)
}

@(private = "file")
upload_queue_reserve :: proc(q: ^Upload_Queue, byte_size: u64, gpu_alignment: u64 = UPLOAD_QUEUE_ALIGNMENT, loc := #caller_location) -> (res: Mem_Ptr, err: Error) {
	assert_upload_queue_ready(q, loc)
	capacity := q.heap.range.size
	assert(byte_size > 0 && byte_size <= capacity, "upload_queue_reserve requires 0 < byte_size <= capacity", loc)
	if q.operation_count == UPLOAD_QUEUE_OPERATION_LIMIT do _ = upload_queue_flush(q, loc) or_return
	for {
		offset := ((q.head % capacity) + gpu_alignment - 1) & ~(gpu_alignment - 1)
		if offset > capacity || byte_size > capacity - offset do offset = capacity
		start := q.head - (q.head % capacity) + offset
		if q.head == q.tail && q.retirement_count == 0 do q.head, q.tail = start, start
		if start + byte_size - q.tail <= capacity {
			q.head = start + byte_size
			q.peak_bytes = max(q.peak_bytes, q.head - q.tail)
			return mem_subrange(q.heap.range, start % capacity, byte_size, loc), nil
		}
		prev := q.retirement_count
		upload_queue_reclaim(q, loc) or_return
		if q.retirement_count != prev do continue
		if q.commands != nil {
			_ = upload_queue_flush(q, loc) or_return
			continue
		}
		upload_queue_wait_oldest(q, loc) or_return
	}
}

@(private = "file")
upload_queue_begin :: proc(q: ^Upload_Queue, loc := #caller_location) -> (cmd: ^Command_Buffer, err: Error) {
	assert_upload_queue_ready(q, loc)
	if q.commands == nil {
		if q.retirement_count == q.max_pending_batches {
			upload_queue_reclaim(q, loc) or_return
			if q.retirement_count == q.max_pending_batches do upload_queue_wait_oldest(q, loc) or_return
		}
		slot := (q.retirement_first + q.retirement_count) % q.max_pending_batches
		q.commands = begin_commands(q.batches[slot].pool, loc) or_return
		barrier(q.commands, {.All_Commands}, q.queue_access, q.upload_stages, q.upload_access, loc)
	}
	return q.commands, nil
}

@(private = "file")
upload_queue_buffer_bytes :: proc(q: ^Upload_Queue, destination: Gpu_Ptr, source: []byte, loc := #caller_location) -> Error {
	assert_upload_queue_ready(q, loc)
	total := u64(len(source))
	assert(total <= destination.size, "upload_queue_buffer source exceeds destination size", loc)
	if total == 0 do return nil
	capacity := q.heap.range.size
	for offset: u64 = 0; offset < total; {
		chunk := min(total - offset, capacity)
		staging := upload_queue_reserve(q, chunk, UPLOAD_QUEUE_ALIGNMENT, loc) or_return
		mem.copy(staging.cpu, &source[offset], int(chunk))
		cmd := upload_queue_begin(q, loc) or_return
		copy_memory(cmd, staging.gpu, {rawptr(uintptr(destination.ptr) + uintptr(offset)), chunk}, chunk, loc)
		q.operation_count += 1
		offset += chunk
	}
	return nil
}

@(private = "file")
upload_queue_buffer_slice :: proc(q: ^Upload_Queue, destination: Slice($T), source: []T, loc := #caller_location) -> Error {
	return upload_queue_buffer_bytes(q, destination.gpu, slice.to_bytes(source), loc)
}

@(private = "file")
upload_queue_buffer_ptr :: proc(q: ^Upload_Queue, destination: Ptr($T), source: ^T, loc := #caller_location) -> Error {
	assert(source != nil, "upload_queue_buffer requires a non-nil source pointer", loc)
	return upload_queue_buffer_bytes(q, destination.gpu, mem.ptr_to_bytes(source), loc)
}

/*
Uploads CPU data into a GPU buffer range via `q`, accepting:
- `(q, destination: Gpu_Ptr, source: []byte)`
- `(q, destination: Slice(T), source: []T)`
- `(q, destination: Ptr(T), source: ^T)`
*/
upload_queue_buffer :: proc {
	upload_queue_buffer_bytes,
	upload_queue_buffer_slice,
	upload_queue_buffer_ptr,
}

// Pure leaf: computes maximum granularity-aligned tile dimensions fitting in `capacity`.
@(private)
texture_upload_tile :: proc "contextless" (blocks, granularity: [3]u32, bytes_per_block: u32, capacity: u64, loc := #caller_location) -> [3]u32 {
	gran := [3]u32{
		blocks.x if granularity.x == 0 else granularity.x,
		blocks.y if granularity.y == 0 else granularity.y,
		blocks.z if granularity.z == 0 else granularity.z,
	}
	minimum := [3]u32{min(gran.x, blocks.x), min(gran.y, blocks.y), min(gran.z, blocks.z)}
	assert_contextless(
		capacity >= u64(minimum.x) * u64(minimum.y) * u64(minimum.z) * u64(bytes_per_block),
		"upload_queue staging capacity cannot fit a single texture upload granularity tile",
		loc,
	)
	fit_dim :: proc "contextless" (cap, denom: u64, total, g: u32) -> u32 {
		lim := cap / denom
		v := u32(lim) if lim < u64(total) else total
		return v - (v % g) if v < total else v
	}
	bpb := u64(bytes_per_block)
	tx := fit_dim(capacity, u64(minimum.y) * u64(minimum.z) * bpb, blocks.x, gran.x)
	ty := fit_dim(capacity, u64(tx) * u64(minimum.z) * bpb, blocks.y, gran.y)
	tz := fit_dim(capacity, u64(tx) * u64(ty) * bpb, blocks.z, gran.z)
	return {tx, ty, tz}
}

/*
Uploads `source` pixels/blocks into `destination` via `q`.

- Pitched copies (`copy_desc.row_pitch_bytes != 0 || copy_desc.slice_pitch_bytes != 0`) and packed
  copies fitting within `q`'s capacity are staged in a single `copy_memory_to_texture` call.
- Tightly packed copies larger than `q`'s capacity are automatically split into granularity-aligned
  tiles (supporting 2D, 2D array, cube, 3D, and block-compressed formats; combined depth/stencil
  splitting is unsupported).
*/
upload_queue_texture :: proc(q: ^Upload_Queue, destination: ^Texture, source: []byte, copy_desc: Texture_Copy_Desc = {}, loc := #caller_location) -> Error {
	assert_upload_queue_ready(q, loc)
	assert(destination != nil && len(source) > 0, "upload_queue_texture requires a valid destination texture and non-empty source", loc)
	assert(copy_desc.mip_level < destination.mip_levels, "upload_queue_texture mip_level out of range", loc)

	capacity, source_bytes := q.heap.range.size, u64(len(source))
	if copy_desc.row_pitch_bytes != 0 || copy_desc.slice_pitch_bytes != 0 || source_bytes <= capacity {
		assert(source_bytes <= capacity, "pitched upload_queue_texture source must fit within Upload_Queue capacity", loc)
		staging := upload_queue_reserve(q, source_bytes, UPLOAD_QUEUE_ALIGNMENT, loc) or_return
		mem.copy(staging.cpu, raw_data(source), len(source))
		cmd := upload_queue_begin(q, loc) or_return
		copy_memory_to_texture(cmd, staging.gpu, destination, copy_desc, loc)
		q.operation_count += 1
		return nil
	}

	fi := FORMAT_TABLE[destination.format]
	assert(
		fi.bytes_per_block != 0 && capacity >= u64(fi.bytes_per_block) && !(fi.depth && fi.stencil),
		"oversized upload_queue_texture requires a splittable format (combined depth/stencil is unsupported)",
		loc,
	)

	region := copy_desc
	mip := mip_extent(destination.width, destination.height, destination.depth, copy_desc.mip_level)
	if region.extent.x == 0   do region.extent.x = mip.x - region.offset.x
	if region.extent.y == 0   do region.extent.y = mip.y - region.offset.y
	if region.extent.z == 0   do region.extent.z = mip.z - region.offset.z
	if region.slice_count == 0 do region.slice_count = destination.layer_count - region.base_slice

	volume  := destination.type == .Three_D
	slices  := region.extent.z if volume else region.slice_count
	columns := (region.extent.x + fi.block_extent.x - 1) / fi.block_extent.x
	rows    := (region.extent.y + fi.block_extent.y - 1) / fi.block_extent.y
	row_bytes   := u64(columns) * u64(fi.bytes_per_block)
	slice_bytes := row_bytes * u64(rows)
	assert(
		region.extent.x != 0 && region.extent.y != 0 && slices != 0 && source_bytes == slice_bytes * u64(slices),
		"oversized upload_queue_texture requires tightly packed source bytes matching the target region",
		loc,
	)

	gran := q.texture_granularity
	if !volume do gran.z = 1
	tile := texture_upload_tile({columns, rows, slices}, gran, fi.bytes_per_block, capacity, loc)

	for slice_idx: u32 = 0; slice_idx < slices; slice_idx += tile.z {
		part := region
		part_slices := min(tile.z, slices - slice_idx)
		part.base_slice  = 0 if volume else region.base_slice + slice_idx
		part.offset.z    = region.offset.z + slice_idx if volume else 0
		part.extent.z    = part_slices if volume else 1
		part.slice_count = 1 if volume else part_slices

		for row: u32 = 0; row < rows; row += tile.y {
			part_rows := min(tile.y, rows - row)
			part.offset.y = region.offset.y + row * fi.block_extent.y
			part.extent.y = min(part_rows * fi.block_extent.y, region.extent.y - row * fi.block_extent.y)

			for col: u32 = 0; col < columns; col += tile.x {
				part_cols := min(tile.x, columns - col)
				part.offset.x = region.offset.x + col * fi.block_extent.x
				part.extent.x = min(part_cols * fi.block_extent.x, region.extent.x - col * fi.block_extent.x)

				packed_row   := u64(part_cols) * u64(fi.bytes_per_block)
				packed_slice := packed_row * u64(part_rows)
				staging := upload_queue_reserve(q, packed_slice * u64(part_slices), UPLOAD_QUEUE_ALIGNMENT, loc) or_return

				if part_cols == columns && part_rows == rows {
					mem.copy(staging.cpu, &source[u64(slice_idx) * slice_bytes], int(staging.size))
				} else {
					for z: u32 = 0; z < part_slices; z += 1 {
						src_off := u64(slice_idx + z) * slice_bytes + u64(row) * row_bytes + u64(col) * u64(fi.bytes_per_block)
						dst_ptr := rawptr(uintptr(staging.cpu) + uintptr(u64(z) * packed_slice))
						if part_cols == columns {
							mem.copy(dst_ptr, &source[src_off], int(packed_slice))
						} else {
							for y: u32 = 0; y < part_rows; y += 1 {
								mem.copy(rawptr(uintptr(dst_ptr) + uintptr(u64(y) * packed_row)), &source[src_off + u64(y) * row_bytes], int(packed_row))
							}
						}
					}
				}
				cmd := upload_queue_begin(q, loc) or_return
				copy_memory_to_texture(cmd, staging.gpu, destination, part, loc)
				q.operation_count += 1
			}
		}
	}
	return nil
}

/*
Begins a compute-assisted upload section, reserving `byte_size` bytes (16-byte aligned for root
arguments and BDA data) and returning the batch's `Command_Buffer` and staging `Mem_Ptr`.

Requires a `.Main` or `.Compute` upload queue. Must be paired with `upload_queue_end_compute`.
Between `begin_compute` and `end_compute`, do not call any other `upload_queue_*` procedure and do
not end, submit, or retain `commands`.
*/
upload_queue_begin_compute :: proc(q: ^Upload_Queue, #any_int byte_size: u64, loc := #caller_location) -> (commands: ^Command_Buffer, staging: Mem_Ptr, err: Error) {
	assert_upload_queue_ready(q, loc)
	assert(q.upload_stages != {.Transfer}, "compute uploads require a .Main or .Compute Upload_Queue", loc)
	staging  = upload_queue_reserve(q, byte_size, UPLOAD_QUEUE_ALIGNMENT, loc) or_return
	commands = upload_queue_begin(q, loc) or_return
	barrier(commands, {.Transfer, .Compute}, {.Transfer_Write, .Shader_Write}, {.Compute}, {.Shader_Read, .Shader_Write, .Descriptor_Read}, loc)
	q.in_callback = true
	return commands, staging, nil
}

// Ends a compute-assisted upload section started with `upload_queue_begin_compute`.
upload_queue_end_compute :: proc(q: ^Upload_Queue, loc := #caller_location) {
	assert(q != nil && q.in_callback && q.commands != nil, "upload_queue_end_compute called without matching begin_compute", loc)
	barrier(q.commands, {.Compute}, {.Shader_Write}, {.Transfer, .Compute}, {.Transfer_Read, .Transfer_Write, .Shader_Read, .Shader_Write, .Descriptor_Read}, loc)
	q.in_callback = false
	q.operation_count += 1
}

@(private = "file")
upload_queue_with_compute_userdata :: proc(
	q: ^Upload_Queue, #any_int byte_size: u64, userdata: ^$T,
	callback: proc(commands: ^Command_Buffer, staging: Mem_Ptr, userdata: ^T),
	loc := #caller_location,
) -> Error {
	assert(callback != nil, "upload_queue_with_compute requires a non-nil callback", loc)
	commands, staging := upload_queue_begin_compute(q, byte_size, loc) or_return
	callback(commands, staging, userdata)
	upload_queue_end_compute(q, loc)
	return nil
}

@(private = "file")
upload_queue_with_compute_simple :: proc(
	q: ^Upload_Queue, #any_int byte_size: u64,
	callback: proc(commands: ^Command_Buffer, staging: Mem_Ptr),
	loc := #caller_location,
) -> Error {
	assert(callback != nil, "upload_queue_with_compute requires a non-nil callback", loc)
	commands, staging := upload_queue_begin_compute(q, byte_size, loc) or_return
	callback(commands, staging)
	upload_queue_end_compute(q, loc)
	return nil
}

// Executes a synchronous compute-upload callback with reserved staging memory.
upload_queue_with_compute :: proc {
	upload_queue_with_compute_userdata,
	upload_queue_with_compute_simple,
}

/*
Records a GPU timestamp in the active upload batch, written into `cpu_destination^` when the batch
is later reclaimed (via `upload_queue_reclaim`, `upload_queue_wait`, or `upload_queue_destroy`).

Keep `cpu_destination` valid until the batch is reclaimed.
*/
upload_queue_write_timestamp :: proc(q: ^Upload_Queue, cpu_destination: ^u64, stage: Stage = {.All_Commands}, loc := #caller_location) -> Error {
	cmd := upload_queue_begin(q, loc) or_return
	write_timestamp(cmd, cpu_destination, stage, loc)
	return nil
}

/*
Submits the active upload batch (if any) and returns the latest completion `Timeline_Point`
borrowing `q`'s internal timeline semaphore.

Other queues can synchronize against the returned `Timeline_Point` through `Submit_Desc.waits`.
*/
upload_queue_flush :: proc(q: ^Upload_Queue, loc := #caller_location) -> (point: Timeline_Point, err: Error) {
	assert(q != nil && !q.in_callback, "upload_queue_flush called on an invalid Upload_Queue", loc)
	if q.commands == nil do return q.completion, nil
	upload_queue_reclaim(q, loc) or_return

	cmd := q.commands
	q.commands, q.operation_count = nil, 0
	barrier(cmd, q.upload_stages, q.upload_access, {.All_Commands}, q.queue_access, loc)
	end_commands(cmd, loc) or_return

	next_point := Timeline_Point{semaphore = q.completion.semaphore, value = q.completion.value + 1}
	if q.submit_callback != nil {
		q.submit_callback(q.submit_userdata, q.device, cmd, next_point, q.queue, loc) or_return
	} else {
		submit(q.device, {commands = {cmd}, completion = next_point}, q.queue, loc) or_return
	}

	q.completion = next_point
	slot := (q.retirement_first + q.retirement_count) % q.max_pending_batches
	q.batches[slot].end, q.batches[slot].value = q.head, next_point.value
	q.retirement_count += 1
	q.submissions += 1
	return q.completion, nil
}

// Installs or clears (`callback == nil`) a synchronous submission handoff callback.
upload_queue_set_submit_callback :: proc(q: ^Upload_Queue, callback: Upload_Queue_Submit_Callback, userdata: rawptr = nil, loc := #caller_location) {
	assert(q != nil && !q.in_callback, "upload_queue_set_submit_callback called on an invalid Upload_Queue", loc)
	q.submit_callback, q.submit_userdata = callback, userdata
}

// Flushes any pending uploads, waits for all submitted batches to complete, and reclaims them.
upload_queue_wait :: proc(q: ^Upload_Queue, loc := #caller_location) -> Error {
	_ = upload_queue_flush(q, loc) or_return
	upload_queue_reclaim(q, loc) or_return
	if q.retirement_count != 0 {
		wait_timeline(q.completion, loc) or_return
		q.waits += 1
		upload_queue_reclaim(q, loc) or_return
	}
	return nil
}

// Returns current utilization, peak staging usage, submission/wait counts, and pending batch stats.
upload_queue_stats :: proc "contextless" (q: ^Upload_Queue) -> Upload_Queue_Stats {
	if q == nil do return {}
	return {
		capacity           = q.heap.range.size,
		bytes_in_use       = q.head - q.tail,
		peak_bytes         = q.peak_bytes,
		submissions        = q.submissions,
		waits              = q.waits,
		pending_batches    = q.retirement_count,
		pending_operations = q.operation_count,
	}
}
