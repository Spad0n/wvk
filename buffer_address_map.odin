#+private
package wvk

import "base:intrinsics"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Buffer_Address_Map (Lock-Free Fallback when VK_KHR_device_address_commands is Absent)
// -----------------------------------------------------------------------------

// Single GPU-address-to-`vk.Buffer` entry stored inside `Buffer_Address_Map`.
Buffer_Record :: struct {
	base:   u64,
	size:   u64,
	buffer: u64,
}

/*
Lock-free seqlock table mapping up to 64 live GPU heap address ranges to `vk.Buffer` + offset
when `VK_KHR_device_address_commands` is unavailable.
*/
Buffer_Address_Map :: struct {
	records:  [64]Buffer_Record,
	indices:  [64]u64,
	sequence: u64,
	count:    u64,
	occupied: u64,
}

buffer_map_begin_update :: proc "contextless" (m: ^Buffer_Address_Map) -> u64 {
	previous := sync.atomic_load_explicit(&m.sequence, .Relaxed)
	for {
		if (previous & 1) == 0 {
			if _, ok := sync.atomic_compare_exchange_strong_explicit(&m.sequence, previous, previous + 1, .Acq_Rel, .Relaxed); ok {
				sync.atomic_thread_fence(.Release)
				return previous
			}
		}
		previous = sync.atomic_load_explicit(&m.sequence, .Relaxed)
	}
}

buffer_map_insert :: proc "contextless" (m: ^Buffer_Address_Map, base: u64, size: u64, buffer: u64) -> ^Buffer_Record {
	previous := buffer_map_begin_update(m)
	if m.occupied == ~u64(0) {
		sync.atomic_store_explicit(&m.sequence, previous + 2, .Release)
		return nil
	}
	slot := u32(intrinsics.count_trailing_zeros(~m.occupied))
	m.occupied |= u64(1) << slot
	index := sync.atomic_load_explicit(&m.count, .Relaxed)
	sync.atomic_store_explicit(&m.records[slot].base, base, .Relaxed)
	sync.atomic_store_explicit(&m.records[slot].size, size, .Relaxed)
	sync.atomic_store_explicit(&m.records[slot].buffer, buffer, .Relaxed)
	sync.atomic_store_explicit(&m.count, index + 1, .Relaxed)
	for index > 0 {
		prev_idx := sync.atomic_load_explicit(&m.indices[index - 1], .Relaxed)
		prev_base := sync.atomic_load_explicit(&m.records[prev_idx].base, .Relaxed)
		if prev_base <= base do break
		sync.atomic_store_explicit(&m.indices[index], prev_idx, .Relaxed)
		index -= 1
	}
	sync.atomic_store_explicit(&m.indices[index], u64(slot), .Relaxed)
	sync.atomic_store_explicit(&m.sequence, previous + 2, .Release)
	return &m.records[slot]
}

buffer_map_remove :: proc "contextless" (m: ^Buffer_Address_Map, record: ^Buffer_Record, loc := #caller_location) {
	previous := buffer_map_begin_update(m)
	size := sync.atomic_load_explicit(&m.count, .Relaxed)
	index: u64 = 0
	for index < size {
		idx := sync.atomic_load_explicit(&m.indices[index], .Relaxed)
		if &m.records[idx] == record do break
		index += 1
	}
	assert_contextless(index < size, "buffer_map_remove could not find record", loc)
	for ; index + 1 < size; index += 1 {
		next_idx := sync.atomic_load_explicit(&m.indices[index + 1], .Relaxed)
		sync.atomic_store_explicit(&m.indices[index], next_idx, .Relaxed)
	}
	sync.atomic_store_explicit(&m.count, size - 1, .Relaxed)
	slot := u64(uintptr(record) - uintptr(&m.records[0])) / size_of(Buffer_Record)
	m.occupied &= ~(u64(1) << slot)
	sync.atomic_store_explicit(&m.sequence, previous + 2, .Release)
}

buffer_map_resolve :: proc "contextless" (m: ^Buffer_Address_Map, gpu: Gpu_Ptr, loc := #caller_location) -> (buffer: vk.Buffer, offset: u64) {
	address := u64(uintptr(gpu.ptr))
	for {
		previous := sync.atomic_load_explicit(&m.sequence, .Acquire)
		if (previous & 1) != 0 do continue
		first: u32 = 0
		last := u32(sync.atomic_load_explicit(&m.count, .Relaxed))
		for first < last {
			middle := first + (last - first) / 2
			idx := sync.atomic_load_explicit(&m.indices[middle], .Relaxed)
			rec := &m.records[idx]
			if sync.atomic_load_explicit(&rec.base, .Relaxed) <= address {
				first = middle + 1
			} else {
				last = middle
			}
		}
		base: u64 = 0
		size: u64 = 0
		buf: u64 = 0
		if first > 0 {
			idx := sync.atomic_load_explicit(&m.indices[first - 1], .Relaxed)
			rec := &m.records[idx]
			base = sync.atomic_load_explicit(&rec.base, .Relaxed)
			size = sync.atomic_load_explicit(&rec.size, .Relaxed)
			buf = sync.atomic_load_explicit(&rec.buffer, .Relaxed)
		}
		sync.atomic_thread_fence(.Acquire)
		if sync.atomic_load_explicit(&m.sequence, .Relaxed) != previous do continue
		assert_contextless(
			first > 0 && address >= base && address - base <= size && gpu.size <= size - (address - base),
			"Gpu_Ptr is not contained within any live Gpu_Heap",
			loc,
		)
		offset = address - base
		buffer = vk.Buffer(buf)
		return
	}
}
