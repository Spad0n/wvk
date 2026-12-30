package wvk

import "base:runtime"
import "core:fmt"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Error Types (Explicit Union Return Values — No Global Error Callbacks)
// -----------------------------------------------------------------------------

// Runtime Vulkan API error carrying the raw `vk.Result`, operation name, and caller location.
Vulkan_Error :: struct {
	result:     vk.Result,
	operation:  string,
	byte_count: u64,
	location:   runtime.Source_Code_Location,
}

// Machine-readable reason for capability, loader, extension, or surface incompatibility.
Unsupported_Reason :: enum u8 {
	Vulkan_Loader_Unavailable,
	Vulkan_Version_Too_Old,
	Missing_Instance_Extension,
	Missing_Device_Extension,
	No_Compatible_Device,
	Surface_Create_Failed,
	Surface_Configuration,
	Present_Mode_Unsupported,
	Swapchain_Format_Unsupported,
	Color_Space_Unsupported,
	Texture_Format_Unsupported,
	Descriptor_Limit_Exceeded,
	Memory_Type_Unavailable,
	Feature_Unsupported,
}

// Capability or platform support error carrying a static detail string and caller location.
Unsupported_Error :: struct {
	reason:   Unsupported_Reason,
	detail:   string,
	location: runtime.Source_Code_Location,
}

// Machine-readable reason for GPU memory or resource placement failures.
Allocation_Error_Kind :: enum u8 {
	Zero_Size,
	Heap_Map_Full,          // Exceeded 64 concurrent `Gpu_Heap`s without `VK_KHR_device_address_commands`.
	Incompatible_Placement, // `create_texture` offset, size, alignment, or `memoryTypeBits` mismatch.
	Out_Of_Space,           // Suballocator (`Bump_Allocator`, `Heap_Allocator`, `Texture_Allocator`) ran out of space or slots.
}

// GPU memory allocation or placement failure carrying requested size and caller location.
Allocation_Error :: struct {
	kind:            Allocation_Error_Kind,
	requested_bytes: u64,
	location:        runtime.Source_Code_Location,
}

/*
Unified error value returned by fallible `wvk` procedures.

`nil` indicates success (standard Odin `or_return` idiom). Inspect the active variant with a type
switch or format a human-readable diagnostic via `format_error`.
*/
Error :: union {
	Vulkan_Error,
	Unsupported_Error,
	Allocation_Error,
	runtime.Allocator_Error,
}

// Formats any `Error` variant into `buf` without heap allocation. Returns `""` for `nil`.
format_error :: proc(err: Error, buf: []byte) -> string {
	mib_buf: [32]byte
	switch e in err {
	case nil:
		return ""
	case Vulkan_Error:
		sz := fmt.bprintf(mib_buf[:], " (%.2f MiB)", f64(e.byte_count) / (1024.0 * 1024.0)) if e.byte_count != 0 else ""
		return fmt.bprintf(buf, "%s failed: %v%s at %s:%d", e.operation, e.result, sz, e.location.file_path, e.location.line)
	case Unsupported_Error:
		sep := ": " if len(e.detail) > 0 else ""
		return fmt.bprintf(buf, "unsupported (%v)%s%s at %s:%d", e.reason, sep, e.detail, e.location.file_path, e.location.line)
	case Allocation_Error:
		sz := fmt.bprintf(mib_buf[:], ", %.2f MiB", f64(e.requested_bytes) / (1024.0 * 1024.0)) if e.requested_bytes != 0 else ""
		return fmt.bprintf(buf, "allocation error (%v%s) at %s:%d", e.kind, sz, e.location.file_path, e.location.line)
	case runtime.Allocator_Error:
		return fmt.bprintf(buf, "host allocator error: %v", e)
	}
	return ""
}
