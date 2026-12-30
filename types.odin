package wvk

import "base:intrinsics"
import "base:runtime"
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

// -----------------------------------------------------------------------------
// Memory & Idiomatic Odin Pointer / Slice Types
// -----------------------------------------------------------------------------

// Memory placement policy for `create_gpu_heap`.
Memory_Type :: enum u8 {
	Cpu_Visible, // Host-visible, coherent memory preferring device-local. Both `cpu` and `gpu` are valid.
	Gpu_Only,    // Device-local memory avoiding host-visible types. `range.cpu` is `nil`.
	Readback,    // Host-visible, coherent memory preferring `HOST_CACHED` for fast CPU reads.
}

// Memory placement size and alignment (in bytes) returned by `get_texture_size_align`.
Size_Align :: struct {
	size:  u64,
	align: u64,
}

/*
64-bit GPU device address interval (`ptr` + `size` in bytes) lying inside a single `Gpu_Heap`.

`ptr` is the raw 64-bit BDA pointer suitable for embedding directly in HLSL structs (`GpuPtr`).
*/
Gpu_Ptr :: struct {
	ptr:  rawptr,
	size: u64,
}

// Null / empty GPU pointer sentinel (also used for rootless draws and dispatches).
GPU_NULL :: Gpu_Ptr{}

/*
Untyped CPU + GPU memory range returned in `Gpu_Heap.range` and produced by `mem_subrange` / `ptr_advance`.

`cpu` is `nil` for `.Gpu_Only` heaps. Embeds `Gpu_Ptr` via `using` so it passes directly to commands.
*/
Mem_Ptr :: struct {
	cpu:       rawptr,
	using gpu: Gpu_Ptr,
}

/*
Typed pointer to a single element `T` in GPU memory (with optional CPU mapping).

`cpu` is `nil` for `.Gpu_Only` heaps. Embeds `Gpu_Ptr` via `using` so `root` passes directly to
`draw`, `dispatch`, `copy_memory`, etc., and `root.ptr` yields the 8-byte BDA address for shaders.
*/
Ptr :: struct($T: typeid) {
	cpu:       ^T,
	using gpu: Gpu_Ptr,
}

/*
Typed slice of contiguous `T` elements in GPU memory (with optional CPU slice).

For `.Cpu_Visible` and `.Readback` heaps, `cpu` is a standard Odin `[]T` slice usable directly with
`copy(s.cpu, ...)` and indexing `s.cpu[i]`. For `.Gpu_Only` heaps, `cpu` is `nil`; use `slice_len(s)`
which computes the element count from `s.size`.
*/
Slice :: struct($T: typeid) {
	cpu:       []T,
	using gpu: Gpu_Ptr,
}

/*
A raw GPU memory allocation returned by `create_gpu_heap`.

Copies alias the same allocation; pass one unchanged copy to `destroy_gpu_heap` exactly once.
When `VK_KHR_device_address_commands` is unavailable, at most 64 `Gpu_Heap`s may be live concurrently.
*/
Gpu_Heap :: struct {
	range: Mem_Ptr,
	owner: ^Gpu_Heap_Owner,
}

/*
An opaque GPU-only image memory block returned by `create_texture_heap`.

Copies alias the same allocation; pass one unchanged copy to `destroy_texture_heap` exactly once.
*/
Texture_Heap :: struct {
	size:  u64,
	owner: ^Texture_Heap_Owner,
}

// -----------------------------------------------------------------------------
// Queues, Synchronization & Submission
// -----------------------------------------------------------------------------

/*
Logical GPU execution queue role passed to `create_command_pool` and `submit`.

`.Main` is always available and supports graphics, compute, transfer, and presentation.
`.Compute` and `.Transfer` target dedicated async compute / copy-only hardware queues when exposed
by the device, and fall back transparently (with internal queue synchronization) to `.Main` otherwise.
*/
Queue :: enum u8 {
	Main     = 0,
	Compute  = 1,
	Transfer = 2,
}

// Identifies a monotonically increasing point on a `Timeline_Semaphore`.
Timeline_Point :: struct {
	semaphore: ^Timeline_Semaphore,
	value:     u64,
}

// Describes a queue submission for `submit` or `submit_and_present`.
Submit_Desc :: struct {
	commands:   []^Command_Buffer, // Ended command buffers to execute in order.
	waits:      []Timeline_Point,  // Optional GPU-side timeline waits covering all command stages before execution begins.
	completion: Timeline_Point,    // Required timeline point signaled after all commands in this batch complete.
}

// -----------------------------------------------------------------------------
// Formats, Textures, Samplers & Pipeline State Enums
// -----------------------------------------------------------------------------

/*
Pixel and block-compressed texture and attachment formats.

`.Undefined == 0` so zero-initialized `Format` fields trigger context-appropriate defaults
(`.Bgra8_Srgb` for swapchains, `.Rgba8_Unorm` for `Texture_Desc`, or inheriting the texture
format in `Texture_Descriptor_Desc`).
*/
Format :: enum u8 {
	Undefined = 0,

	R8_Srgb,
	Rg8_Srgb,
	Rgba8_Srgb,
	Bgra8_Srgb,

	Rgba4_Unorm,
	R5g5b5a1_Unorm,
	R5g6b5_Unorm,

	R8_Unorm,
	Rg8_Unorm,
	Rgba8_Unorm,
	Bgra8_Unorm,
	R16_Unorm,
	Rg16_Unorm,
	Rgba16_Unorm,

	R8_Uint,
	Rg8_Uint,
	Rgba8_Uint,
	Bgra8_Uint,
	R16_Uint,
	Rg16_Uint,
	Rgba16_Uint,
	R32_Uint,
	Rg32_Uint,
	Rgba32_Uint,

	R16_Float,
	Rg16_Float,
	Rgba16_Float,
	R32_Float,
	Rg32_Float,
	Rgba32_Float,

	Rgb10a2_Unorm,
	Rg11b10_Float,

	D16_Unorm,
	D24_Unorm_S8_Uint,
	D32_Float,
	S8_Uint,
	D32_Float_S8_Uint,

	Eac_Rg,
	Astc_4x4_Srgb,
	Astc_4x4_Unorm,
	Bc3_Srgb,
	Bc3_Unorm,
	Bc5_Rg,
	Bc6h_Ufloat,
	Bc6h_Sfloat,
	Bc7_Srgb,
	Bc7_Unorm,
}

// Format metadata returned by `get_texture_format_info`.
Texture_Format_Info :: struct {
	block_extent:    [2]u32,
	bytes_per_block: u32,
	depth:           bool,
	stencil:         bool,
}

/*
Returns block dimensions, bytes per block, and depth/stencil aspect flags for `format`.

Uncompressed formats have `block_extent = {1, 1}` and `bytes_per_block` equal to the pixel size.
Block-compressed formats (`Eac_Rg`, `Astc_4x4_*`, `Bc*`) have `block_extent = {4, 4}` and
`bytes_per_block = 16`. Returns `{}` for `.Undefined`.
*/
get_texture_format_info :: proc "contextless" (format: Format) -> Texture_Format_Info {
	#partial switch format {
	case .R8_Srgb, .R8_Unorm, .R8_Uint, .S8_Uint:
		return {
			block_extent    = {1, 1},
			bytes_per_block = 1,
			depth           = false,
			stencil         = format == .S8_Uint,
		}
	case .Rg8_Srgb, .Rgba4_Unorm, .R5g5b5a1_Unorm, .R5g6b5_Unorm,
	     .Rg8_Unorm, .R16_Unorm, .Rg8_Uint, .R16_Uint, .R16_Float, .D16_Unorm:
		return {
			block_extent    = {1, 1},
			bytes_per_block = 2,
			depth           = format == .D16_Unorm,
			stencil         = false,
		}
	case .Rgba8_Srgb, .Bgra8_Srgb, .Rgba8_Unorm, .Bgra8_Unorm, .Rg16_Unorm,
	     .Rgba8_Uint, .Bgra8_Uint, .Rg16_Uint, .R32_Uint, .Rg16_Float, .R32_Float,
	     .Rgb10a2_Unorm, .Rg11b10_Float, .D24_Unorm_S8_Uint, .D32_Float:
		return {
			block_extent    = {1, 1},
			bytes_per_block = 4,
			depth           = format == .D24_Unorm_S8_Uint || format == .D32_Float,
			stencil         = format == .D24_Unorm_S8_Uint,
		}
	case .Rgba16_Unorm, .Rgba16_Uint, .Rg32_Uint, .Rgba16_Float, .Rg32_Float, .D32_Float_S8_Uint:
		return {
			block_extent    = {1, 1},
			bytes_per_block = 8,
			depth           = format == .D32_Float_S8_Uint,
			stencil         = format == .D32_Float_S8_Uint,
		}
	case .Rgba32_Uint, .Rgba32_Float:
		return {
			block_extent    = {1, 1},
			bytes_per_block = 16,
		}
	case .Eac_Rg, .Astc_4x4_Srgb, .Astc_4x4_Unorm,
	     .Bc3_Srgb, .Bc3_Unorm, .Bc5_Rg, .Bc6h_Ufloat, .Bc6h_Sfloat, .Bc7_Srgb, .Bc7_Unorm:
		return {
			block_extent    = {4, 4},
			bytes_per_block = 16,
		}
	case .Undefined:
		return {}
	}
	return {}
}

// Dimensionality of a `Texture`. `.Two_D == 0` so zero-initialized `Texture_Desc` is 2D.
Texture_Type :: enum u8 {
	Two_D = 0,
	One_D,
	Three_D,
	Cube,
	Two_D_Array,
	Cube_Array,
}

// Individual usage bits combined into the `Texture_Usage` bit_set.
Texture_Usage_Flag :: enum u32 {
	Sampled                  = 0,
	Storage                  = 1,
	Color_Attachment         = 2,
	Depth_Stencil_Attachment = 3,
	Transfer_Source          = 4,
	Transfer_Destination     = 5,
}
// Bit set of allowed operations on a `Texture`. An empty `{}` in `Texture_Desc` defaults to `{.Sampled}`.
Texture_Usage :: distinct bit_set[Texture_Usage_Flag; u32]

// Selects whether `write_texture_descriptor` writes a sampled or storage image descriptor.
Texture_Descriptor_Type :: enum u8 {
	Sampled,
	Storage,
}

// Aspect selection for `Texture_Descriptor_Desc`.
Texture_Aspect :: enum u8 {
	Automatic,
	Color,
	Depth,
	Stencil,
}

// Sampling filter mode. `.Linear == 0` so zero-initialized `Sampler_Desc` uses linear filtering.
Filter :: enum u8 {
	Linear  = 0,
	Nearest = 1,
}

// Texture coordinate wrapping mode for `Sampler_Desc`.
Address_Mode :: enum u8 {
	Repeat,
	Mirrored_Repeat,
	Clamp_To_Edge,
}

// Comparison operator for depth testing, stencil testing, and comparison samplers.
Compare_Op :: enum u8 {
	Default = 0,
	Never,
	Less,
	Equal,
	Less_Equal,
	Greater,
	Not_Equal,
	Greater_Equal,
	Always,
}

// Triangle face culling mode for `Rasterization_State`.
Cull_Mode :: enum u8 {
	None,
	Clockwise,
	Counter_Clockwise,
}

// Primitive assembly topology for graphics PSOs (`Rasterization_State.topology`).
Primitive_Topology :: enum u8 {
	Triangles = 0, // Triangle list (default).
	Lines,         // Line list.
	Points,        // Point list (Vulkan 1.3 requires the vertex shader to write `PointSize`).
}

// Polygon rasterization mode for `Rasterization_State.fill_mode`.
Fill_Mode :: enum u8 {
	Solid = 0,     // Filled polygons (default).
	Wireframe,     // Wireframe outlines (requires `Device_Caps.fill_mode_non_solid`).
}

// Blend factor for `Blend_Component_State`.
Blend_Factor :: enum u8 {
	Default = 0,
	Zero,
	One,
	Source_Color,
	One_Minus_Source_Color,
	Destination_Color,
	One_Minus_Destination_Color,
	Source_Alpha,
	One_Minus_Source_Alpha,
	Destination_Alpha,
	One_Minus_Destination_Alpha,
	Source_Alpha_Saturate,
}

// Blend equation for `Blend_Component_State`.
Blend_Op :: enum u8 {
	Add,
	Subtract,
	Reverse_Subtract,
	Minimum,
	Maximum,
}

// Index element size for `draw_indexed` and `draw_indexed_indirect`.
Index_Type :: enum u8 {
	Uint16,
	Uint32,
}

// Render-pass attachment load operation.
Load_Op :: enum u8 {
	Load,
	Clear,
	Discard,
}

// Render-pass attachment store operation.
Store_Op :: enum u8 {
	Store,
	Discard,
}

// Stencil buffer update operation for `Stencil_Face_State`.
Stencil_Op :: enum u8 {
	Keep,
	Zero,
	Replace,
	Increment_Clamp,
	Decrement_Clamp,
	Invert,
	Increment_Wrap,
	Decrement_Wrap,
}

// Pipeline execution stages combined into `Stage` for `barrier` and `write_timestamp`.
Stage_Flag :: enum u64 {
	Indirect            = 0,
	Index_Input         = 1,
	Vertex              = 2,
	Depth_Stencil_Tests = 3,
	Fragment            = 4,
	Color_Output        = 5,
	Compute             = 6,
	Transfer            = 7,
	Host                = 8,
	All_Commands        = 9,
	Dispatch_Indirect   = 10,
}
Stage :: distinct bit_set[Stage_Flag; u64]

// Memory access scopes combined into `Access` for `barrier`.
Access_Flag :: enum u64 {
	Transfer_Read       = 0,
	Transfer_Write      = 1,
	Shader_Read         = 2,
	Shader_Write        = 3,
	Color_Read          = 4,
	Color_Write         = 5,
	Depth_Stencil_Read  = 6,
	Depth_Stencil_Write = 7,
	Indirect_Read       = 8,
	Index_Read          = 9,
	Host_Read           = 10,
	Descriptor_Read     = 11,
	Host_Write          = 12,
}
Access :: distinct bit_set[Access_Flag; u64]

// -----------------------------------------------------------------------------
// Capabilities, Presentation & Resource Descriptors
// -----------------------------------------------------------------------------

// Immutable device capabilities, queue availability, alignments, and optional hardware feature flags.
Device_Caps :: struct {
	device_name:                        string,
	has_dedicated_compute_queue:        bool,   // `true` if `Queue.Compute` runs on a dedicated hardware queue family.
	has_dedicated_transfer_queue:       bool,   // `true` if `Queue.Transfer` runs on a dedicated copy-only queue family.
	copy_texture_granularity:           [3]u32, // Texel-block alignment for dedicated `.Transfer` queue (except mip edges); `{1, 1, 1}` if none.
	max_push_data_size:                 u64,
	max_sampled_descriptors:            u32,    // Maximum texture slots per `Texture_Descriptor_Heap` (sampled or storage).
	max_storage_descriptors:            u32,    // Maximum storage image slots per `Texture_Descriptor_Heap`.
	max_sampler_descriptors:            u32,    // Maximum sampler slots per `Sampler_Descriptor_Heap`.
	texture_heap_alignment:             u64,
	timestamp_period_ns:                f32,
	sub_texel_precision_bits:           u32,
	image_cube_array:                   bool,
	texture_compression_bc:             bool,
	texture_compression_astc:           bool,
	storage_input_output16:             bool,
	vertex_pipeline_stores_and_atomics: bool,
	shader_demote_to_helper_invocation: bool,
	draw_indirect_count:                bool, // Optional Vulkan 1.2 core: check before `draw_*_indirect_count`.
	depth_clamp:                        bool, // Optional Vulkan 1.0 core: check before `Rasterization_State.depth_clamp`.
	fill_mode_non_solid:                bool, // Optional Vulkan 1.0 core: check before `Fill_Mode.Wireframe`.
	storage_push_constant16:            bool, // Optional Vulkan 1.1 core: 16-bit push constant storage (not required for 64-bit BDA roots).
	unified_image_layouts:              bool, // `true` when `VK_KHR_unified_image_layouts` is enabled.
	has_swapchain_maintenance:          bool, // `true` when `VK_KHR/EXT_swapchain_maintenance1` is enabled.
	descriptor_buffer_fallback:         bool, // `false` = native `VK_EXT_descriptor_heap`; `true` = `VK_EXT_descriptor_buffer` fallback.
}

// Swapchain presentation color space.
Color_Space :: enum u32 {
	Srgb,
	Extended_Srgb_Linear,
}

// Swapchain presentation mode controlling vertical sync and queuing behavior.
Present_Mode :: enum u8 {
	Fifo = 0,     // Strict VSync (always supported by Vulkan).
	Fifo_Relaxed, // Adaptive VSync (tears only if a frame misses VBlank).
	Mailbox,      // Low-latency triple-buffered VSync without tearing.
	Immediate,    // VSync off (lowest latency; tearing possible).
}

// Bit set of supported swapchain presentation modes returned by `get_supported_present_modes`.
Present_Modes :: distinct bit_set[Present_Mode; u8]

// Cross-platform window surface setup passed in `Device_Desc.present`.
Present_Setup :: struct {
	instance_extensions: []cstring,
	create_surface:      proc(instance: vk.Instance, userdata: rawptr) -> vk.SurfaceKHR,
	userdata:            rawptr,
	width:               u32,
	height:              u32,
}

// Configuration descriptor for `create_device`.
Device_Desc :: struct {
	present:                       Maybe(Present_Setup),
	swapchain_format:              Format,
	swapchain_color_space:         Color_Space,
	present_mode:                  Present_Mode,
	desired_swapchain_image_count: u32,
	timestamp_query_count:         u32,
}

// Surface pre-rotation baked into the swapchain relative to the display's natural orientation.
// On desktop and portrait mobile surfaces this is `.Identity`; on rotated mobile surfaces
// (e.g. Android landscape) the application pre-rotates clip space by this transform for zero
// compositor overhead.
Surface_Transform :: enum u8 {
	Identity   = 0,
	Rotate_90  = 1,
	Rotate_180 = 2,
	Rotate_270 = 3,
}

// Returns the 2D clip-space pre-rotation matrix matching `transform` (det = +1, preserves winding).
// Supports any Odin float type (`f16`, `f32`, `f64`, etc.) via `$T`.
surface_transform_matrix_typed :: proc "contextless" (
	transform: Surface_Transform,
	$T: typeid,
) -> matrix[4, 4]T where intrinsics.type_is_float(T) {
	switch transform {
	case .Identity:
		return (matrix[4, 4]T)(1)
	case .Rotate_90:
		return matrix[4, 4]T{
			0, -1, 0, 0,
			1,  0, 0, 0,
			0,  0, 1, 0,
			0,  0, 0, 1,
		}
	case .Rotate_180:
		return matrix[4, 4]T{
			-1,  0, 0, 0,
			 0, -1, 0, 0,
			 0,  0, 1, 0,
			 0,  0, 0, 1,
		}
	case .Rotate_270:
		return matrix[4, 4]T{
			 0, 1, 0, 0,
			-1, 0, 0, 0,
			 0, 0, 1, 0,
			 0, 0, 0, 1,
		}
	}
	return (matrix[4, 4]T)(1)
}

surface_transform_matrix_f16 :: proc "contextless" (transform: Surface_Transform) -> matrix[4, 4]f16 {
	return surface_transform_matrix_typed(transform, f16)
}

surface_transform_matrix_f32 :: proc "contextless" (transform: Surface_Transform) -> matrix[4, 4]f32 {
	return surface_transform_matrix_typed(transform, f32)
}

surface_transform_matrix_f64 :: proc "contextless" (transform: Surface_Transform) -> matrix[4, 4]f64 {
	return surface_transform_matrix_typed(transform, f64)
}

/*
Returns the 2D clip-space pre-rotation matrix matching `transform`, accepting:
- `(transform)` -> `matrix[4, 4]f32`
- `(transform, T)` -> `matrix[4, 4]T` for any float type `T` (`f16`, `f32`, `f64`, ...)
*/
surface_transform_matrix :: proc {
	surface_transform_matrix_f32,
	surface_transform_matrix_typed,
}

// Acquired swapchain image returned by `acquire`.
Swapchain_Frame :: struct {
	render_view:   ^Render_View,
	extent:        [2]u32,
	pre_transform: Surface_Transform,
}

// Describes a placed texture for `get_texture_size_align` and `create_texture`.
Texture_Desc :: struct {
	type:           Texture_Type,
	extent:         [3]u32,
	mip_levels:     u32,
	layer_count:    u32,
	format:         Format,
	mutable_format: bool, // Allow all format-compatible views (may disable hardware color compression on some GPUs).
	srgb_views:     bool, // Allow only the paired sRGB/UNORM view format (preserves hardware color compression).
	usage:          Texture_Usage,
}

// Selects the format override, mip level, and physical array/cube slice for `create_render_view`.
Render_View_Desc :: struct {
	format:    Format, // `.Undefined` (0) inherits `texture.format`.
	mip_level: u32,
	slice:     u32,
}

// Subresource and format overrides for `write_texture_descriptor`.
Texture_Descriptor_Desc :: struct {
	format:      Format,
	aspect:      Texture_Aspect,
	base_mip:    u32,
	mip_count:   u32,
	base_layer:  u32,
	layer_count: u32,
}

// Region and memory layout description for `copy_memory_to_texture` and `copy_texture_to_memory`.
Texture_Copy_Desc :: struct {
	mip_level:         u32,
	base_slice:        u32,
	slice_count:       u32,
	offset:            [3]u32,
	extent:            [3]u32,
	row_pitch_bytes:   u64,
	slice_pitch_bytes: u64,
}

// Region description for `copy_texture` (texture-to-texture GPU copy).
Texture_To_Texture_Copy_Desc :: struct {
	src_mip_level:  u32,
	src_base_slice: u32,            // Physical source slice; cube faces are individual slices.
	src_offset:     [3]u32,
	dst_mip_level:  u32,
	dst_base_slice: u32,            // Physical destination slice; cube faces are individual slices.
	dst_offset:     [3]u32,
	slice_count:    u32,            // Zero selects every remaining slice (`min` of src/dst).
	extent:         [3]u32,         // Zero components select the remaining source mip extent.
	aspect:         Texture_Aspect, // `.Automatic` copies all aspects of the texture format.
}

// Sampler configuration encoded by `write_sampler_descriptor`.
Sampler_Desc :: struct {
	min_filter:      Filter,
	mag_filter:      Filter,
	mip_filter:      Filter,
	address_u:       Address_Mode,
	address_v:       Address_Mode,
	address_w:       Address_Mode,
	anisotropic:     bool,
	compare_enabled: bool,
	compare:         Compare_Op,
}

// Color or alpha channel blend equation for `Blend_State`.
Blend_Component_State :: struct {
	source:      Blend_Factor,
	destination: Blend_Factor,
	operation:   Blend_Op,
}

// Per-target blend configuration for `Color_Target_Desc`.
Blend_State :: struct {
	enabled: bool,
	color:   Blend_Component_State,
	alpha:   Blend_Component_State,
}

// Describes one color attachment slot in `Graphics_PSO_Desc`.
Color_Target_Desc :: struct {
	format:     Format,
	blend:      Blend_State,
	write_mask: Maybe(u8),
}

// Fixed-function rasterization state baked into graphics PSOs.
Rasterization_State :: struct {
	cull:                Cull_Mode,
	fill_mode:           Fill_Mode,          // Defaults to `.Solid`; `.Wireframe` requires `Device_Caps.fill_mode_non_solid`.
	topology:            Primitive_Topology, // Defaults to `.Triangles`.
	depth_clamp:         bool,               // Requires `Device_Caps.depth_clamp`.
	depth_bias_constant: f32,
	depth_bias_clamp:    f32,
	depth_bias_slope:    f32,
}

// Dynamic viewport rectangle for `set_viewport`.
Viewport :: struct {
	x:         f32,
	y:         f32,
	width:     f32,
	height:    f32,
	min_depth: f32,
	max_depth: f32,
}

// Dynamic scissor rectangle for `set_scissor`.
Scissor :: struct {
	x:      i32,
	y:      i32,
	width:  u32,
	height: u32,
}

// Front- or back-face stencil operations for `Depth_Stencil_State`.
Stencil_Face_State :: struct {
	compare:    Compare_Op,
	fail:       Stencil_Op,
	pass:       Stencil_Op,
	depth_fail: Stencil_Op,
	reference:  u8,
}

// Dynamic depth and stencil state passed to `set_depth_stencil`.
Depth_Stencil_State :: struct {
	depth_test:         bool,
	depth_write:        bool,
	depth_compare:      Compare_Op,
	stencil_test:       bool,
	stencil_read_mask:  Maybe(u8),
	stencil_write_mask: Maybe(u8),
	front:              Stencil_Face_State,
	back:               Stencil_Face_State,
}

// Precompiled SPIR-V bytecode and entry point for PSO creation.
Shader_Stage :: struct {
	code:        []byte,
	entry_point: cstring,
}

// Pipeline descriptor for `create_graphics_pso`.
Graphics_PSO_Desc :: struct {
	vertex:         Shader_Stage,
	fragment:       Shader_Stage,
	color_targets:  []Color_Target_Desc,
	depth_format:   Format,
	stencil_format: Format,
	rasterization:  Rasterization_State,
}

// RGBA clear color (`[4]f32`).
Clear_Color :: [4]f32

// Color attachment description for `Rendering_Desc`.
Color_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       Clear_Color,
}

// Depth attachment description for `Rendering_Desc`.
Depth_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       f32,
}

// Stencil attachment description for `Rendering_Desc`.
Stencil_Attachment :: struct {
	render_view: ^Render_View,
	load:        Load_Op,
	store:       Store_Op,
	clear:       u8,
}

// Render-pass attachments passed to `begin_render_pass`.
Rendering_Desc :: struct {
	colors:  []Color_Attachment,
	depth:   Depth_Attachment,
	stencil: Stencil_Attachment,
}

// Flags combined into `Rendering_Flags` for split (suspending/resuming) render passes.
Rendering_Flag :: enum u32 {
	Suspending = 1,
	Resuming   = 2,
}
Rendering_Flags :: distinct bit_set[Rendering_Flag; u32]

// -----------------------------------------------------------------------------
// Public Opaque Resource Handle Types
// -----------------------------------------------------------------------------

// Application-owned bindless texture descriptor heap (native `VK_EXT_descriptor_heap` or fallback `VK_EXT_descriptor_buffer`).
Texture_Descriptor_Heap :: struct {
	state:          ^Device,
	storage:        Gpu_Heap,
	descriptors:    []byte,
	objects:        []^Descriptor_Object,
	capacity:       u32,
	storage_offset: vk.DeviceSize,
}

// Application-owned bindless sampler descriptor heap (native `VK_EXT_descriptor_heap` or fallback `VK_EXT_descriptor_buffer`).
Sampler_Descriptor_Heap :: struct {
	state:       ^Device,
	storage:     Gpu_Heap,
	descriptors: []byte,
	objects:     []^Descriptor_Object,
	capacity:    u32,
}

// Opaque 64-bit timeline semaphore handle created with `create_timeline_semaphore`.
Timeline_Semaphore :: struct {
	state:     ^Device,
	semaphore: vk.Semaphore,
}

// Opaque one-shot command buffer handle obtained from `begin_commands` and invalidated on `reset_command_pool`.
Command_Buffer :: struct {
	state:                  ^Device,
	next:                   ^Command_Buffer,
	command_pool:           vk.CommandPool,
	command_buffer:         vk.CommandBuffer,
	epilogue:               vk.CommandBuffer,
	family_index:           u32,
	queue_flags:            vk.QueueFlags,
	timestamp_pool:         vk.QueryPool,
	timestamp_destinations: []^u64,
	timestamp_results:      []u64,
	timestamp_count:        u32,
	swapchain:              ^Swapchain,
	bound_texture_heap:     ^Texture_Descriptor_Heap,
	bound_sampler_heap:     ^Sampler_Descriptor_Heap,
	pending_barrier:        vk.MemoryBarrier2,
	acquire_barrier:        vk.ImageMemoryBarrier2,
	submitted:              bool,
	has_epilogue:           bool,
}

// Opaque transient command pool handle created with `create_command_pool`.
Command_Pool :: struct {
	allocator:    runtime.Allocator,
	state:        ^Device,
	command_pool: vk.CommandPool,
	family_index: u32,
	queue_flags:  vk.QueueFlags,
	first:        ^Command_Buffer,
	last:         ^Command_Buffer,
	next_buffer:  ^Command_Buffer,
	timestamps:   bool,
}

// Opaque placed texture handle created with `create_texture`.
Texture :: struct {
	state:                 ^Device,
	image:                 vk.Image,
	width:                 u32,
	height:                u32,
	depth:                 u32,
	mip_levels:            u32,
	layer_count:           u32,
	type:                  Texture_Type,
	format:                Format,
	depth_only_attachment: bool,
}

// Opaque 2D render attachment view created with `create_render_view` or owned by a swapchain (`acquire`).
Render_View :: struct {
	state:                 ^Device,
	view:                  vk.ImageView,
	width:                 u32,
	height:                u32,
	swapchain_view:        bool,
	depth_only_attachment: bool,
}

// Opaque graphics or compute pipeline state object created with `create_*_pso`.
PSO :: struct {
	state:      ^Device,
	pso:        vk.Pipeline,
	bind_point: vk.PipelineBindPoint,
}

// Opaque Vulkan 1.3 device state created with `create_device` and destroyed with `destroy_device`.
Device :: struct {
	allocator:                         runtime.Allocator,
	instance:                          vk.Instance,
	debug_messenger:                   vk.DebugUtilsMessengerEXT,
	physical_device:                   vk.PhysicalDevice,
	device:                            vk.Device,
	queues:                            [dynamic; QUEUE_TYPE_COUNT]Physical_Queue,
	queue_slots:                       [Queue]u32,
	surface:                           vk.SurfaceKHR,
	queue_families:                    [dynamic; QUEUE_TYPE_COUNT]u32,
	timestamp_query_count:             u32,
	memory_properties:                 vk.PhysicalDeviceMemoryProperties,
	physical_properties:               vk.PhysicalDeviceProperties,
	device_name_buf:                   [vk.MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
	descriptor_heap:                   bool,
	maintenance5:                      bool,
	heap_properties:                   vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	descriptor_properties:             vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	resource_descriptor_stride:        u64,
	sampler_descriptor_stride:         u64,
	descriptor_layouts:                [3]vk.DescriptorSetLayout,
	descriptor_offsets:                [3]vk.DeviceSize,
	descriptor_counts:                 [3]u32,
	pipeline_layout:                   vk.PipelineLayout,
	buffer_map:                        ^Buffer_Address_Map,
	max_sampled_descriptors:           u32,
	max_storage_descriptors:           u32,
	max_sampler_descriptors:           u32,
	max_timeline_value_difference:     u64,
	texture_heap_alignment:            u64,
	texture_memory_type:               u32,
	caps:                              Device_Caps,
	format_features:                   [FORMAT_COUNT]vk.FormatFeatureFlags2,
	texture_compression_etc2:          bool,
	swapchain_color_space_enabled:     bool,
	swapchain_maintenance:             bool,
	presentation_retirement:           vk.Semaphore,
	presentation_retirement_value:     u64,
	completed_presentation_retirement: u64,
	swapchain_delete_queue:            Swapchain_Delete_Queue,
	present_contexts:                  [MAX_SWAPCHAIN_IMAGES]Present_Context,
	retired_swapchains:                [MAX_SWAPCHAIN_IMAGES]Retired_Swapchain,
	swapchain:                         ^Swapchain,
	acquired_swapchain:                ^Swapchain,
	present_context_count:             u32,
	next_present_context:              u32,
}
