#+private
package wvk

import "base:intrinsics"
import "core:container/queue"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Pure Functional Core (Logan Smith Method)
// - ZERO `vk.*` procedure calls (only Vulkan data types / enums)
// - ZERO mutable global state
// - 100% `proc "contextless"` (compiler-verified absence of implicit `context`)
// - Explicit narrow inputs and direct return values (except `pNext` struct init)
// -----------------------------------------------------------------------------

MAX_DEVICE_EXTENSIONS      :: 512
MAX_INSTANCE_EXTENSIONS    :: 256
MAX_INSTANCE_LAYERS        :: 64
MAX_PHYSICAL_DEVICES       :: 32
MAX_QUEUE_FAMILIES         :: 64
QUEUE_TYPE_COUNT           :: 3 // Main, Compute, Transfer.
MAX_COLOR_ATTACHMENTS      :: 8
MAX_SWAPCHAIN_IMAGES       :: 8
DEFAULT_PRESENT_CONTEXTS   :: 2
GPU_ALLOCATION_ALIGNMENT   :: 16
MAX_SURFACE_FORMATS        :: 256 // Wayland HDR/color-management can expose > 128 format/colorSpace pairs.
MAX_SURFACE_PRESENT_MODES  :: 16
FORMAT_COUNT               :: len(Format)
MAX_DESCRIPTOR_HEAP_SLOTS  :: 1 << 20
SHADER_PACKAGE_MAGIC       :: u32(0x534B5657) // "WVKS"
SHADER_PACKAGE_VERSION     :: u32(1)
SPIRV_MAGIC                :: u32(0x07230203)
WVK_SHADER_STAGES          :: vk.ShaderStageFlags_ALL_GRAPHICS + {.COMPUTE}

when ODIN_PLATFORM_SUBTARGET == .Android {
	SWAPCHAIN_RENDER_LAYOUT :: vk.ImageLayout.COLOR_ATTACHMENT_OPTIMAL
	DEPTH_RENDER_LAYOUT     :: vk.ImageLayout.DEPTH_STENCIL_ATTACHMENT_OPTIMAL
} else {
	SWAPCHAIN_RENDER_LAYOUT :: vk.ImageLayout.GENERAL
	DEPTH_RENDER_LAYOUT     :: vk.ImageLayout.GENERAL
}

UNIVERSAL_BUFFER_USAGE           :: vk.BufferUsageFlags{.SHADER_DEVICE_ADDRESS, .INDEX_BUFFER, .INDIRECT_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}
ADDRESS_FLAGS                    :: vk.AddressCommandFlagsKHR{.FULLY_BOUND}
CPU_VISIBLE_REQUIRED_PROPERTIES  :: vk.MemoryPropertyFlags{.HOST_VISIBLE, .HOST_COHERENT}
CPU_VISIBLE_PREFERRED_PROPERTIES :: vk.MemoryPropertyFlags{.DEVICE_LOCAL}
FORBIDDEN_MEMORY_PROPERTIES      :: vk.MemoryPropertyFlags{.LAZILY_ALLOCATED, .PROTECTED, .DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD}

// Compile-time feature override flags, captured once at the root via `default_feature_overrides()`.
WVK_MINIMAL_PROFILE                   :: #config(WVK_MINIMAL_PROFILE, false)
WVK_DISABLE_DESCRIPTOR_HEAP           :: #config(WVK_DISABLE_DESCRIPTOR_HEAP, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DEVICE_ADDRESS_COMMANDS   :: #config(WVK_DISABLE_DEVICE_ADDRESS_COMMANDS, WVK_MINIMAL_PROFILE)
WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS     :: #config(WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS, WVK_MINIMAL_PROFILE)
WVK_DISABLE_VERTEX_STORES             :: #config(WVK_DISABLE_VERTEX_STORES, WVK_MINIMAL_PROFILE)
WVK_DISABLE_SHADER_DEMOTE             :: #config(WVK_DISABLE_SHADER_DEMOTE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_MULTI_QUEUE               :: #config(WVK_DISABLE_MULTI_QUEUE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DRAW_INDIRECT_COUNT       :: #config(WVK_DISABLE_DRAW_INDIRECT_COUNT, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DEPTH_CLAMP               :: #config(WVK_DISABLE_DEPTH_CLAMP, WVK_MINIMAL_PROFILE)
WVK_DISABLE_WIREFRAME                 :: #config(WVK_DISABLE_WIREFRAME, WVK_MINIMAL_PROFILE)
WVK_DISABLE_SWAPCHAIN_MAINTENANCE     :: #config(WVK_DISABLE_SWAPCHAIN_MAINTENANCE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE :: #config(WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE, false)

// Explicit value passing for feature overrides so pure leaf functions never read global `#config` flags.
Feature_Overrides :: struct {
	disable_descriptor_heap:           bool,
	disable_device_address_commands:   bool,
	disable_unified_image_layouts:     bool,
	disable_vertex_stores:             bool,
	disable_shader_demote:             bool,
	disable_multi_queue:               bool,
	disable_draw_indirect_count:       bool,
	disable_depth_clamp:               bool,
	disable_wireframe:                 bool,
	disable_swapchain_maintenance:     bool,
	disable_khr_swapchain_maintenance: bool,
}

default_feature_overrides :: proc "contextless" () -> Feature_Overrides {
	return {
		disable_descriptor_heap           = WVK_DISABLE_DESCRIPTOR_HEAP,
		disable_device_address_commands   = WVK_DISABLE_DEVICE_ADDRESS_COMMANDS,
		disable_unified_image_layouts     = WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS,
		disable_vertex_stores             = WVK_DISABLE_VERTEX_STORES,
		disable_shader_demote             = WVK_DISABLE_SHADER_DEMOTE,
		disable_multi_queue               = WVK_DISABLE_MULTI_QUEUE,
		disable_draw_indirect_count       = WVK_DISABLE_DRAW_INDIRECT_COUNT,
		disable_depth_clamp               = WVK_DISABLE_DEPTH_CLAMP,
		disable_wireframe                 = WVK_DISABLE_WIREFRAME,
		disable_swapchain_maintenance     = WVK_DISABLE_SWAPCHAIN_MAINTENANCE,
		disable_khr_swapchain_maintenance = WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE,
	}
}

// -----------------------------------------------------------------------------
// Internal Data Structures
// -----------------------------------------------------------------------------

Descriptor_Heap_Kind :: enum u8 {
	Texture,
	Sampler,
}

Descriptor_Object :: struct {
	view:       vk.ImageView,
	sampler:    vk.Sampler,
	references: u32,
}

Backing_Buffer :: struct {
	buffer:  vk.Buffer,
	memory:  vk.DeviceMemory,
	mapped:  rawptr,
	address: vk.DeviceAddress,
}

Deferred_Swapchain_Image :: struct {
	retire_value: u64,
	swapchain:    vk.SwapchainKHR,
	view:         vk.ImageView,
}

Swapchain_Delete_Queue :: queue.Queue(Deferred_Swapchain_Image)

Retired_Swapchain :: struct {
	handle: vk.SwapchainKHR,
	views:  [dynamic; MAX_SWAPCHAIN_IMAGES]vk.ImageView,
}

Gpu_Heap_Owner :: struct {
	state:   ^Device,
	backing: Backing_Buffer,
	record:  ^Buffer_Record,
}

Texture_Heap_Owner :: struct {
	state:  ^Device,
	memory: vk.DeviceMemory,
}

Physical_Queue :: struct {
	mutex:                sync.Mutex,
	queue:                vk.Queue,
	family_index:         u32,
	flags:                vk.QueueFlags,
	timestamps:           bool,
	command_submit_infos: [dynamic]vk.CommandBufferSubmitInfo,
	wait_submit_infos:    [dynamic]vk.SemaphoreSubmitInfo,
}

Present_Context :: struct {
	acquired:        vk.Semaphore,
	rendered:        vk.Semaphore,
	presented:       vk.Fence,
	swapchain:       vk.SwapchainKHR,
	present_pending: bool,
}

Swapchain :: struct {
	state:                    ^Device,
	handle:                   vk.SwapchainKHR,
	images:                   [MAX_SWAPCHAIN_IMAGES]vk.Image,
	rendered:                 [MAX_SWAPCHAIN_IMAGES]vk.Semaphore, // Used only when `!device.swapchain_maintenance`.
	render_views:             [MAX_SWAPCHAIN_IMAGES]Render_View,
	initialized:              [MAX_SWAPCHAIN_IMAGES]bool,
	image_count:              u32,
	image_index:              u32,
	width:                    u32,
	height:                   u32,
	fallback_width:           u32,
	fallback_height:          u32,
	has_fallback_extent:      bool,
	format:                   Format,
	color_space:              vk.ColorSpaceKHR,
	present_mode:             vk.PresentModeKHR,
	supported_present_modes:  Present_Modes,
	compatible_present_modes: [dynamic; MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR,
	transform:                vk.SurfaceTransformFlagsKHR,
	composite_alpha:          vk.CompositeAlphaFlagsKHR,
	present_context:          ^Present_Context,
	transition_commands:      ^Command_Buffer,
	acquired:                 bool,
	recreate_required:        bool,
}

Queried_Features :: struct {
	core:                  vk.PhysicalDeviceFeatures2,
	vulkan11:              vk.PhysicalDeviceVulkan11Features,
	vulkan12:              vk.PhysicalDeviceVulkan12Features,
	vulkan13:              vk.PhysicalDeviceVulkan13Features,
	maintenance5:          vk.PhysicalDeviceMaintenance5Features,
	descriptor_heap:       vk.PhysicalDeviceDescriptorHeapFeaturesEXT,
	untyped_pointers:      vk.PhysicalDeviceShaderUntypedPointersFeaturesKHR,
	descriptor_buffer:     vk.PhysicalDeviceDescriptorBufferFeaturesEXT,
	address_commands:      vk.PhysicalDeviceDeviceAddressCommandsFeaturesKHR,
	unified_image_layouts: vk.PhysicalDeviceUnifiedImageLayoutsFeaturesKHR,
	swapchain_maintenance: vk.PhysicalDeviceSwapchainMaintenance1FeaturesKHR,
}

Feature_Chain_Flags :: struct {
	maintenance5:          bool,
	descriptor_heap:       bool,
	descriptor_buffer:     bool,
	address_commands:      bool,
	unified_image_layouts: bool,
	swapchain_maintenance: bool,
}

Candidate_Ext_Support :: struct {
	has_surface:            bool,
	swapchain:              bool,
	khr_swapchain_maint:    bool,
	ext_swapchain_maint:    bool,
	heap:                   bool,
	untyped_pointers:       bool,
	maintenance5:           bool,
	descriptor_buffer:      bool,
	address_commands:       bool,
	unified_image_layouts:  bool,
}

Queue_Selection :: struct {
	families:    [QUEUE_TYPE_COUNT]u32,
	flags:       [QUEUE_TYPE_COUNT]vk.QueueFlags,
	present:     [QUEUE_TYPE_COUNT]bool,
	timestamps:  [QUEUE_TYPE_COUNT]bool,
	granularity: [3]u32,
}

Candidate :: struct {
	physical_device:           vk.PhysicalDevice,
	queues:                    Queue_Selection,
	properties:                vk.PhysicalDeviceProperties,
	memory_properties:         vk.PhysicalDeviceMemoryProperties,
	vulkan12_properties:       vk.PhysicalDeviceVulkan12Properties,
	heap_properties:           vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	descriptor_properties:     vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	caps:                      Device_Caps,
	descriptor_heap:           bool,
	maintenance5:              bool,
	needs_maintenance5_ext:    bool,
	address_commands:          bool,
	texture_compression_etc2:  bool,
	khr_swapchain_maintenance: bool,
	missing_extension:         string,
	rejection_reason:          string,
}

Prepared_Texture :: struct {
	view_formats: [FORMAT_COUNT]vk.Format,
	format_list:  vk.ImageFormatListCreateInfo,
	image_info:   vk.ImageCreateInfo,
}

Descriptor_Limits :: struct {
	resource_stride: u64,
	sampler_stride:  u64,
	max_sampled:     u32,
	max_storage:     u32,
	max_sampler:     u32,
}

Descriptor_Heap_Alloc_Spec :: struct {
	usage:        vk.BufferUsageFlags,
	alignment:    u64,
	backing_size: vk.DeviceSize,
}

// -----------------------------------------------------------------------------
// Pure Error Constructors & Math Helpers
// -----------------------------------------------------------------------------

vk_check :: proc "contextless" (result: vk.Result, operation: string, byte_count: u64 = 0, loc := #caller_location) -> Error {
	if result == .SUCCESS do return nil
	return Vulkan_Error{result = result, operation = operation, byte_count = byte_count, location = loc}
}

unsupported_err :: proc "contextless" (reason: Unsupported_Reason, detail: string = "", loc := #caller_location) -> Error {
	return Unsupported_Error{reason = reason, detail = detail, location = loc}
}

alloc_err :: proc "contextless" (kind: Allocation_Error_Kind, requested_bytes: u64 = 0, loc := #caller_location) -> Error {
	return Allocation_Error{kind = kind, requested_bytes = requested_bytes, location = loc}
}

align_up :: proc "contextless" (value, alignment: u64, loc := #caller_location) -> u64 {
	assert_contextless(alignment != 0, "align_up alignment must be non-zero", loc)
	return ((value + alignment - 1) / alignment) * alignment
}

divide_up :: proc "contextless" (value, divisor: u64, loc := #caller_location) -> u64 {
	assert_contextless(divisor != 0, "divide_up divisor must be non-zero", loc)
	return value / divisor + (1 if value % divisor != 0 else 0)
}

mip_extent :: #force_inline proc "contextless" (width, height, depth, mip: u32) -> [3]u32 {
	return {max(width >> mip, 1), max(height >> mip, 1), max(depth >> mip, 1)}
}

// -----------------------------------------------------------------------------
// Pure Enum Lookup Tables & Conversion Leaves
// -----------------------------------------------------------------------------

@(rodata) VK_IMAGE_TYPES    := [Texture_Type]vk.ImageType{.Two_D = .D2, .One_D = .D1, .Three_D = .D3, .Cube = .D2, .Two_D_Array = .D2, .Cube_Array = .D2}
@(rodata) VK_VIEW_TYPES     := [Texture_Type]vk.ImageViewType{.Two_D = .D2, .One_D = .D1, .Three_D = .D3, .Cube = .CUBE, .Two_D_Array = .D2_ARRAY, .Cube_Array = .CUBE_ARRAY}
@(rodata) VK_TOPOLOGIES     := [Primitive_Topology]vk.PrimitiveTopology{.Triangles = .TRIANGLE_LIST, .Lines = .LINE_LIST, .Points = .POINT_LIST}
@(rodata) VK_PRESENT_MODES  := [Present_Mode]vk.PresentModeKHR{.Fifo = .FIFO, .Fifo_Relaxed = .FIFO_RELAXED, .Mailbox = .MAILBOX, .Immediate = .IMMEDIATE}
@(rodata) DEVICE_TYPE_SCORE := [vk.PhysicalDeviceType]int{.OTHER = 1, .INTEGRATED_GPU = 3, .DISCRETE_GPU = 4, .VIRTUAL_GPU = 2, .CPU = 0}

to_vk_format        :: #force_inline proc "contextless" (f: Format) -> vk.Format           { return FORMAT_TABLE[f].vk_format }
srgb_view_pair      :: #force_inline proc "contextless" (f: Format) -> Format              { return FORMAT_TABLE[f].srgb_pair }
texture_compression :: #force_inline proc "contextless" (f: Format) -> Texture_Compression { return FORMAT_TABLE[f].compression }
has_depth_aspect    :: #force_inline proc "contextless" (f: Format) -> bool                { return FORMAT_TABLE[f].depth }
has_stencil_aspect  :: #force_inline proc "contextless" (f: Format) -> bool                { return FORMAT_TABLE[f].stencil }

compatible_view_formats :: proc "contextless" (image_format, view_format: Format) -> bool {
	if image_format == view_format do return true
	img, view := FORMAT_TABLE[image_format], FORMAT_TABLE[view_format]
	if img.depth || img.stencil || view.depth || view.stencil do return false
	if img.block_extent.x == 1 && view.block_extent.x == 1 {
		return img.bytes_per_block != 0 && img.bytes_per_block == view.bytes_per_block
	}
	return (img.srgb_pair != .Undefined && img.srgb_pair == view_format) ||
	       (image_format == .Bc6h_Ufloat && view_format == .Bc6h_Sfloat) ||
	       (image_format == .Bc6h_Sfloat && view_format == .Bc6h_Ufloat)
}

image_aspects :: proc "contextless" (format: Format) -> vk.ImageAspectFlags {
	m := FORMAT_TABLE[format]
	res: vk.ImageAspectFlags
	if m.depth   do res += {.DEPTH}
	if m.stencil do res += {.STENCIL}
	return {.COLOR} if res == {} else res
}

copy_texture_aspects :: proc "contextless" (format: Format, aspect: Texture_Aspect) -> vk.ImageAspectFlags {
	switch aspect {
	case .Automatic: return image_aspects(format)
	case .Color:     return {.COLOR}
	case .Depth:     return {.DEPTH}
	case .Stencil:   return {.STENCIL}
	}
	return image_aspects(format)
}

resolve_descriptor_aspect :: proc "contextless" (format: Format, aspect: Texture_Aspect) -> vk.ImageAspectFlags {
	if aspect != .Automatic do return copy_texture_aspects(format, aspect)
	if has_depth_aspect(format)   do return {.DEPTH}
	if has_stencil_aspect(format) do return {.STENCIL}
	return {.COLOR}
}

required_format_features :: proc "contextless" (usage: Texture_Usage) -> vk.FormatFeatureFlags2 {
	res: vk.FormatFeatureFlags2
	if .Sampled in usage                  do res += {.SAMPLED_IMAGE}
	if .Storage in usage                  do res += {.STORAGE_IMAGE, .STORAGE_READ_WITHOUT_FORMAT, .STORAGE_WRITE_WITHOUT_FORMAT}
	if .Color_Attachment in usage         do res += {.COLOR_ATTACHMENT}
	if .Depth_Stencil_Attachment in usage do res += {.DEPTH_STENCIL_ATTACHMENT}
	if .Transfer_Source in usage          do res += {.TRANSFER_SRC}
	if .Transfer_Destination in usage     do res += {.TRANSFER_DST}
	return res
}

has_valid_texture_usage_bits :: proc "contextless" (usage: Texture_Usage) -> bool {
	known :: Texture_Usage{.Sampled, .Storage, .Color_Attachment, .Depth_Stencil_Attachment, .Transfer_Source, .Transfer_Destination}
	return usage != {} && (usage - known) == {}
}

#assert(len(Address_Mode) == 3 &&
		int(Address_Mode.Repeat) == int(vk.SamplerAddressMode.REPEAT) &&
		int(Address_Mode.Mirrored_Repeat) == int(vk.SamplerAddressMode.MIRRORED_REPEAT) &&
		int(Address_Mode.Clamp_To_Edge) == int(vk.SamplerAddressMode.CLAMP_TO_EDGE))

#assert(len(Blend_Op) == 5 &&
		int(Blend_Op.Add) == int(vk.BlendOp.ADD) &&
		int(Blend_Op.Subtract) == int(vk.BlendOp.SUBTRACT) &&
		int(Blend_Op.Reverse_Subtract) == int(vk.BlendOp.REVERSE_SUBTRACT) &&
		int(Blend_Op.Minimum) == int(vk.BlendOp.MIN) &&
		int(Blend_Op.Maximum) == int(vk.BlendOp.MAX))

#assert(len(Stencil_Op) == 8 &&
		int(Stencil_Op.Keep) == int(vk.StencilOp.KEEP) &&
		int(Stencil_Op.Zero) == int(vk.StencilOp.ZERO) &&
		int(Stencil_Op.Replace) == int(vk.StencilOp.REPLACE) &&
		int(Stencil_Op.Increment_Clamp) == int(vk.StencilOp.INCREMENT_AND_CLAMP) &&
		int(Stencil_Op.Decrement_Clamp) == int(vk.StencilOp.DECREMENT_AND_CLAMP) &&
		int(Stencil_Op.Invert) == int(vk.StencilOp.INVERT) &&
		int(Stencil_Op.Increment_Wrap) == int(vk.StencilOp.INCREMENT_AND_WRAP) &&
		int(Stencil_Op.Decrement_Wrap) == int(vk.StencilOp.DECREMENT_AND_WRAP))

#assert(len(Load_Op) == 3 &&
		int(Load_Op.Load) == int(vk.AttachmentLoadOp.LOAD) &&
		int(Load_Op.Clear) == int(vk.AttachmentLoadOp.CLEAR) &&
		int(Load_Op.Discard) == int(vk.AttachmentLoadOp.DONT_CARE))

#assert(len(Store_Op) == 2 &&
		int(Store_Op.Store) == int(vk.AttachmentStoreOp.STORE) &&
		int(Store_Op.Discard) == int(vk.AttachmentStoreOp.DONT_CARE))

#assert(len(Index_Type) == 2 &&
		int(Index_Type.Uint16) == int(vk.IndexType.UINT16) &&
		int(Index_Type.Uint32) == int(vk.IndexType.UINT32))

#assert(len(Compare_Op) == 9 &&
		int(Compare_Op.Default) == 0 &&
		int(Compare_Op.Never) - 1 == int(vk.CompareOp.NEVER) &&
		int(Compare_Op.Less) - 1 == int(vk.CompareOp.LESS) &&
		int(Compare_Op.Equal) - 1 == int(vk.CompareOp.EQUAL) &&
		int(Compare_Op.Less_Equal) - 1 == int(vk.CompareOp.LESS_OR_EQUAL) &&
		int(Compare_Op.Greater) - 1 == int(vk.CompareOp.GREATER) &&
		int(Compare_Op.Not_Equal) - 1 == int(vk.CompareOp.NOT_EQUAL) &&
		int(Compare_Op.Greater_Equal) - 1 == int(vk.CompareOp.GREATER_OR_EQUAL) &&
		int(Compare_Op.Always) - 1 == int(vk.CompareOp.ALWAYS))

#assert(len(Blend_Factor) == 12 &&
		int(Blend_Factor.Default) == 0 &&
		int(Blend_Factor.Zero) - 1 == int(vk.BlendFactor.ZERO) &&
		int(Blend_Factor.One) - 1 == int(vk.BlendFactor.ONE) &&
		int(Blend_Factor.Source_Color) - 1 == int(vk.BlendFactor.SRC_COLOR) &&
		int(Blend_Factor.One_Minus_Source_Color) - 1 == int(vk.BlendFactor.ONE_MINUS_SRC_COLOR) &&
		int(Blend_Factor.Destination_Color) - 1 == int(vk.BlendFactor.DST_COLOR) &&
		int(Blend_Factor.One_Minus_Destination_Color) - 1 == int(vk.BlendFactor.ONE_MINUS_DST_COLOR) &&
		int(Blend_Factor.Source_Alpha) - 1 == int(vk.BlendFactor.SRC_ALPHA) &&
		int(Blend_Factor.One_Minus_Source_Alpha) - 1 == int(vk.BlendFactor.ONE_MINUS_SRC_ALPHA) &&
		int(Blend_Factor.Destination_Alpha) - 1 == int(vk.BlendFactor.DST_ALPHA) &&
		int(Blend_Factor.One_Minus_Destination_Alpha) - 1 == int(vk.BlendFactor.ONE_MINUS_DST_ALPHA))


to_vk_compare_op :: proc "contextless" (op: Compare_Op, default_op: vk.CompareOp) -> vk.CompareOp {
	return default_op if op == .Default else vk.CompareOp(int(op) - 1)
}

to_vk_blend_factor :: proc "contextless" (factor: Blend_Factor, default_factor: vk.BlendFactor) -> vk.BlendFactor {
	if factor == .Default do return default_factor
	return .SRC_ALPHA_SATURATE if factor == .Source_Alpha_Saturate else vk.BlendFactor(int(factor) - 1)
}

from_vk_present_mode :: proc "contextless" (mode: vk.PresentModeKHR) -> (Present_Mode, bool) {
	#partial switch mode {
	case .FIFO:         return .Fifo, true
	case .FIFO_RELAXED: return .Fifo_Relaxed, true
	case .MAILBOX:      return .Mailbox, true
	case .IMMEDIATE:    return .Immediate, true
	}
	return .Fifo, false
}

from_vk_surface_transform :: proc "contextless" (transform: vk.SurfaceTransformFlagsKHR) -> Surface_Transform {
	if .ROTATE_90  in transform do return .Rotate_90
	if .ROTATE_180 in transform do return .Rotate_180
	if .ROTATE_270 in transform do return .Rotate_270
	return .Identity
}

to_vk_stage :: proc "contextless" (stages: Stage) -> vk.PipelineStageFlags2 {
	res: vk.PipelineStageFlags2
	if .Indirect in stages || .Dispatch_Indirect in stages do res += {.DRAW_INDIRECT}
	if .Index_Input in stages                              do res += {.INDEX_INPUT}
	if .Vertex in stages                                   do res += {.VERTEX_SHADER}
	if .Depth_Stencil_Tests in stages                      do res += {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	if .Fragment in stages                                 do res += {.FRAGMENT_SHADER}
	if .Color_Output in stages                             do res += {.COLOR_ATTACHMENT_OUTPUT}
	if .Compute in stages                                  do res += {.COMPUTE_SHADER}
	if .Transfer in stages                                 do res += {.COPY}
	if .Host in stages                                     do res += {.HOST}
	if .All_Commands in stages                             do res += {.ALL_COMMANDS}
	return res
}

to_vk_access :: proc "contextless" (accesses: Access, descriptor_heap := false) -> vk.AccessFlags2 {
	res: vk.AccessFlags2
	if .Transfer_Read in accesses       do res += {.TRANSFER_READ}
	if .Transfer_Write in accesses      do res += {.TRANSFER_WRITE}
	if .Shader_Read in accesses         do res += {.SHADER_STORAGE_READ, .SHADER_SAMPLED_READ, .UNIFORM_READ}
	if .Shader_Write in accesses        do res += {.SHADER_STORAGE_WRITE}
	if .Color_Read in accesses          do res += {.COLOR_ATTACHMENT_READ}
	if .Color_Write in accesses         do res += {.COLOR_ATTACHMENT_WRITE}
	if .Depth_Stencil_Read in accesses  do res += {.DEPTH_STENCIL_ATTACHMENT_READ}
	if .Depth_Stencil_Write in accesses do res += {.DEPTH_STENCIL_ATTACHMENT_WRITE}
	if .Indirect_Read in accesses       do res += {.INDIRECT_COMMAND_READ}
	if .Index_Read in accesses          do res += {.INDEX_READ}
	if .Host_Read in accesses           do res += {.HOST_READ}
	if .Host_Write in accesses          do res += {.HOST_WRITE}
	if .Descriptor_Read in accesses {
		res += {.SAMPLER_HEAP_READ_EXT, .RESOURCE_HEAP_READ_EXT} if descriptor_heap else {.DESCRIPTOR_BUFFER_READ_EXT}
	}
	return res
}

// -----------------------------------------------------------------------------
// Pure String / Extension / Memory Selection Leaves
// -----------------------------------------------------------------------------

has_extension_name :: proc "contextless" (values: []vk.ExtensionProperties, name: cstring) -> bool {
	for &v in values {
		if cstring(&v.extensionName[0]) == name do return true
	}
	return false
}

has_layer_name :: proc "contextless" (values: []vk.LayerProperties, name: cstring) -> bool {
	for &v in values {
		if cstring(&v.layerName[0]) == name do return true
	}
	return false
}

is_usable_memory_type :: proc "contextless" (props: ^vk.PhysicalDeviceMemoryProperties, index: u32) -> bool {
	type := props.memoryTypes[index]
	return (type.propertyFlags & FORBIDDEN_MEMORY_PROPERTIES) == {} &&
	       (.TILE_MEMORY_QCOM not_in props.memoryHeaps[type.heapIndex].flags)
}

has_usable_cpu_visible_memory :: proc "contextless" (props: ^vk.PhysicalDeviceMemoryProperties) -> bool {
	for i: u32 = 0; i < props.memoryTypeCount; i += 1 {
		if is_usable_memory_type(props, i) && (props.memoryTypes[i].propertyFlags & CPU_VISIBLE_REQUIRED_PROPERTIES) == CPU_VISIBLE_REQUIRED_PROPERTIES {
			return true
		}
	}
	return false
}

find_memory_type :: proc "contextless" (
	props: ^vk.PhysicalDeviceMemoryProperties,
	bits: u32,
	required, preferred: vk.MemoryPropertyFlags,
	minimum_heap_size: vk.DeviceSize,
	avoided: vk.MemoryPropertyFlags = {},
) -> (output: u32, ok: bool) {
	has_best, best_is_avoided: bool
	best, best_score: u32
	best_heap_size: vk.DeviceSize
	for i: u32 = 0; i < props.memoryTypeCount; i += 1 {
		if (bits & (1 << i)) == 0 || !is_usable_memory_type(props, i) do continue
		flags := props.memoryTypes[i].propertyFlags
		if (flags & required) != required do continue
		heap_size := props.memoryHeaps[props.memoryTypes[i].heapIndex].size
		if heap_size < minimum_heap_size do continue
		is_avoided := (flags & avoided) != {}
		score := u32(intrinsics.count_ones(transmute(u32)(flags & preferred)))
		if !has_best || (best_is_avoided && !is_avoided) ||
		   (best_is_avoided == is_avoided && (score > best_score || (score == best_score && heap_size > best_heap_size))) {
			best, has_best, best_is_avoided, best_score, best_heap_size = i, true, is_avoided, score, heap_size
		}
	}
	return best, has_best
}

// -----------------------------------------------------------------------------
// Pure Candidate Evaluation, Queue Selection & Descriptor Limit Leaves
// -----------------------------------------------------------------------------

// Honest explicit mutation: `pNext` links point inside `f`, so `f` must not move by value.
init_queried_features :: proc "contextless" (f: ^Queried_Features, c: Feature_Chain_Flags) {
	f^ = {}
	f.core.sType                  = .PHYSICAL_DEVICE_FEATURES_2
	f.vulkan11.sType              = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
	f.vulkan12.sType              = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
	f.vulkan13.sType              = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
	f.maintenance5.sType          = .PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES
	f.descriptor_heap.sType       = .PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT
	f.untyped_pointers.sType      = .PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR
	f.descriptor_buffer.sType     = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT
	f.address_commands.sType      = .PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR
	f.unified_image_layouts.sType = .PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR
	f.swapchain_maintenance.sType = .PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR

	f.core.pNext, f.vulkan11.pNext, f.vulkan12.pNext = &f.vulkan11, &f.vulkan12, &f.vulkan13
	tail := &f.vulkan13.pNext
	if c.maintenance5          { tail^ = &f.maintenance5;          tail = &f.maintenance5.pNext }
	if c.descriptor_heap       { tail^ = &f.descriptor_heap; f.descriptor_heap.pNext = &f.untyped_pointers; tail = &f.untyped_pointers.pNext }
	if c.descriptor_buffer     { tail^ = &f.descriptor_buffer;     tail = &f.descriptor_buffer.pNext }
	if c.address_commands      { tail^ = &f.address_commands;      tail = &f.address_commands.pNext }
	if c.unified_image_layouts { tail^ = &f.unified_image_layouts; tail = &f.unified_image_layouts.pNext }
	if c.swapchain_maintenance { tail^ = &f.swapchain_maintenance; tail = &f.swapchain_maintenance.pNext }
}

evaluate_candidate_features :: proc "contextless" (
	ext: Candidate_Ext_Support,
	api_version, loader_version: u32,
	features: ^Queried_Features,
	props: ^vk.PhysicalDeviceProperties,
	heap_props: ^vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	overrides: Feature_Overrides,
) -> (cand: Candidate, ok: bool) {
	has_core_m5 := loader_version >= vk.API_VERSION_1_4 && api_version >= vk.API_VERSION_1_4
	can_try_heap := !overrides.disable_descriptor_heap && ext.heap && ext.untyped_pointers && (has_core_m5 || ext.maintenance5)

	native_heap_ok := can_try_heap &&
		bool(features.descriptor_heap.descriptorHeap) &&
		bool(features.untyped_pointers.shaderUntypedPointers) &&
		bool(features.maintenance5.maintenance5) &&
		u64(heap_props.maxPushDataSize) >= size_of(u64)

	buffer_fallback_ok := ext.descriptor_buffer &&
		bool(features.descriptor_buffer.descriptorBuffer) &&
		bool(features.vulkan12.descriptorIndexing) &&
		bool(features.vulkan12.runtimeDescriptorArray) &&
		bool(features.vulkan12.shaderSampledImageArrayNonUniformIndexing) &&
		bool(features.vulkan12.shaderStorageImageArrayNonUniformIndexing) &&
		bool(features.vulkan12.descriptorBindingVariableDescriptorCount) &&
		bool(features.core.features.shaderSampledImageArrayDynamicIndexing) &&
		bool(features.core.features.shaderStorageImageArrayDynamicIndexing) &&
		props.limits.maxPushConstantsSize >= size_of(u64) &&
		props.limits.maxBoundDescriptorSets >= 3

	if !native_heap_ok && !buffer_fallback_ok {
		cand.rejection_reason = "missing required descriptor heap features (descriptorHeap, shaderUntypedPointers, maintenance5)" if (can_try_heap && !ext.descriptor_buffer) else "missing required descriptor buffer features (descriptorBuffer, runtimeDescriptorArray, variableDescriptorCount, nonUniformIndexing)"
		return cand, false
	}

	Required_Feature :: struct { available: b32, name: string }
	required := [?]Required_Feature{
		{features.core.features.shaderInt16,               "missing required feature: shaderInt16"},
		{features.core.features.shaderInt64,               "missing required feature: shaderInt64"},
		{features.core.features.samplerAnisotropy,         "missing required feature: samplerAnisotropy"},
		{features.core.features.depthBiasClamp,            "missing required feature: depthBiasClamp"},
		{features.core.features.independentBlend,          "missing required feature: independentBlend"},
		{features.core.features.fragmentStoresAndAtomics,  "missing required feature: fragmentStoresAndAtomics"},
		{features.core.features.multiDrawIndirect,         "missing required feature: multiDrawIndirect"},
		{features.core.features.drawIndirectFirstInstance, "missing required feature: drawIndirectFirstInstance"},
		{features.vulkan11.storageBuffer16BitAccess,       "missing required feature: storageBuffer16BitAccess"},
		{features.vulkan11.shaderDrawParameters,           "missing required feature: shaderDrawParameters"},
		{features.vulkan12.shaderFloat16,                  "missing required feature: shaderFloat16"},
		{features.vulkan12.scalarBlockLayout,              "missing required feature: scalarBlockLayout"},
		{features.vulkan12.bufferDeviceAddress,            "missing required feature: bufferDeviceAddress"},
		{features.vulkan12.timelineSemaphore,              "missing required feature: timelineSemaphore"},
		{features.vulkan13.synchronization2,               "missing required feature: synchronization2"},
		{features.vulkan13.dynamicRendering,               "missing required feature: dynamicRendering"},
		{features.vulkan13.maintenance4,                   "missing required feature: maintenance4"},
	}
	for req in required {
		if !req.available {
			cand.rejection_reason = req.name
			return cand, false
		}
	}

	has_swapchain_maint_ext := ext.khr_swapchain_maint || ext.ext_swapchain_maint
	cand.descriptor_heap           = native_heap_ok
	cand.maintenance5              = native_heap_ok
	cand.needs_maintenance5_ext    = native_heap_ok && !has_core_m5
	cand.address_commands          = !overrides.disable_device_address_commands && ext.address_commands && bool(features.address_commands.deviceAddressCommands)
	cand.texture_compression_etc2  = bool(features.core.features.textureCompressionETC2)
	cand.khr_swapchain_maintenance = ext.khr_swapchain_maint
	cand.caps = {
		copy_texture_granularity           = {1, 1, 1},
		max_push_data_size                 = u64(heap_props.maxPushDataSize) if native_heap_ok else u64(props.limits.maxPushConstantsSize),
		timestamp_period_ns                = props.limits.timestampPeriod,
		sub_texel_precision_bits           = props.limits.subTexelPrecisionBits,
		image_cube_array                   = bool(features.core.features.imageCubeArray),
		texture_compression_bc             = bool(features.core.features.textureCompressionBC),
		texture_compression_astc           = bool(features.core.features.textureCompressionASTC_LDR),
		storage_input_output16             = bool(features.vulkan11.storageInputOutput16),
		storage_push_constant16            = bool(features.vulkan11.storagePushConstant16),
		vertex_pipeline_stores_and_atomics = !overrides.disable_vertex_stores && bool(features.core.features.vertexPipelineStoresAndAtomics),
		shader_demote_to_helper_invocation = !overrides.disable_shader_demote && bool(features.vulkan13.shaderDemoteToHelperInvocation),
		draw_indirect_count                = !overrides.disable_draw_indirect_count && bool(features.vulkan12.drawIndirectCount),
		depth_clamp                        = !overrides.disable_depth_clamp && bool(features.core.features.depthClamp),
		fill_mode_non_solid                = !overrides.disable_wireframe && bool(features.core.features.fillModeNonSolid),
		unified_image_layouts              = !overrides.disable_unified_image_layouts && ext.unified_image_layouts && bool(features.unified_image_layouts.unifiedImageLayouts),
		has_swapchain_maintenance          = !overrides.disable_swapchain_maintenance && has_swapchain_maint_ext && bool(features.swapchain_maintenance.swapchainMaintenance1),
		descriptor_buffer_fallback         = !native_heap_ok,
	}
	return cand, true
}

select_queue_families :: proc "contextless" (
	families: []vk.QueueFamilyProperties,
	present_supported: []bool,
	want_timestamps, disable_multi_queue: bool,
) -> (sel: Queue_Selection, ok: bool) {
	sel.granularity = {1, 1, 1}
	for fam, idx in families {
		if fam.queueCount == 0 do continue
		flags := fam.queueFlags
		role: u32
		if .GRAPHICS in flags {
			if .COMPUTE not_in flags do continue
			role = 0
		} else if .COMPUTE in flags {
			role = 1
		} else if .TRANSFER in flags && (flags - {.TRANSFER, .SPARSE_BINDING, .PROTECTED}) == {} {
			role = 2
		} else {
			continue
		}
		if sel.present[role] || (role == 0 && !present_supported[idx]) do continue
		sel.families[role] = u32(idx)
		sel.flags[role] = flags
		sel.present[role] = true
		sel.timestamps[role] = want_timestamps && fam.timestampValidBits == 64
		if role == 2 {
			g := fam.minImageTransferGranularity
			sel.granularity = {g.width, g.height, g.depth}
		}
	}
	if disable_multi_queue {
		sel.present[1], sel.present[2] = false, false
		sel.flags[1], sel.flags[2] = {}, {}
		sel.timestamps[1], sel.timestamps[2] = false, false
		sel.granularity = {1, 1, 1}
	}
	return sel, sel.present[0]
}

compute_descriptor_heap_limits :: proc "contextless" (
	props: ^vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	loc := #caller_location,
) -> (res: Descriptor_Limits, err: Error) {
	res.resource_stride = max(u64(props.imageDescriptorSize), u64(props.bufferDescriptorSize))
	res.sampler_stride  = u64(props.samplerDescriptorSize)
	if res.resource_stride == 0 || res.sampler_stride == 0 {
		return {}, unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap descriptor size is zero", loc)
	}
	res_reserved, res_max := u64(props.minResourceHeapReservedRange), u64(props.maxResourceHeapSize)
	smp_reserved, smp_max := u64(props.minSamplerHeapReservedRange), u64(props.maxSamplerHeapSize)
	if res_max <= res_reserved || smp_max <= smp_reserved {
		return {}, unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap max size does not exceed reserved range", loc)
	}
	fit_slots :: proc "contextless" (max_bytes, reserved, stride, alignment: u64, loc := #caller_location) -> u32 {
		n := min(u64(MAX_DESCRIPTOR_HEAP_SLOTS), (max_bytes - reserved) / stride)
		for n > 0 && align_up(n * stride, alignment, loc) + reserved > max_bytes do n -= 1
		return u32(n)
	}
	res_align := max(u64(props.imageDescriptorAlignment), u64(props.bufferDescriptorAlignment), 1)
	smp_align := max(u64(props.samplerDescriptorAlignment), 1)
	max_tex := fit_slots(res_max, res_reserved, res.resource_stride, res_align, loc)
	max_smp := fit_slots(smp_max, smp_reserved, res.sampler_stride, smp_align, loc)
	if max_tex == 0 || max_smp == 0 {
		return {}, unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap limits are zero", loc)
	}
	res.max_sampled, res.max_storage, res.max_sampler = max_tex, max_tex, max_smp
	return res, nil
}

compute_descriptor_buffer_limits :: proc "contextless" (
	limits: ^vk.PhysicalDeviceLimits,
	props: ^vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	counts: [3]u32,
	offsets: [3]vk.DeviceSize,
	loc := #caller_location,
) -> (res: Descriptor_Limits, err: Error) {
	sampled_size, storage_size, sampler_size := u64(props.sampledImageDescriptorSize), u64(props.storageImageDescriptorSize), u64(props.samplerDescriptorSize)
	offset_align := max(u64(props.descriptorBufferOffsetAlignment), 1)
	res.resource_stride = sampled_size + storage_size
	res.sampler_stride  = sampler_size

	res_range, smp_range := u64(props.maxResourceDescriptorBufferRange), u64(props.maxSamplerDescriptorBufferRange)
	off0, off1, off2 := u64(offsets[0]), u64(offsets[1]), u64(offsets[2])

	max_tex := min(u64(counts[0]), u64(counts[1]), u64(MAX_DESCRIPTOR_HEAP_SLOTS))
	if res_range <= off0 + off1 {
		max_tex = 0
	} else {
		max_tex = min(max_tex, (res_range - off0 - off1) / (sampled_size + storage_size))
		for max_tex > 0 && align_up(off0 + max_tex * sampled_size, offset_align, loc) + off1 + max_tex * storage_size > res_range {
			max_tex -= 1
		}
	}
	max_smp := min(u64(counts[2]), u64(limits.maxSamplerAllocationCount), u64(MAX_DESCRIPTOR_HEAP_SLOTS))
	max_smp = 0 if smp_range <= off2 else min(max_smp, (smp_range - off2) / sampler_size)
	if max_tex == 0 || max_smp == 0 {
		return {}, unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer range limits are zero", loc)
	}
	res.max_sampled, res.max_storage, res.max_sampler = u32(max_tex), u32(max_tex), u32(max_smp)
	return res, nil
}

compute_descriptor_heap_alloc_spec :: proc "contextless" (
	descriptor_heap: bool,
	size: vk.DeviceSize,
	kind: Descriptor_Heap_Kind,
	heap_props: ^vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	desc_props: ^vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	loc := #caller_location,
) -> Descriptor_Heap_Alloc_Spec {
	if !descriptor_heap {
		usage := vk.BufferUsageFlags{.SHADER_DEVICE_ADDRESS} + ({.RESOURCE_DESCRIPTOR_BUFFER_EXT} if kind == .Texture else {.SAMPLER_DESCRIPTOR_BUFFER_EXT})
		align := max(u64(desc_props.descriptorBufferOffsetAlignment), GPU_ALLOCATION_ALIGNMENT)
		return {usage = usage, alignment = align, backing_size = vk.DeviceSize(u64(size) + align - 1)}
	}
	res_align := max(u64(heap_props.imageDescriptorAlignment), u64(heap_props.bufferDescriptorAlignment))
	reserved_align := res_align if kind == .Texture else u64(heap_props.samplerDescriptorAlignment)
	heap_align     := u64(heap_props.resourceHeapAlignment) if kind == .Texture else u64(heap_props.samplerHeapAlignment)
	reserved_size  := u64(heap_props.minResourceHeapReservedRange) if kind == .Texture else u64(heap_props.minSamplerHeapReservedRange)
	bind_size := align_up(u64(size), max(reserved_align, 1), loc) + reserved_size
	align := max(heap_align, GPU_ALLOCATION_ALIGNMENT)
	return {usage = UNIVERSAL_BUFFER_USAGE + {.DESCRIPTOR_HEAP_EXT}, alignment = align, backing_size = vk.DeviceSize(bind_size + align - 1)}
}

// -----------------------------------------------------------------------------
// Pure Swapchain, Texture, Shader & Command Struct Builder Leaves
// -----------------------------------------------------------------------------

choose_composite_alpha :: proc "contextless" (supported: vk.CompositeAlphaFlagsKHR) -> vk.CompositeAlphaFlagsKHR {
	for choice in ([?]vk.CompositeAlphaFlagKHR{.OPAQUE, .PRE_MULTIPLIED, .POST_MULTIPLIED, .INHERIT}) {
		if choice in supported do return {choice}
	}
	return {}
}

resolve_surface_extent :: proc "contextless" (
	caps: ^vk.SurfaceCapabilitiesKHR,
	fallback_width, fallback_height: u32,
	has_fallback: bool,
) -> (vk.Extent2D, bool) {
	extent := caps.currentExtent
	if extent.width == ~u32(0) || extent.height == ~u32(0) {
		if !has_fallback do return extent, false
		if fallback_width == 0 || fallback_height == 0 do return {0, 0}, true
		extent.width  = clamp(fallback_width, caps.minImageExtent.width, caps.maxImageExtent.width)
		extent.height = clamp(fallback_height, caps.minImageExtent.height, caps.maxImageExtent.height)
	}
	return extent, true
}

collect_supported_present_modes :: proc "contextless" (
	vk_modes: []vk.PresentModeKHR,
	requested: vk.PresentModeKHR,
) -> (modes: Present_Modes, requested_ok: bool) {
	for vk_mode in vk_modes {
		if m, ok := from_vk_present_mode(vk_mode); ok do modes += {m}
		if vk_mode == requested do requested_ok = true
	}
	return
}

surface_supports_format :: proc "contextless" (
	formats: []vk.SurfaceFormatKHR,
	requested: vk.Format,
	color_space: vk.ColorSpaceKHR,
) -> bool {
	for f in formats {
		if (f.format == requested || f.format == .UNDEFINED) && f.colorSpace == color_space do return true
	}
	return false
}

choose_swapchain_image_count :: proc "contextless" (desired, min_count, max_count: u32) -> (u32, bool) {
	count := max(desired, min_count)
	if max_count != 0 && count > max_count do count = max_count
	return count, count != 0 && count <= MAX_SWAPCHAIN_IMAGES
}

swapchain_config_changed :: proc "contextless" (
	caps: ^vk.SurfaceCapabilitiesKHR,
	cur_w, cur_h: u32,
	cur_transform: vk.SurfaceTransformFlagsKHR,
	cur_alpha: vk.CompositeAlphaFlagsKHR,
	fb_w, fb_h: u32,
	has_fb: bool,
) -> bool {
	extent, ok := resolve_surface_extent(caps, fb_w, fb_h, has_fb)
	return !ok || extent.width != cur_w || extent.height != cur_h ||
	       caps.currentTransform != cur_transform || choose_composite_alpha(caps.supportedCompositeAlpha) != cur_alpha
}

fits_image_format_properties :: proc "contextless" (info: ^vk.ImageCreateInfo, props: ^vk.ImageFormatProperties) -> bool {
	return info.extent.width <= props.maxExtent.width &&
	       info.extent.height <= props.maxExtent.height &&
	       info.extent.depth <= props.maxExtent.depth &&
	       info.mipLevels <= props.maxMipLevels &&
	       info.arrayLayers <= props.maxArrayLayers
}

depth_stencil_probe_usage :: proc "contextless" (format: Format, features: vk.FormatFeatureFlags2) -> vk.ImageUsageFlags {
	combined := has_depth_aspect(format) && has_stencil_aspect(format)
	storage_feats := required_format_features({.Storage})
	if .SAMPLED_IMAGE in features                         do return {.SAMPLED}
	if .DEPTH_STENCIL_ATTACHMENT in features              do return {.DEPTH_STENCIL_ATTACHMENT}
	if (features & storage_feats) == storage_feats        do return {.STORAGE}
	if !combined && .TRANSFER_SRC in features             do return {.TRANSFER_SRC}
	if !combined && .TRANSFER_DST in features             do return {.TRANSFER_DST}
	return {}
}

make_buffer_create_info :: proc "contextless" (queue_families: []u32, size: vk.DeviceSize, usage: vk.BufferUsageFlags) -> vk.BufferCreateInfo {
	concurrent := len(queue_families) > 1
	return {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = size,
		usage                 = usage,
		sharingMode           = .CONCURRENT if concurrent else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(queue_families)) if concurrent else 0,
		pQueueFamilyIndices   = raw_data(queue_families) if concurrent else nil,
	}
}

make_heap_bind_info :: proc "contextless" (heap: Gpu_Ptr, reserved_alignment, reserved_size: u64, loc := #caller_location) -> vk.BindHeapInfoEXT {
	reserved_offset := align_up(heap.size, max(reserved_alignment, 1), loc)
	return {
		sType               = .BIND_HEAP_INFO_EXT,
		heapRange           = {address = vk.DeviceAddress(uintptr(heap.ptr)), size = vk.DeviceSize(reserved_offset + reserved_size)},
		reservedRangeOffset = vk.DeviceSize(reserved_offset),
		reservedRangeSize   = vk.DeviceSize(reserved_size),
	}
}

// Honest explicit mutation: `output.image_info.pNext` points to `&output.format_list`, which must stay pinned.
prepare_texture :: proc "contextless" (
	format_features: ^[FORMAT_COUNT]vk.FormatFeatureFlags2,
	queue_families: []u32,
	desc: Texture_Desc,
	output: ^Prepared_Texture,
) {
	output^ = {}
	desc_usage  := desc.usage if desc.usage != {} else {.Sampled}
	desc_format := desc.format if desc.format != .Undefined else .Rgba8_Unorm

	usage: vk.ImageUsageFlags
	if .Sampled in desc_usage                  do usage += {.SAMPLED}
	if .Storage in desc_usage                  do usage += {.STORAGE}
	if .Color_Attachment in desc_usage         do usage += {.COLOR_ATTACHMENT}
	if .Depth_Stencil_Attachment in desc_usage do usage += {.DEPTH_STENCIL_ATTACHMENT}
	if .Transfer_Source in desc_usage          do usage += {.TRANSFER_SRC}
	if .Transfer_Destination in desc_usage     do usage += {.TRANSFER_DST}

	vk_format := to_vk_format(desc_format)
	sampled_f, storage_f, color_f := required_format_features({.Sampled}), required_format_features({.Storage}), required_format_features({.Color_Attachment})
	vf_count: u32 = 1
	output.view_formats[0] = vk_format
	if desc.mutable_format || desc.srgb_views {
		for vf in Format {
			if vf == .Undefined || vf == desc_format || !compatible_view_formats(desc_format, vf) do continue
			if !desc.mutable_format && vf != srgb_view_pair(desc_format) do continue
			f := format_features[vf]
			if !(((.Sampled in desc_usage) && (f & sampled_f) == sampled_f) ||
			     ((.Storage in desc_usage) && (f & storage_f) == storage_f) ||
			     ((.Color_Attachment in desc_usage) && (f & color_f) == color_f)) {
				continue
			}
			output.view_formats[vf_count] = to_vk_format(vf)
			vf_count += 1
		}
	}

	flags: vk.ImageCreateFlags
	if desc.type == .Cube || desc.type == .Cube_Array do flags += {.CUBE_COMPATIBLE}
	if vf_count > 1                                   do flags += {.MUTABLE_FORMAT}

	concurrent := len(queue_families) > 1
	output.format_list = {
		sType           = .IMAGE_FORMAT_LIST_CREATE_INFO,
		viewFormatCount = vf_count,
		pViewFormats    = &output.view_formats[0],
	}
	output.image_info = {
		sType                 = .IMAGE_CREATE_INFO,
		pNext                 = &output.format_list if vf_count > 1 else nil,
		flags                 = flags,
		imageType             = VK_IMAGE_TYPES[desc.type],
		format                = vk_format,
		extent                = {max(desc.extent.x, 1), max(desc.extent.y, 1), max(desc.extent.z, 1)},
		mipLevels             = max(desc.mip_levels, 1),
		arrayLayers           = max(desc.layer_count, 1),
		samples               = {._1},
		tiling                = .OPTIMAL,
		usage                 = usage,
		sharingMode           = .CONCURRENT if concurrent else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(queue_families)) if concurrent else 0,
		pQueueFamilyIndices   = raw_data(queue_families) if concurrent else nil,
		initialLayout         = .UNDEFINED,
	}
}

assert_spirv :: proc "contextless" (code: []byte, loc := #caller_location) {
	assert_contextless(
		len(code) >= 5 * size_of(u32) && len(code) % size_of(u32) == 0 && uintptr(raw_data(code)) % align_of(u32) == 0,
		"PSO stages require aligned SPIR-V binaries",
		loc,
	)
	assert_contextless((^u32)(raw_data(code))^ == SPIRV_MAGIC, "PSO stage does not contain SPIR-V", loc)
}

unpack_shader_package :: proc "contextless" (data: []byte) -> (heap_spv, buffer_spv: []byte, is_package, valid: bool) {
	HEADER_SIZE :: 4 * size_of(u32)
	if len(data) < HEADER_SIZE || uintptr(raw_data(data)) % align_of(u32) != 0 do return nil, nil, false, false
	header := ([^]u32)(raw_data(data))
	if header[0] != SHADER_PACKAGE_MAGIC do return nil, nil, false, false
	heap_size, buffer_size := int(header[2]), int(header[3])
	if header[1] != SHADER_PACKAGE_VERSION ||
	   (heap_size != 0 && heap_size < 20) || (buffer_size != 0 && buffer_size < 20) ||
	   ((heap_size | buffer_size) & 3) != 0 || (heap_size == 0 && buffer_size == 0) ||
	   HEADER_SIZE + heap_size + buffer_size != len(data) {
		return nil, nil, true, false
	}
	if heap_size > 0 {
		heap_spv = data[HEADER_SIZE : HEADER_SIZE + heap_size]
		if (^u32)(raw_data(heap_spv))^ != SPIRV_MAGIC do return nil, nil, true, false
	}
	if buffer_size > 0 {
		buffer_spv = data[HEADER_SIZE + heap_size : HEADER_SIZE + heap_size + buffer_size]
		if (^u32)(raw_data(buffer_spv))^ != SPIRV_MAGIC do return nil, nil, true, false
	}
	return heap_spv, buffer_spv, true, true
}

spirv_uses_descriptor_heap :: proc "contextless" (code: []byte) -> bool {
	SPV_OP_EXTENSION :: u16(10)
	SPV_OP_FUNCTION  :: u16(54)
	if len(code) < 5 * size_of(u32) || (len(code) % size_of(u32)) != 0 || uintptr(raw_data(code)) % align_of(u32) != 0 {
		return false
	}
	words := ([^]u32)(raw_data(code))[:len(code) / size_of(u32)]
	if words[0] != SPIRV_MAGIC do return false
	for pos := 5; pos < len(words); {
		w0 := words[pos]
		wc, op := int(w0 >> 16), u16(w0 & 0xFFFF)
		if wc == 0 || pos + wc > len(words) || op == SPV_OP_FUNCTION do break
		if op == SPV_OP_EXTENSION && wc > 1 {
			if cstring((^byte)(&words[pos + 1])) == "SPV_EXT_descriptor_heap" do return true
		}
		pos += wc
	}
	return false
}

resolve_shader_code :: proc "contextless" (use_descriptor_heap: bool, code: []byte, loc := #caller_location) -> (spv: []byte, err: Error) {
	if len(code) == 0 do return nil, unsupported_err(.Feature_Unsupported, "shader stage bytecode is empty", loc)
	if uintptr(raw_data(code)) % align_of(u32) != 0 || len(code) < 4 {
		return nil, unsupported_err(.Feature_Unsupported, "shader stage bytecode must be 4-byte aligned", loc)
	}
	if heap_spv, buffer_spv, is_pkg, valid := unpack_shader_package(code); is_pkg {
		if !valid do return nil, unsupported_err(.Feature_Unsupported, "invalid wvk shader package; recompile with tools/compile_shader.py", loc)
		selected := heap_spv if use_descriptor_heap else buffer_spv
		if len(selected) == 0 {
			detail := "shader package lacks VK_EXT_descriptor_heap bytecode; recompile with tools/compile_shader.py" if use_descriptor_heap else "shader package lacks VK_EXT_descriptor_buffer fallback bytecode; recompile with tools/compile_shader.py"
			return nil, unsupported_err(.Feature_Unsupported, detail, loc)
		}
		assert_spirv(selected, loc)
		return selected, nil
	}
	if (^u32)(raw_data(code))^ != SPIRV_MAGIC {
		return nil, unsupported_err(.Feature_Unsupported, "shader stage is neither raw SPIR-V nor a wvk shader package", loc)
	}
	if !use_descriptor_heap && spirv_uses_descriptor_heap(code) {
		return nil, unsupported_err(.Feature_Unsupported, "raw descriptor-heap SPIR-V cannot run on VK_EXT_descriptor_buffer fallback; recompile with tools/compile_shader.py", loc)
	}
	assert_spirv(code, loc)
	return code, nil
}

make_texture_copy_region :: proc "contextless" (
	width, height, depth, layer_count: u32,
	format: Format,
	copy_desc: Texture_Copy_Desc,
	memory: Gpu_Ptr,
	loc := #caller_location,
) -> vk.DeviceMemoryImageCopyKHR {
	mip := mip_extent(width, height, depth, copy_desc.mip_level)
	w := (mip.x - copy_desc.offset.x) if copy_desc.extent.x == 0 else copy_desc.extent.x
	fi := FORMAT_TABLE[format]
	row_pitch := (divide_up(u64(w), u64(fi.block_extent.x), loc) * u64(fi.bytes_per_block)) if copy_desc.row_pitch_bytes == 0 else copy_desc.row_pitch_bytes
	assert_contextless(copy_desc.slice_pitch_bytes == 0 || row_pitch != 0, "slice pitch conversion requires a non-zero row pitch", loc)
	return {
		sType              = .DEVICE_MEMORY_IMAGE_COPY_KHR,
		addressRange       = {address = vk.DeviceAddress(uintptr(memory.ptr)), size = vk.DeviceSize(memory.size)},
		addressFlags       = ADDRESS_FLAGS,
		addressRowLength   = u32(copy_desc.row_pitch_bytes / u64(fi.bytes_per_block) * u64(fi.block_extent.x)),
		addressImageHeight = 0 if copy_desc.slice_pitch_bytes == 0 else u32(copy_desc.slice_pitch_bytes / row_pitch * u64(fi.block_extent.y)),
		imageSubresource   = {
			aspectMask     = image_aspects(format),
			mipLevel       = copy_desc.mip_level,
			baseArrayLayer = copy_desc.base_slice,
			layerCount     = (layer_count - copy_desc.base_slice) if copy_desc.slice_count == 0 else copy_desc.slice_count,
		},
		imageLayout = .GENERAL,
		imageOffset = {i32(copy_desc.offset.x), i32(copy_desc.offset.y), i32(copy_desc.offset.z)},
		imageExtent = {
			w,
			(mip.y - copy_desc.offset.y) if copy_desc.extent.y == 0 else copy_desc.extent.y,
			(mip.z - copy_desc.offset.z) if copy_desc.extent.z == 0 else copy_desc.extent.z,
		},
	}
}

buffer_texture_copy_region :: proc "contextless" (region: vk.DeviceMemoryImageCopyKHR, offset: u64) -> vk.BufferImageCopy2 {
	return {
		sType             = .BUFFER_IMAGE_COPY_2,
		bufferOffset      = vk.DeviceSize(offset),
		bufferRowLength   = region.addressRowLength,
		bufferImageHeight = region.addressImageHeight,
		imageSubresource  = region.imageSubresource,
		imageOffset       = region.imageOffset,
		imageExtent       = region.imageExtent,
	}
}

make_rendering_attachment :: proc "contextless" (
	view: ^Render_View,
	load: Load_Op,
	store: Store_Op,
	clear: vk.ClearValue,
	is_color: bool,
) -> vk.RenderingAttachmentInfo {
	layout := vk.ImageLayout.GENERAL
	if view != nil {
		if is_color && view.swapchain_view {
			layout = SWAPCHAIN_RENDER_LAYOUT
		} else if !is_color && view.depth_only_attachment {
			layout = DEPTH_RENDER_LAYOUT
		}
	}
	return {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = view.view if view != nil else 0,
		imageLayout = layout,
		loadOp      = vk.AttachmentLoadOp(load),
		storeOp     = vk.AttachmentStoreOp(store),
		clearValue  = clear,
	}
}

build_descriptor_buffer_bindings :: proc "contextless" (
	tex_heap: ^Texture_Descriptor_Heap,
	smp_heap: ^Sampler_Descriptor_Heap,
) -> (bindings: [2]vk.DescriptorBufferBindingInfoEXT, count, sampler_binding: u32) {
	if tex_heap != nil {
		bindings[count] = {
			sType   = .DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
			address = vk.DeviceAddress(uintptr(tex_heap.storage.range.ptr)),
			usage   = {.RESOURCE_DESCRIPTOR_BUFFER_EXT},
		}
		count += 1
	}
	sampler_binding = count
	if smp_heap != nil {
		bindings[count] = {
			sType   = .DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
			address = vk.DeviceAddress(uintptr(smp_heap.storage.range.ptr)),
			usage   = {.SAMPLER_DESCRIPTOR_BUFFER_EXT},
		}
		count += 1
	}
	return
}

device_queue :: #force_inline proc "contextless" (d: ^Device, q: Queue) -> ^Physical_Queue {
	return &d.queues[d.queue_slots[q]]
}
