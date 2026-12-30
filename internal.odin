#+private
package wvk

import "base:intrinsics"
import "base:runtime"
import "core:container/queue"
import "core:dynlib"
import "core:fmt"
import "core:sync"
import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Internal Constants, Build Profiles & Loader State
// -----------------------------------------------------------------------------

MAX_DEVICE_EXTENSIONS            :: 512
MAX_INSTANCE_EXTENSIONS          :: 256
MAX_INSTANCE_LAYERS              :: 64
MAX_PHYSICAL_DEVICES             :: 32
MAX_QUEUE_FAMILIES               :: 64
QUEUE_TYPE_COUNT                 :: 3 // Main, Compute, Transfer.
MAX_COLOR_ATTACHMENTS            :: 8
MAX_SWAPCHAIN_IMAGES             :: 8
DEFAULT_PRESENT_CONTEXTS         :: 2
GPU_ALLOCATION_ALIGNMENT         :: 16
MAX_SURFACE_FORMATS              :: 256 // Wayland HDR/color-management can expose > 128 format/colorSpace pairs.
MAX_SURFACE_PRESENT_MODES        :: 16
FORMAT_COUNT                     :: len(Format)
MAX_DESCRIPTOR_HEAP_SLOTS        :: 1 << 20
SHADER_PACKAGE_MAGIC             :: u32(0x534B5657) // "WVKS"
SHADER_PACKAGE_VERSION           :: u32(1)
SPIRV_MAGIC                      :: u32(0x07230203)
WVK_SHADER_STAGES                :: vk.ShaderStageFlags_ALL_GRAPHICS + {.COMPUTE}

when ODIN_PLATFORM_SUBTARGET == .Android {
	SWAPCHAIN_RENDER_LAYOUT :: vk.ImageLayout.COLOR_ATTACHMENT_OPTIMAL
} else {
	SWAPCHAIN_RENDER_LAYOUT :: vk.ImageLayout.GENERAL
}

UNIVERSAL_BUFFER_USAGE           :: vk.BufferUsageFlags{.SHADER_DEVICE_ADDRESS, .INDEX_BUFFER, .INDIRECT_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}
ADDRESS_FLAGS                    :: vk.AddressCommandFlagsKHR{.FULLY_BOUND}
CPU_VISIBLE_REQUIRED_PROPERTIES  :: vk.MemoryPropertyFlags{.HOST_VISIBLE, .HOST_COHERENT}
CPU_VISIBLE_PREFERRED_PROPERTIES :: vk.MemoryPropertyFlags{.DEVICE_LOCAL}
FORBIDDEN_MEMORY_PROPERTIES      :: vk.MemoryPropertyFlags{.LAZILY_ALLOCATED, .PROTECTED, .DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD}

// Optional compile-time feature override flags (useful for simulating mobile / restricted GPUs on PC).
WVK_MINIMAL_PROFILE                     :: #config(WVK_MINIMAL_PROFILE, false)
WVK_DISABLE_DESCRIPTOR_HEAP             :: #config(WVK_DISABLE_DESCRIPTOR_HEAP, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DEVICE_ADDRESS_COMMANDS     :: #config(WVK_DISABLE_DEVICE_ADDRESS_COMMANDS, WVK_MINIMAL_PROFILE)
WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS       :: #config(WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS, WVK_MINIMAL_PROFILE)
WVK_DISABLE_STORAGE_READ_WITHOUT_FORMAT :: #config(WVK_DISABLE_STORAGE_READ_WITHOUT_FORMAT, WVK_MINIMAL_PROFILE)
WVK_DISABLE_VERTEX_STORES               :: #config(WVK_DISABLE_VERTEX_STORES, WVK_MINIMAL_PROFILE)
WVK_DISABLE_SHADER_DEMOTE               :: #config(WVK_DISABLE_SHADER_DEMOTE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_MULTI_QUEUE                 :: #config(WVK_DISABLE_MULTI_QUEUE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DRAW_INDIRECT_COUNT         :: #config(WVK_DISABLE_DRAW_INDIRECT_COUNT, WVK_MINIMAL_PROFILE)
WVK_DISABLE_DEPTH_CLAMP                 :: #config(WVK_DISABLE_DEPTH_CLAMP, WVK_MINIMAL_PROFILE)
WVK_DISABLE_WIREFRAME                   :: #config(WVK_DISABLE_WIREFRAME, WVK_MINIMAL_PROFILE)
WVK_DISABLE_SWAPCHAIN_MAINTENANCE       :: #config(WVK_DISABLE_SWAPCHAIN_MAINTENANCE, WVK_MINIMAL_PROFILE)
WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE   :: #config(WVK_DISABLE_KHR_SWAPCHAIN_MAINTENANCE, false)

g_vulkan_lib: dynlib.Library
g_vulkan_loaded: bool

ensure_vulkan_loaded :: proc() -> bool {
	if g_vulkan_loaded do return true
	when ODIN_OS == .Windows {
		VULKAN_LIB :: []string{"vulkan-1.dll"}
	} else when ODIN_OS == .Linux {
		VULKAN_LIB :: []string{"libvulkan.so.1", "libvulkan.so"}
	} else {
		#panic("platform unsupported")
	}
	for lib_name in VULKAN_LIB {
		if lib, ok := dynlib.load_library(lib_name); ok {
			g_vulkan_lib = lib
			if get_instance_proc_addr, found := dynlib.symbol_address(lib, "vkGetInstanceProcAddr"); found {
				vk.load_proc_addresses_global(get_instance_proc_addr)
				g_vulkan_loaded = true
				return true
			}
		}
	}
	return false
}

// -----------------------------------------------------------------------------
// Error Constructors
// -----------------------------------------------------------------------------

vk_check :: proc "contextless" (
	result: vk.Result,
	operation: string,
	byte_count: u64 = 0,
	loc := #caller_location,
) -> Error {
	if result == .SUCCESS do return nil
	return Vulkan_Error{
		result     = result,
		operation  = operation,
		byte_count = byte_count,
		location   = loc,
	}
}

unsupported_err :: proc "contextless" (
	reason: Unsupported_Reason,
	detail: string = "",
	loc := #caller_location,
) -> Error {
	return Unsupported_Error{
		reason   = reason,
		detail   = detail,
		location = loc,
	}
}

alloc_err :: proc "contextless" (
	kind: Allocation_Error_Kind,
	requested_bytes: u64 = 0,
	loc := #caller_location,
) -> Error {
	return Allocation_Error{
		kind            = kind,
		requested_bytes = requested_bytes,
		location        = loc,
	}
}

// -----------------------------------------------------------------------------
// Internal Structs & Enums
// -----------------------------------------------------------------------------

Texture_Compression :: enum u8 {
	None,
	Etc2,
	Astc,
	Bc,
}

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

Candidate :: struct {
	physical_device:                    vk.PhysicalDevice,
	queue_families:                     [QUEUE_TYPE_COUNT]u32,
	queue_flags:                        [QUEUE_TYPE_COUNT]vk.QueueFlags,
	queue_present:                      [QUEUE_TYPE_COUNT]bool,
	timestamps:                         [QUEUE_TYPE_COUNT]bool,
	copy_texture_granularity:           [3]u32,
	properties:                         vk.PhysicalDeviceProperties,
	memory_properties:                  vk.PhysicalDeviceMemoryProperties,
	vulkan12_properties:                vk.PhysicalDeviceVulkan12Properties,
	heap_properties:                    vk.PhysicalDeviceDescriptorHeapPropertiesEXT,
	descriptor_properties:              vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	descriptor_heap:                    bool,
	maintenance5:                       bool,
	needs_maintenance5_ext:             bool,
	address_commands:                   bool,
	unified_image_layouts:              bool,
	image_cube_array:                   bool,
	texture_compression_bc:             bool,
	texture_compression_astc:           bool,
	texture_compression_etc2:           bool,
	storage_input_output16:             bool,
	storage_push_constant16:            bool,
	storage_read_without_format:        bool,
	storage_write_without_format:       bool,
	vertex_pipeline_stores_and_atomics: bool,
	shader_demote_to_helper_invocation: bool,
	draw_indirect_count:                bool,
	depth_clamp:                        bool,
	fill_mode_non_solid:                bool,
	swapchain_maintenance:              bool,
	khr_swapchain_maintenance:          bool,
	missing_extension:                  string,
	rejection_reason:                   string,
}

Prepared_Texture :: struct {
	view_formats: [dynamic; FORMAT_COUNT]vk.Format,
	format_list:  vk.ImageFormatListCreateInfo,
	image_info:   vk.ImageCreateInfo,
}

// -----------------------------------------------------------------------------
// Math, Extension & Format Conversion Helpers
// -----------------------------------------------------------------------------

align_up :: proc "contextless" (value, alignment: u64, loc := #caller_location) -> u64 {
	assert_contextless(alignment != 0, "align_up alignment must be non-zero", loc)
	return ((value + alignment - 1) / alignment) * alignment
}

divide_up :: proc "contextless" (value, divisor: u64, loc := #caller_location) -> u64 {
	assert_contextless(divisor != 0, "divide_up divisor must be non-zero", loc)
	return value / divisor + (1 if value % divisor != 0 else 0)
}

has_extension_name :: proc(values: []vk.ExtensionProperties, name: cstring) -> bool {
	for &v in values {
		if cstring(&v.extensionName[0]) == name do return true
	}
	return false
}

has_layer_name :: proc(values: []vk.LayerProperties, name: cstring) -> bool {
	for &v in values {
		if cstring(&v.layerName[0]) == name do return true
	}
	return false
}

debug_callback :: proc "system" (
	severity: vk.DebugUtilsMessageSeverityFlagsEXT,
	message_types: vk.DebugUtilsMessageTypeFlagsEXT,
	callback_data: ^vk.DebugUtilsMessengerCallbackDataEXT,
	user_data: rawptr,
) -> b32 {
	context = runtime.default_context()
	if (.WARNING in severity || .ERROR in severity) && callback_data != nil && callback_data.pMessage != nil {
		fmt.eprintfln("wvk validation: %s", callback_data.pMessage)
	}
	return false
}

to_vk_format :: proc "contextless" (format: Format) -> vk.Format {
	switch format {
	case .R8_Srgb:           return .R8_SRGB
	case .Rg8_Srgb:          return .R8G8_SRGB
	case .Rgba8_Srgb:        return .R8G8B8A8_SRGB
	case .Bgra8_Srgb:        return .B8G8R8A8_SRGB
	case .Rgba4_Unorm:       return .R4G4B4A4_UNORM_PACK16
	case .R5g5b5a1_Unorm:    return .R5G5B5A1_UNORM_PACK16
	case .R5g6b5_Unorm:      return .R5G6B5_UNORM_PACK16
	case .R8_Unorm:          return .R8_UNORM
	case .Rg8_Unorm:         return .R8G8_UNORM
	case .Rgba8_Unorm:       return .R8G8B8A8_UNORM
	case .Bgra8_Unorm:       return .B8G8R8A8_UNORM
	case .R16_Unorm:         return .R16_UNORM
	case .Rg16_Unorm:        return .R16G16_UNORM
	case .Rgba16_Unorm:      return .R16G16B16A16_UNORM
	case .R8_Uint:           return .R8_UINT
	case .Rg8_Uint:          return .R8G8_UINT
	case .Rgba8_Uint:        return .R8G8B8A8_UINT
	case .Bgra8_Uint:        return .B8G8R8A8_UINT
	case .R16_Uint:          return .R16_UINT
	case .Rg16_Uint:         return .R16G16_UINT
	case .Rgba16_Uint:       return .R16G16B16A16_UINT
	case .R32_Uint:          return .R32_UINT
	case .Rg32_Uint:         return .R32G32_UINT
	case .Rgba32_Uint:       return .R32G32B32A32_UINT
	case .R16_Float:         return .R16_SFLOAT
	case .Rg16_Float:        return .R16G16_SFLOAT
	case .Rgba16_Float:      return .R16G16B16A16_SFLOAT
	case .R32_Float:         return .R32_SFLOAT
	case .Rg32_Float:        return .R32G32_SFLOAT
	case .Rgba32_Float:      return .R32G32B32A32_SFLOAT
	case .Rgb10a2_Unorm:     return .A2B10G10R10_UNORM_PACK32
	case .Rg11b10_Float:     return .B10G11R11_UFLOAT_PACK32
	case .D16_Unorm:         return .D16_UNORM
	case .D24_Unorm_S8_Uint: return .D24_UNORM_S8_UINT
	case .D32_Float:         return .D32_SFLOAT
	case .S8_Uint:           return .S8_UINT
	case .D32_Float_S8_Uint: return .D32_SFLOAT_S8_UINT
	case .Eac_Rg:            return .EAC_R11G11_UNORM_BLOCK
	case .Astc_4x4_Srgb:     return .ASTC_4x4_SRGB_BLOCK
	case .Astc_4x4_Unorm:    return .ASTC_4x4_UNORM_BLOCK
	case .Bc3_Srgb:          return .BC3_SRGB_BLOCK
	case .Bc3_Unorm:         return .BC3_UNORM_BLOCK
	case .Bc5_Rg:            return .BC5_UNORM_BLOCK
	case .Bc6h_Ufloat:       return .BC6H_UFLOAT_BLOCK
	case .Bc6h_Sfloat:       return .BC6H_SFLOAT_BLOCK
	case .Bc7_Srgb:          return .BC7_SRGB_BLOCK
	case .Bc7_Unorm:         return .BC7_UNORM_BLOCK
	case .Undefined:         return .UNDEFINED
	}
	return .UNDEFINED
}

srgb_view_pair :: proc "contextless" (format: Format) -> Format {
	#partial switch format {
	case .R8_Srgb:        return .R8_Unorm
	case .R8_Unorm:       return .R8_Srgb
	case .Rg8_Srgb:       return .Rg8_Unorm
	case .Rg8_Unorm:      return .Rg8_Srgb
	case .Rgba8_Srgb:     return .Rgba8_Unorm
	case .Rgba8_Unorm:    return .Rgba8_Srgb
	case .Bgra8_Srgb:     return .Bgra8_Unorm
	case .Bgra8_Unorm:    return .Bgra8_Srgb
	case .Astc_4x4_Srgb:  return .Astc_4x4_Unorm
	case .Astc_4x4_Unorm: return .Astc_4x4_Srgb
	case .Bc3_Srgb:       return .Bc3_Unorm
	case .Bc3_Unorm:      return .Bc3_Srgb
	case .Bc7_Srgb:       return .Bc7_Unorm
	case .Bc7_Unorm:      return .Bc7_Srgb
	}
	return .Undefined
}

compatible_view_formats :: proc "contextless" (image_format, view_format: Format) -> bool {
	if image_format == view_format do return true
	image := get_texture_format_info(image_format)
	view := get_texture_format_info(view_format)
	if image.depth || image.stencil || view.depth || view.stencil do return false
	if image.block_extent.x == 1 && view.block_extent.x == 1 {
		return image.bytes_per_block != 0 && image.bytes_per_block == view.bytes_per_block
	}
	return (image_format == .Astc_4x4_Unorm && view_format == .Astc_4x4_Srgb) ||
	       (image_format == .Astc_4x4_Srgb && view_format == .Astc_4x4_Unorm) ||
	       (image_format == .Bc3_Unorm && view_format == .Bc3_Srgb) ||
	       (image_format == .Bc3_Srgb && view_format == .Bc3_Unorm) ||
	       (image_format == .Bc6h_Ufloat && view_format == .Bc6h_Sfloat) ||
	       (image_format == .Bc6h_Sfloat && view_format == .Bc6h_Ufloat) ||
	       (image_format == .Bc7_Unorm && view_format == .Bc7_Srgb) ||
	       (image_format == .Bc7_Srgb && view_format == .Bc7_Unorm)
}

has_depth_aspect :: proc "contextless" (format: Format) -> bool {
	return get_texture_format_info(format).depth
}

has_stencil_aspect :: proc "contextless" (format: Format) -> bool {
	return get_texture_format_info(format).stencil
}

image_aspects :: proc "contextless" (format: Format) -> vk.ImageAspectFlags {
	result: vk.ImageAspectFlags
	if has_depth_aspect(format) do result += {.DEPTH}
	if has_stencil_aspect(format) do result += {.STENCIL}
	if result == {} do result = {.COLOR}
	return result
}

to_vk_image_type :: proc "contextless" (type: Texture_Type) -> vk.ImageType {
	switch type {
	case .One_D:                                  return .D1
	case .Three_D:                                return .D3
	case .Two_D, .Cube, .Two_D_Array, .Cube_Array: return .D2
	}
	return .D2
}

to_vk_view_type :: proc "contextless" (type: Texture_Type) -> vk.ImageViewType {
	switch type {
	case .One_D:       return .D1
	case .Two_D:       return .D2
	case .Three_D:     return .D3
	case .Cube:        return .CUBE
	case .Two_D_Array: return .D2_ARRAY
	case .Cube_Array:  return .CUBE_ARRAY
	}
	return .D2
}

required_format_features :: proc "contextless" (usage: Texture_Usage) -> vk.FormatFeatureFlags2 {
	result: vk.FormatFeatureFlags2
	if .Sampled in usage                  do result += {.SAMPLED_IMAGE}
	if .Storage in usage                  do result += {.STORAGE_IMAGE, .STORAGE_WRITE_WITHOUT_FORMAT}
	if .Color_Attachment in usage         do result += {.COLOR_ATTACHMENT}
	if .Depth_Stencil_Attachment in usage do result += {.DEPTH_STENCIL_ATTACHMENT}
	if .Transfer_Source in usage          do result += {.TRANSFER_SRC}
	if .Transfer_Destination in usage     do result += {.TRANSFER_DST}
	return result
}

has_valid_texture_usage_bits :: proc "contextless" (usage: Texture_Usage) -> bool {
	known := Texture_Usage{.Sampled, .Storage, .Color_Attachment, .Depth_Stencil_Attachment, .Transfer_Source, .Transfer_Destination}
	return usage != {} && (usage - known) == {}
}

texture_compression :: proc "contextless" (format: Format) -> Texture_Compression {
	#partial switch format {
	case .Bc3_Srgb, .Bc3_Unorm, .Bc5_Rg, .Bc6h_Ufloat, .Bc6h_Sfloat, .Bc7_Srgb, .Bc7_Unorm:
		return .Bc
	case .Astc_4x4_Srgb, .Astc_4x4_Unorm:
		return .Astc
	case .Eac_Rg:
		return .Etc2
	case:
		return .None
	}
}

optimal_format_features :: proc(physical_device: vk.PhysicalDevice, format: Format) -> vk.FormatFeatureFlags2 {
	properties3 := vk.FormatProperties3 {
		sType = .FORMAT_PROPERTIES_3,
	}
	properties2 := vk.FormatProperties2 {
		sType = .FORMAT_PROPERTIES_2,
		pNext = &properties3,
	}
	vk.GetPhysicalDeviceFormatProperties2(physical_device, to_vk_format(format), &properties2)
	return properties3.optimalTilingFeatures
}

to_vk_filter :: proc "contextless" (filter: Filter) -> vk.Filter {
	return .NEAREST if filter == .Nearest else .LINEAR
}

to_vk_mipmap_mode :: proc "contextless" (filter: Filter) -> vk.SamplerMipmapMode {
	return .NEAREST if filter == .Nearest else .LINEAR
}

to_vk_compare_op :: proc "contextless" (op: Compare_Op, default_op: vk.CompareOp) -> vk.CompareOp {
	switch op {
	case .Default:       return default_op
	case .Never:         return .NEVER
	case .Less:          return .LESS
	case .Equal:         return .EQUAL
	case .Less_Equal:    return .LESS_OR_EQUAL
	case .Greater:       return .GREATER
	case .Not_Equal:     return .NOT_EQUAL
	case .Greater_Equal: return .GREATER_OR_EQUAL
	case .Always:        return .ALWAYS
	}
	return default_op
}

to_vk_blend_factor :: proc "contextless" (factor: Blend_Factor, default_factor: vk.BlendFactor) -> vk.BlendFactor {
	switch factor {
	case .Default:                     return default_factor
	case .Zero:                        return .ZERO
	case .One:                         return .ONE
	case .Source_Color:                return .SRC_COLOR
	case .One_Minus_Source_Color:      return .ONE_MINUS_SRC_COLOR
	case .Destination_Color:           return .DST_COLOR
	case .One_Minus_Destination_Color: return .ONE_MINUS_DST_COLOR
	case .Source_Alpha:                return .SRC_ALPHA
	case .One_Minus_Source_Alpha:      return .ONE_MINUS_SRC_ALPHA
	case .Destination_Alpha:           return .DST_ALPHA
	case .One_Minus_Destination_Alpha: return .ONE_MINUS_DST_ALPHA
	case .Source_Alpha_Saturate:       return .SRC_ALPHA_SATURATE
	}
	return default_factor
}

to_vk_topology :: proc "contextless" (topology: Primitive_Topology) -> vk.PrimitiveTopology {
	switch topology {
	case .Triangles: return .TRIANGLE_LIST
	case .Lines:     return .LINE_LIST
	case .Points:    return .POINT_LIST
	}
	return .TRIANGLE_LIST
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

to_vk_present_mode :: proc "contextless" (mode: Present_Mode) -> vk.PresentModeKHR {
	switch mode {
	case .Fifo:         return .FIFO
	case .Fifo_Relaxed: return .FIFO_RELAXED
	case .Mailbox:      return .MAILBOX
	case .Immediate:    return .IMMEDIATE
	}
	return .FIFO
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

to_vk_stage :: proc "contextless" (stages: Stage) -> vk.PipelineStageFlags2 {
	result: vk.PipelineStageFlags2
	if .Indirect in stages || .Dispatch_Indirect in stages do result += {.DRAW_INDIRECT}
	if .Index_Input in stages                              do result += {.INDEX_INPUT}
	if .Vertex in stages                                   do result += {.VERTEX_SHADER}
	if .Depth_Stencil_Tests in stages                      do result += {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	if .Fragment in stages                                 do result += {.FRAGMENT_SHADER}
	if .Color_Output in stages                             do result += {.COLOR_ATTACHMENT_OUTPUT}
	if .Compute in stages                                  do result += {.COMPUTE_SHADER}
	if .Transfer in stages                                 do result += {.COPY}
	if .Host in stages                                     do result += {.HOST}
	if .All_Commands in stages                             do result += {.ALL_COMMANDS}
	return result
}

to_vk_access :: proc "contextless" (accesses: Access, descriptor_heap := false) -> vk.AccessFlags2 {
	result: vk.AccessFlags2
	if .Transfer_Read in accesses       do result += {.TRANSFER_READ}
	if .Transfer_Write in accesses      do result += {.TRANSFER_WRITE}
	if .Shader_Read in accesses         do result += {.SHADER_STORAGE_READ, .SHADER_SAMPLED_READ, .UNIFORM_READ}
	if .Shader_Write in accesses        do result += {.SHADER_STORAGE_WRITE}
	if .Color_Read in accesses          do result += {.COLOR_ATTACHMENT_READ}
	if .Color_Write in accesses         do result += {.COLOR_ATTACHMENT_WRITE}
	if .Depth_Stencil_Read in accesses  do result += {.DEPTH_STENCIL_ATTACHMENT_READ}
	if .Depth_Stencil_Write in accesses do result += {.DEPTH_STENCIL_ATTACHMENT_WRITE}
	if .Indirect_Read in accesses       do result += {.INDIRECT_COMMAND_READ}
	if .Index_Read in accesses          do result += {.INDEX_READ}
	if .Host_Read in accesses           do result += {.HOST_READ}
	if .Host_Write in accesses          do result += {.HOST_WRITE}
	if .Descriptor_Read in accesses {
		result += {.SAMPLER_HEAP_READ_EXT, .RESOURCE_HEAP_READ_EXT} if descriptor_heap else {.DESCRIPTOR_BUFFER_READ_EXT}
	}
	return result
}

is_usable_memory_type :: proc "contextless" (properties: ^vk.PhysicalDeviceMemoryProperties, index: u32) -> bool {
	type := properties.memoryTypes[index]
	if (type.propertyFlags & FORBIDDEN_MEMORY_PROPERTIES) != {} {
		return false
	}
	return (.TILE_MEMORY_QCOM not_in properties.memoryHeaps[type.heapIndex].flags)
}

// -----------------------------------------------------------------------------
// Swapchain Retirement Queue Helpers
// -----------------------------------------------------------------------------

swapchain_delete_queue_push :: proc(
	q: ^Swapchain_Delete_Queue,
	retire_value: u64,
	swapchain: vk.SwapchainKHR,
	view: vk.ImageView,
	loc := #caller_location,
) -> Error {
	assert(swapchain != 0 && view != 0, "swapchain_delete_queue_push requires valid swapchain and view", loc)
	if queue.len(q^) != 0 {
		assert(queue.back(q).retire_value <= retire_value, "swapchain deletion retire values must be monotonic", loc)
	}
	_, err := queue.push_back(q, Deferred_Swapchain_Image{
		retire_value = retire_value,
		swapchain    = swapchain,
		view         = view,
	}, loc)
	if err != .None do return err
	return nil
}

swapchain_delete_queue_collect :: proc(q: ^Swapchain_Delete_Queue, device: vk.Device, completed_value: u64) {
	for queue.len(q^) != 0 && queue.front(q).retire_value <= completed_value {
		entry := queue.pop_front(q)
		final_image := queue.len(q^) == 0 || queue.front(q).swapchain != entry.swapchain
		vk.DestroyImageView(device, entry.view, nil)
		if final_image {
			vk.DestroySwapchainKHR(device, entry.swapchain, nil)
		}
	}
}

// -----------------------------------------------------------------------------
// Device Memory, Buffer & Image Capability Helpers
// -----------------------------------------------------------------------------

device_find_memory_type :: proc(
	d: ^Device,
	bits: u32,
	required: vk.MemoryPropertyFlags,
	preferred: vk.MemoryPropertyFlags,
	minimum_heap_size: vk.DeviceSize,
	avoided: vk.MemoryPropertyFlags = {},
) -> (output: u32, ok: bool) {
	has_best := false
	best_is_avoided := false
	best: u32 = 0
	best_score: u32 = 0
	best_heap_size: vk.DeviceSize = 0
	for i: u32 = 0; i < d.memory_properties.memoryTypeCount; i += 1 {
		if (bits & (1 << i)) == 0 do continue
		flags := d.memory_properties.memoryTypes[i].propertyFlags
		if (flags & required) != required do continue
		if !is_usable_memory_type(&d.memory_properties, i) do continue
		heap := d.memory_properties.memoryHeaps[d.memory_properties.memoryTypes[i].heapIndex]
		if heap.size < minimum_heap_size do continue
		is_avoided := (flags & avoided) != {}
		score := u32(intrinsics.count_ones(transmute(u32)(flags & preferred)))
		if !has_best || (best_is_avoided && !is_avoided) ||
		   (best_is_avoided == is_avoided && (score > best_score || (score == best_score && heap.size > best_heap_size))) {
			best = i
			has_best = true
			best_is_avoided = is_avoided
			best_score = score
			best_heap_size = heap.size
		}
	}
	if !has_best do return 0, false
	return best, true
}

device_create_backing_buffer :: proc(
	d: ^Device,
	size: vk.DeviceSize,
	usage: vk.BufferUsageFlags,
	required: vk.MemoryPropertyFlags,
	preferred: vk.MemoryPropertyFlags,
	avoided: vk.MemoryPropertyFlags = {},
	loc := #caller_location,
) -> (output: Backing_Buffer, err: Error) {
	result: Backing_Buffer
	buffer_info := vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = size,
		usage                 = usage,
		sharingMode           = .CONCURRENT if len(d.queue_families) > 1 else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(d.queue_families)) if len(d.queue_families) > 1 else 0,
		pQueueFamilyIndices   = raw_data(d.queue_families[:]) if len(d.queue_families) > 1 else nil,
	}
	vk_check(vk.CreateBuffer(d.device, &buffer_info, nil, &result.buffer), "vkCreateBuffer", u64(size), loc) or_return

	requirements: vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(d.device, result.buffer, &requirements)
	memory_type, has_memory_type := device_find_memory_type(
		d,
		requirements.memoryTypeBits,
		required,
		preferred,
		requirements.size,
		avoided,
	)
	if !has_memory_type {
		vk.DestroyBuffer(d.device, result.buffer, nil)
		detail := "no compatible CPU-visible memory heap" if (.HOST_VISIBLE in required) else "no compatible device-local memory heap"
		return {}, unsupported_err(.Memory_Type_Unavailable, detail, loc)
	}

	allocate_flags := vk.MemoryAllocateFlagsInfo {
		sType = .MEMORY_ALLOCATE_FLAGS_INFO,
		flags = {.DEVICE_ADDRESS} if (.SHADER_DEVICE_ADDRESS in usage) else {},
	}
	allocate_info := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		pNext           = &allocate_flags if (.SHADER_DEVICE_ADDRESS in usage) else nil,
		allocationSize  = requirements.size,
		memoryTypeIndex = memory_type,
	}
	operation := "vkAllocateMemory (CPU-visible GPU heap)" if (.HOST_VISIBLE in required) else "vkAllocateMemory (GPU-only heap)"
	alloc_res := vk.AllocateMemory(d.device, &allocate_info, nil, &result.memory)
	// If preferred memory (e.g. a small 256 MiB BAR without ReBAR) is full, retry without `preferred`.
	if alloc_res == .ERROR_OUT_OF_DEVICE_MEMORY && preferred != {} {
		fallback_bits := requirements.memoryTypeBits & ~(u32(1) << memory_type)
		if fallback_type, ok := device_find_memory_type(d, fallback_bits, required, {}, requirements.size, avoided); ok {
			allocate_info.memoryTypeIndex = fallback_type
			alloc_res = vk.AllocateMemory(d.device, &allocate_info, nil, &result.memory)
		}
	}
	if alloc_err_val := vk_check(alloc_res, operation, u64(requirements.size), loc); alloc_err_val != nil {
		vk.DestroyBuffer(d.device, result.buffer, nil)
		return {}, alloc_err_val
	}
	if bind_err := vk_check(vk.BindBufferMemory(d.device, result.buffer, result.memory, 0), "vkBindBufferMemory", u64(requirements.size), loc); bind_err != nil {
		vk.DestroyBuffer(d.device, result.buffer, nil)
		vk.FreeMemory(d.device, result.memory, nil)
		return {}, bind_err
	}

	if .HOST_VISIBLE in required {
		if map_err := vk_check(vk.MapMemory(d.device, result.memory, 0, vk.DeviceSize(vk.WHOLE_SIZE), {}, &result.mapped), "vkMapMemory", u64(requirements.size), loc); map_err != nil {
			vk.DestroyBuffer(d.device, result.buffer, nil)
			vk.FreeMemory(d.device, result.memory, nil)
			return {}, map_err
		}
	}

	if .SHADER_DEVICE_ADDRESS in usage {
		address_info := vk.BufferDeviceAddressInfo {
			sType  = .BUFFER_DEVICE_ADDRESS_INFO,
			buffer = result.buffer,
		}
		result.address = vk.GetBufferDeviceAddress(d.device, &address_info)
	}

	return result, nil
}

device_destroy_backing_buffer :: proc(d: ^Device, backing: Backing_Buffer) {
	if backing.mapped != nil do vk.UnmapMemory(d.device, backing.memory)
	if backing.buffer != 0 do vk.DestroyBuffer(d.device, backing.buffer, nil)
	if backing.memory != 0 do vk.FreeMemory(d.device, backing.memory, nil)
}

buffer_memory_requirements :: proc(d: ^Device, usage: vk.BufferUsageFlags) -> vk.MemoryRequirements {
	buffer_info := vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = 1,
		usage                 = usage,
		sharingMode           = .CONCURRENT if len(d.queue_families) > 1 else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(d.queue_families)) if len(d.queue_families) > 1 else 0,
		pQueueFamilyIndices   = raw_data(d.queue_families[:]) if len(d.queue_families) > 1 else nil,
	}
	requirements_info := vk.DeviceBufferMemoryRequirements {
		sType       = .DEVICE_BUFFER_MEMORY_REQUIREMENTS,
		pCreateInfo = &buffer_info,
	}
	requirements := vk.MemoryRequirements2 {
		sType = .MEMORY_REQUIREMENTS_2,
	}
	vk.GetDeviceBufferMemoryRequirements(d.device, &requirements_info, &requirements)
	return requirements.memoryRequirements
}

supports_gpu_heap_memory :: proc(d: ^Device) -> bool {
	ordinary := buffer_memory_requirements(d, UNIVERSAL_BUFFER_USAGE)
	if _, ok := device_find_memory_type(d, ordinary.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, ordinary.size); !ok {
		return false
	}
	if _, ok := device_find_memory_type(d, ordinary.memoryTypeBits, {.DEVICE_LOCAL}, {}, ordinary.size, {.HOST_VISIBLE}); !ok {
		return false
	}
	if d.descriptor_heap {
		descriptor := buffer_memory_requirements(d, UNIVERSAL_BUFFER_USAGE + {.DESCRIPTOR_HEAP_EXT})
		_, ok := device_find_memory_type(d, descriptor.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, descriptor.size)
		return ok
	}
	for usage in ([2]vk.BufferUsageFlags{
		{.SHADER_DEVICE_ADDRESS, .RESOURCE_DESCRIPTOR_BUFFER_EXT},
		{.SHADER_DEVICE_ADDRESS, .SAMPLER_DESCRIPTOR_BUFFER_EXT},
	}) {
		descriptor := buffer_memory_requirements(d, usage)
		if _, ok := device_find_memory_type(d, descriptor.memoryTypeBits, CPU_VISIBLE_REQUIRED_PROPERTIES, CPU_VISIBLE_PREFERRED_PROPERTIES, descriptor.size); !ok {
			return false
		}
	}
	return true
}

device_allocate_descriptor_heap :: proc(
	d: ^Device,
	size: vk.DeviceSize,
	kind: Descriptor_Heap_Kind,
	loc := #caller_location,
) -> (res: Gpu_Heap, err: Error) {
	if !d.descriptor_heap {
		usage := vk.BufferUsageFlags{.SHADER_DEVICE_ADDRESS}
		usage += {.RESOURCE_DESCRIPTOR_BUFFER_EXT} if kind == .Texture else {.SAMPLER_DESCRIPTOR_BUFFER_EXT}
		alignment := max(u64(d.descriptor_properties.descriptorBufferOffsetAlignment), GPU_ALLOCATION_ALIGNMENT)
		backing_size := vk.DeviceSize(u64(size) + (alignment - 1))

		owner := new(Gpu_Heap_Owner, d.allocator, loc) or_return
		owner.state = d
		backing, buf_err := device_create_backing_buffer(
			d,
			backing_size,
			usage,
			CPU_VISIBLE_REQUIRED_PROPERTIES,
			CPU_VISIBLE_PREFERRED_PROPERTIES,
			{},
			loc,
		)
		if buf_err != nil {
			free(owner, d.allocator, loc)
			return {}, buf_err
		}
		owner.backing = backing
		gpu_address := align_up(u64(backing.address), alignment, loc)
		offset := gpu_address - u64(backing.address)
		return Gpu_Heap{
			range = {
				cpu = rawptr(uintptr(backing.mapped) + uintptr(offset)),
				gpu = {
					ptr  = rawptr(uintptr(gpu_address)),
					size = u64(size),
				},
			},
			owner = owner,
		}, nil
	}

	resource_alignment := max(u64(d.heap_properties.imageDescriptorAlignment), u64(d.heap_properties.bufferDescriptorAlignment))
	reserved_alignment := resource_alignment if kind == .Texture else u64(d.heap_properties.samplerDescriptorAlignment)
	heap_alignment := u64(d.heap_properties.resourceHeapAlignment) if kind == .Texture else u64(d.heap_properties.samplerHeapAlignment)
	reserved_size := u64(d.heap_properties.minResourceHeapReservedRange) if kind == .Texture else u64(d.heap_properties.minSamplerHeapReservedRange)

	reserved_offset := align_up(u64(size), max(reserved_alignment, 1), loc)
	bind_size := reserved_offset + reserved_size
	alloc_alignment := max(heap_alignment, GPU_ALLOCATION_ALIGNMENT)
	backing_size := vk.DeviceSize(bind_size + (alloc_alignment - 1))

	owner := new(Gpu_Heap_Owner, d.allocator, loc) or_return
	owner.state = d
	backing, buf_err := device_create_backing_buffer(
		d,
		backing_size,
		UNIVERSAL_BUFFER_USAGE + {.DESCRIPTOR_HEAP_EXT},
		CPU_VISIBLE_REQUIRED_PROPERTIES,
		CPU_VISIBLE_PREFERRED_PROPERTIES,
		{},
		loc,
	)
	if buf_err != nil {
		free(owner, d.allocator, loc)
		return {}, buf_err
	}
	owner.backing = backing
	gpu_address := align_up(u64(backing.address), alloc_alignment, loc)
	offset := gpu_address - u64(backing.address)
	return Gpu_Heap{
		range = {
			cpu = rawptr(uintptr(backing.mapped) + uintptr(offset)),
			gpu = {
				ptr  = rawptr(uintptr(gpu_address)),
				size = u64(size),
			},
		},
		owner = owner,
	}, nil
}

make_heap_bind_info :: proc "contextless" (
	heap: Gpu_Ptr,
	reserved_alignment: u64,
	reserved_size: u64,
	loc := #caller_location,
) -> vk.BindHeapInfoEXT {
	reserved_offset := align_up(heap.size, max(reserved_alignment, 1), loc)
	return vk.BindHeapInfoEXT{
		sType = .BIND_HEAP_INFO_EXT,
		heapRange = {
			address = vk.DeviceAddress(uintptr(heap.ptr)),
			size    = vk.DeviceSize(reserved_offset + reserved_size),
		},
		reservedRangeOffset = vk.DeviceSize(reserved_offset),
		reservedRangeSize   = vk.DeviceSize(reserved_size),
	}
}

fits_image_format_properties :: proc "contextless" (image_info: ^vk.ImageCreateInfo, properties: ^vk.ImageFormatProperties) -> bool {
	return image_info.extent.width <= properties.maxExtent.width &&
	       image_info.extent.height <= properties.maxExtent.height &&
	       image_info.extent.depth <= properties.maxExtent.depth &&
	       image_info.mipLevels <= properties.maxMipLevels &&
	       image_info.arrayLayers <= properties.maxArrayLayers
}

supports_image_create_info :: proc(
	d: ^Device,
	image_info: ^vk.ImageCreateInfo,
	output: ^vk.ImageFormatProperties = nil,
	loc := #caller_location,
) -> (supported: bool, err: Error) {
	format_info := vk.PhysicalDeviceImageFormatInfo2 {
		sType  = .PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
		format = image_info.format,
		type   = image_info.imageType,
		tiling = image_info.tiling,
		usage  = image_info.usage,
		flags  = image_info.flags,
	}
	properties := vk.ImageFormatProperties2 {
		sType = .IMAGE_FORMAT_PROPERTIES_2,
	}
	result := vk.GetPhysicalDeviceImageFormatProperties2(d.physical_device, &format_info, &properties)
	if result == .ERROR_FORMAT_NOT_SUPPORTED do return false, nil
	vk_check(result, "vkGetPhysicalDeviceImageFormatProperties2", 0, loc) or_return
	if output != nil do output^ = properties.imageFormatProperties
	return fits_image_format_properties(image_info, &properties.imageFormatProperties), nil
}

image_memory_requirements :: proc(d: ^Device, image_info: ^vk.ImageCreateInfo) -> vk.MemoryRequirements {
	requirements_info := vk.DeviceImageMemoryRequirements {
		sType       = .DEVICE_IMAGE_MEMORY_REQUIREMENTS,
		pCreateInfo = image_info,
	}
	requirements := vk.MemoryRequirements2 {
		sType = .MEMORY_REQUIREMENTS_2,
	}
	vk.GetDeviceImageMemoryRequirements(d.device, &requirements_info, &requirements)
	return requirements.memoryRequirements
}

include_texture_heap_alignment :: proc "contextless" (d: ^Device, requirements: vk.MemoryRequirements) {
	if u64(requirements.alignment) > d.texture_heap_alignment {
		d.texture_heap_alignment = u64(requirements.alignment)
	}
}

select_texture_memory_type :: proc(d: ^Device, loc := #caller_location) -> (ok: bool, err: Error) {
	color_features := d.format_features[Format.Rgba8_Unorm]
	if .SAMPLED_IMAGE not_in color_features do return false, nil
	probe_2d_size := min(d.physical_properties.limits.maxImageDimension2D, 2048)
	color_usage := vk.ImageUsageFlags{.SAMPLED}
	if .COLOR_ATTACHMENT in color_features do color_usage += {.COLOR_ATTACHMENT}
	image_info := vk.ImageCreateInfo {
		sType                 = .IMAGE_CREATE_INFO,
		imageType             = .D2,
		format                = .R8G8B8A8_UNORM,
		extent                = {width = probe_2d_size, height = probe_2d_size, depth = 1},
		mipLevels             = 1,
		arrayLayers           = 1,
		samples               = {._1},
		tiling                = .OPTIMAL,
		usage                 = color_usage,
		sharingMode           = .CONCURRENT if len(d.queue_families) > 1 else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(d.queue_families)) if len(d.queue_families) > 1 else 0,
		pQueueFamilyIndices   = raw_data(d.queue_families[:]) if len(d.queue_families) > 1 else nil,
		initialLayout         = .UNDEFINED,
	}
	if supported := supports_image_create_info(d, &image_info, nil, loc) or_return; !supported {
		image_info.usage = {.SAMPLED}
		if fallback_supported := supports_image_create_info(d, &image_info, nil, loc) or_return; !fallback_supported {
			return false, nil
		}
	}
	color_requirements := image_memory_requirements(d, &image_info)
	memory_type_bits := color_requirements.memoryTypeBits
	include_texture_heap_alignment(d, color_requirements)

	broad_texture_usage :: Texture_Usage{.Sampled, .Storage, .Transfer_Destination}
	broad_features := d.format_features[Format.Rgba32_Float]
	broad_required_features := required_format_features(broad_texture_usage)
	if (broad_features & broad_required_features) == broad_required_features {
		probe_3d_size := min(d.physical_properties.limits.maxImageDimension3D, 2048)
		image_info.imageType = .D3
		image_info.format = .R32G32B32A32_SFLOAT
		image_info.extent = {width = probe_3d_size, height = probe_3d_size, depth = min(probe_3d_size, 4)}
		image_info.mipLevels = 32 - intrinsics.count_leading_zeros(probe_3d_size)
		image_info.usage = {.SAMPLED, .STORAGE, .TRANSFER_DST}
		if supported := supports_image_create_info(d, &image_info, nil, loc) or_return; supported {
			req_3d := image_memory_requirements(d, &image_info)
			if (memory_type_bits & req_3d.memoryTypeBits) != 0 {
				memory_type_bits &= req_3d.memoryTypeBits
			}
			include_texture_heap_alignment(d, req_3d)
		}
	}

	depth_stencil_formats := [?]Format{
		.D16_Unorm,
		.D24_Unorm_S8_Uint,
		.D32_Float,
		.S8_Uint,
		.D32_Float_S8_Uint,
	}
	storage_features := required_format_features({.Storage})
	for format in depth_stencil_formats {
		features := d.format_features[format]
		combined := has_depth_aspect(format) && has_stencil_aspect(format)
		compatibility_usage: vk.ImageUsageFlags
		if .SAMPLED_IMAGE in features {
			compatibility_usage = {.SAMPLED}
		} else if .DEPTH_STENCIL_ATTACHMENT in features {
			compatibility_usage = {.DEPTH_STENCIL_ATTACHMENT}
		} else if (features & storage_features) == storage_features {
			compatibility_usage = {.STORAGE}
		} else if !combined && .TRANSFER_SRC in features {
			compatibility_usage = {.TRANSFER_SRC}
		} else if !combined && .TRANSFER_DST in features {
			compatibility_usage = {.TRANSFER_DST}
		}
		if compatibility_usage != {} {
			image_info.imageType = .D2
			image_info.format = to_vk_format(format)
			image_info.extent = {width = 1, height = 1, depth = 1}
			image_info.mipLevels = 1
			image_info.usage = compatibility_usage
			compatibility_properties: vk.ImageFormatProperties
			if compat_ok := supports_image_create_info(d, &image_info, &compatibility_properties, loc) or_return; compat_ok {
				image_info.extent = {width = 512, height = 512, depth = 1}
				if .SAMPLED_IMAGE in features && .DEPTH_STENCIL_ATTACHMENT in features {
					image_info.usage = {.SAMPLED, .DEPTH_STENCIL_ATTACHMENT}
				}
				supported: bool
				if image_info.usage == compatibility_usage {
					supported = fits_image_format_properties(&image_info, &compatibility_properties)
				} else {
					supported = supports_image_create_info(d, &image_info, nil, loc) or_return
				}
				if !supported && image_info.usage != compatibility_usage {
					image_info.usage = compatibility_usage
					supported = fits_image_format_properties(&image_info, &compatibility_properties)
				}
				if !supported {
					image_info.extent = {width = 1, height = 1, depth = 1}
					image_info.usage = compatibility_usage
				}
				requirements := image_memory_requirements(d, &image_info)
				memory_type_bits &= requirements.memoryTypeBits
				include_texture_heap_alignment(d, requirements)
			}
		}
	}
	mem_type, found := device_find_memory_type(d, memory_type_bits, {.DEVICE_LOCAL}, {}, 1, {.HOST_VISIBLE})
	if found do d.texture_memory_type = mem_type
	return found, nil
}

// -----------------------------------------------------------------------------
// Presentation Contexts & Retirement Helpers
// -----------------------------------------------------------------------------

query_timeline_value :: proc(semaphore: ^Timeline_Semaphore, loc := #caller_location) -> (value: u64, err: Error) {
	vk_check(vk.GetSemaphoreCounterValue(semaphore.state.device, semaphore.semaphore, &value), "vkGetSemaphoreCounterValue", 0, loc) or_return
	return value, nil
}

device_poll_presentation_retirement :: proc(d: ^Device, loc := #caller_location) -> Error {
	if d.presentation_retirement == 0 || d.completed_presentation_retirement == d.presentation_retirement_value {
		return nil
	}
	completed: u64 = 0
	vk_check(vk.GetSemaphoreCounterValue(d.device, d.presentation_retirement, &completed), "vkGetSemaphoreCounterValue (presentation)", 0, loc) or_return
	assert(completed >= d.completed_presentation_retirement && completed <= d.presentation_retirement_value, "presentation retirement counter out of range", loc)
	if completed == d.completed_presentation_retirement do return nil
	d.completed_presentation_retirement = completed
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

device_wait_presentation_retirement :: proc(d: ^Device, value: u64, loc := #caller_location) -> Error {
	assert(value <= d.presentation_retirement_value, "cannot wait beyond signaled presentation retirement value", loc)
	if value <= d.completed_presentation_retirement {
		swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
		return nil
	}
	val := value
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &d.presentation_retirement,
		pValues        = &val,
	}
	vk_check(vk.WaitSemaphores(d.device, &wait_info, ~u64(0)), "vkWaitSemaphores (presentation)", 0, loc) or_return
	d.completed_presentation_retirement = value
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

device_next_presentation_retirement :: proc(d: ^Device, loc := #caller_location) -> (next: u64, err: Error) {
	next = d.presentation_retirement_value + 1
	if next - d.completed_presentation_retirement > d.max_timeline_value_difference {
		device_poll_presentation_retirement(d, loc) or_return
		if next - d.completed_presentation_retirement > d.max_timeline_value_difference {
			device_wait_presentation_retirement(d, next - d.max_timeline_value_difference, loc) or_return
		}
		assert(next - d.completed_presentation_retirement <= d.max_timeline_value_difference, "timeline value difference still exceeds device limit", loc)
	}
	d.presentation_retirement_value = next
	return next, nil
}

device_create_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) -> Error {
	assert(ctx.acquired == 0 && ctx.rendered == 0 && ctx.presented == 0 && ctx.swapchain == 0 && !ctx.present_pending, "present context must be empty before creation", loc)
	semaphore_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
	}
	vk_check(vk.CreateSemaphore(d.device, &semaphore_info, nil, &ctx.acquired), "vkCreateSemaphore (acquire)", 0, loc) or_return
	if err := vk_check(vk.CreateSemaphore(d.device, &semaphore_info, nil, &ctx.rendered), "vkCreateSemaphore (present)", 0, loc); err != nil {
		device_destroy_present_context(d, ctx, loc)
		return err
	}
	fence_info := vk.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	if err := vk_check(vk.CreateFence(d.device, &fence_info, nil, &ctx.presented), "vkCreateFence", 0, loc); err != nil {
		device_destroy_present_context(d, ctx, loc)
		return err
	}
	return nil
}

device_destroy_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) {
	assert(!ctx.present_pending, "cannot destroy present context while presentation is pending", loc)
	if d.device != nil && ctx.acquired != 0 do vk.DestroySemaphore(d.device, ctx.acquired, nil)
	if d.device != nil && ctx.rendered != 0 do vk.DestroySemaphore(d.device, ctx.rendered, nil)
	if d.device != nil && ctx.presented != 0 do vk.DestroyFence(d.device, ctx.presented, nil)
	ctx^ = {}
}

device_queue_retired_swapchain :: proc(d: ^Device, retired: ^Retired_Swapchain, loc := #caller_location) -> Error {
	assert(retired.handle != 0 && len(retired.views) != 0, "retired swapchain must hold handle and views", loc)
	for view in retired.views {
		assert(view != 0, "retired swapchain view must be valid", loc)
		swapchain_delete_queue_push(&d.swapchain_delete_queue, d.presentation_retirement_value, retired.handle, view, loc) or_return
	}
	retired^ = {}
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

device_finish_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) -> Error {
	assert(!ctx.present_pending && ctx.swapchain != 0, "present context must have completed a swapchain present", loc)
	completed_swapchain := ctx.swapchain
	ctx.swapchain = 0
	for &retired in d.retired_swapchains {
		if retired.handle != completed_swapchain do continue
		for &pending in d.present_contexts {
			if pending.present_pending && pending.swapchain == completed_swapchain {
				return nil
			}
		}
		return device_queue_retired_swapchain(d, &retired, loc)
	}
	return nil
}

device_wait_present_context :: proc(d: ^Device, ctx: ^Present_Context, loc := #caller_location) -> Error {
	if !ctx.present_pending do return nil
	vk_check(vk.WaitForFences(d.device, 1, &ctx.presented, true, ~u64(0)), "vkWaitForFences (present)", 0, loc) or_return
	ctx.present_pending = false
	return device_finish_present_context(d, ctx, loc)
}

device_poll_present_contexts :: proc(d: ^Device, loc := #caller_location) -> Error {
	for index: u32 = 0; index < d.present_context_count; index += 1 {
		ctx := &d.present_contexts[index]
		if !ctx.present_pending do continue
		result := vk.GetFenceStatus(d.device, ctx.presented)
		if result == .NOT_READY do continue
		vk_check(result, "vkGetFenceStatus (present)", 0, loc) or_return
		ctx.present_pending = false
		device_finish_present_context(d, ctx, loc) or_return
	}
	return nil
}

device_drain_contexts :: proc(d: ^Device, loc := #caller_location) -> Error {
	device_wait_presentation_retirement(d, d.presentation_retirement_value, loc) or_return
	for index: u32 = 0; index < d.present_context_count; index += 1 {
		device_wait_present_context(d, &d.present_contexts[index], loc) or_return
	}
	for &retired in d.retired_swapchains {
		assert(retired.handle == 0, "retired swapchain still pending after draining contexts", loc)
	}
	swapchain_delete_queue_collect(&d.swapchain_delete_queue, d.device, d.completed_presentation_retirement)
	return nil
}

// -----------------------------------------------------------------------------
// Barriers, Enumeration, Feature Inspection & Layouts
// -----------------------------------------------------------------------------

record_image_barriers :: proc(command_buffer: vk.CommandBuffer, barriers: []vk.ImageMemoryBarrier2, loc := #caller_location) {
	assert(command_buffer != nil && len(barriers) != 0, "record_image_barriers requires a command buffer and at least one barrier", loc)
	dependency := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = u32(len(barriers)),
		pImageMemoryBarriers    = raw_data(barriers),
	}
	vk.CmdPipelineBarrier2(command_buffer, &dependency)
}

flush_barriers :: proc(commands: ^Command_Buffer, loc := #caller_location) {
	assert(commands != nil, "flush_barriers called with a null command buffer", loc)
	has_mem := commands.pending_barrier.sType != nil
	has_img := commands.acquire_barrier.image != 0
	if !has_mem && !has_img do return
	dependency := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		memoryBarrierCount      = 1 if has_mem else 0,
		pMemoryBarriers         = &commands.pending_barrier if has_mem else nil,
		imageMemoryBarrierCount = 1 if has_img else 0,
		pImageMemoryBarriers    = &commands.acquire_barrier if has_img else nil,
	}
	vk.CmdPipelineBarrier2(commands.command_buffer, &dependency)
	commands.pending_barrier = {}
	commands.acquire_barrier = {}
}

enumerate_device_extensions :: proc(
	physical_device: vk.PhysicalDevice,
	values: []vk.ExtensionProperties,
	loc := #caller_location,
) -> (count: u32, err: Error) {
	count = u32(len(values))
	result := vk.EnumerateDeviceExtensionProperties(physical_device, nil, &count, raw_data(values))
	if result == .INCOMPLETE do return count, unsupported_err(.No_Compatible_Device, "device extension list exceeded capacity", loc)
	return count, vk_check(result, "vkEnumerateDeviceExtensionProperties", 0, loc)
}

enumerate_instance_extensions :: proc(
	values: []vk.ExtensionProperties,
	loc := #caller_location,
) -> (count: u32, err: Error) {
	count = u32(len(values))
	result := vk.EnumerateInstanceExtensionProperties(nil, &count, raw_data(values))
	if result == .INCOMPLETE do return count, unsupported_err(.Missing_Instance_Extension, "instance extension list exceeded capacity", loc)
	return count, vk_check(result, "vkEnumerateInstanceExtensionProperties", 0, loc)
}

enumerate_instance_layers :: proc(
	values: []vk.LayerProperties,
	loc := #caller_location,
) -> (count: u32, err: Error) {
	count = u32(len(values))
	result := vk.EnumerateInstanceLayerProperties(&count, raw_data(values))
	if result == .INCOMPLETE do return count, unsupported_err(.Vulkan_Loader_Unavailable, "instance layer list exceeded capacity", loc)
	return count, vk_check(result, "vkEnumerateInstanceLayerProperties", 0, loc)
}

enumerate_physical_devices :: proc(
	instance: vk.Instance,
	values: []vk.PhysicalDevice,
	loc := #caller_location,
) -> (count: u32, err: Error) {
	count = u32(len(values))
	result := vk.EnumeratePhysicalDevices(instance, &count, raw_data(values))
	if result == .INCOMPLETE do return count, unsupported_err(.No_Compatible_Device, "physical device list exceeded capacity", loc)
	return count, vk_check(result, "vkEnumeratePhysicalDevices", 0, loc)
}

init_queried_features :: proc "contextless" (
	f: ^Queried_Features,
	include_maintenance5: bool,
	include_descriptor_heap: bool,
	include_descriptor_buffer: bool,
	include_address_commands: bool,
	include_unified_image_layouts: bool,
	include_swapchain_maintenance: bool,
) {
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

	f.core.pNext     = &f.vulkan11
	f.vulkan11.pNext = &f.vulkan12
	f.vulkan12.pNext = &f.vulkan13

	tail := &f.vulkan13.pNext
	if include_maintenance5 {
		tail^ = &f.maintenance5
		tail = &f.maintenance5.pNext
	}
	if include_descriptor_heap {
		tail^ = &f.descriptor_heap
		f.descriptor_heap.pNext = &f.untyped_pointers
		tail = &f.untyped_pointers.pNext
	}
	if include_descriptor_buffer {
		tail^ = &f.descriptor_buffer
		tail = &f.descriptor_buffer.pNext
	}
	if include_address_commands {
		tail^ = &f.address_commands
		tail = &f.address_commands.pNext
	}
	if include_unified_image_layouts {
		tail^ = &f.unified_image_layouts
		tail = &f.unified_image_layouts.pNext
	}
	if include_swapchain_maintenance {
		tail^ = &f.swapchain_maintenance
		tail = &f.swapchain_maintenance.pNext
	}
}

inspect_candidate :: proc(
	physical_device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
	loader_version: u32,
	khr_surface_maintenance1: bool,
	ext_surface_maintenance1: bool,
	desc: Device_Desc,
	output: ^Candidate,
	loc := #caller_location,
) -> (compatible: bool, err: Error) {
	extensions: [MAX_DEVICE_EXTENSIONS]vk.ExtensionProperties
	extension_count := enumerate_device_extensions(physical_device, extensions[:], loc) or_return

	ext_slice := extensions[:extension_count]
	address_commands_extension := has_extension_name(ext_slice, vk.KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME)
	unified_image_layouts_extension := has_extension_name(ext_slice, vk.KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)
	maintenance5_extension := has_extension_name(ext_slice, vk.KHR_MAINTENANCE_5_EXTENSION_NAME)
	heap_extension := !WVK_DISABLE_DESCRIPTOR_HEAP && has_extension_name(ext_slice, vk.EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)
	untyped_extension := has_extension_name(ext_slice, vk.KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)
	buffer_extension := has_extension_name(ext_slice, vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)

	if surface != 0 && !has_extension_name(ext_slice, vk.KHR_SWAPCHAIN_EXTENSION_NAME) {
		output.missing_extension = string(vk.KHR_SWAPCHAIN_EXTENSION_NAME)
		return false, nil
	}
	khr_swapchain_maintenance1 := !WVK_DISABLE_SWAPCHAIN_MAINTENANCE && surface != 0 && khr_surface_maintenance1 && has_extension_name(ext_slice, vk.KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
	ext_swapchain_maintenance1 := !WVK_DISABLE_SWAPCHAIN_MAINTENANCE && surface != 0 && ext_surface_maintenance1 && has_extension_name(ext_slice, vk.EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
	has_swapchain_maint_ext := khr_swapchain_maintenance1 || ext_swapchain_maintenance1

	result := Candidate {
		physical_device          = physical_device,
		copy_texture_granularity = {1, 1, 1},
		vulkan12_properties      = {sType = .PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES},
		heap_properties          = {sType = .PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT},
		descriptor_properties    = {sType = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT},
	}
	properties2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &result.vulkan12_properties,
	}
	prop_tail := &result.vulkan12_properties.pNext
	if heap_extension {
		prop_tail^ = &result.heap_properties
		prop_tail = &result.heap_properties.pNext
	}
	if buffer_extension {
		prop_tail^ = &result.descriptor_properties
		prop_tail = &result.descriptor_properties.pNext
	}
	vk.GetPhysicalDeviceProperties2(physical_device, &properties2)
	result.properties = properties2.properties
	result.vulkan12_properties.pNext = nil
	result.heap_properties.pNext = nil
	result.descriptor_properties.pNext = nil

	if result.properties.apiVersion < vk.API_VERSION_1_3 {
		output.rejection_reason = "Vulkan 1.3 or newer is required"
		return false, nil
	}

	has_core_maintenance5 := loader_version >= vk.API_VERSION_1_4 && result.properties.apiVersion >= vk.API_VERSION_1_4
	has_maintenance5_support := has_core_maintenance5 || maintenance5_extension
	can_try_native_heap := heap_extension && untyped_extension && has_maintenance5_support

	if !can_try_native_heap && !buffer_extension {
		if WVK_DISABLE_DESCRIPTOR_HEAP {
			output.missing_extension = string(vk.EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)
		} else {
			output.missing_extension = "VK_EXT_descriptor_heap (+ VK_KHR_shader_untyped_pointers + maintenance5) or VK_EXT_descriptor_buffer"
		}
		return false, nil
	}

	vk.GetPhysicalDeviceMemoryProperties(physical_device, &result.memory_properties)
	cpu_visible_memory := false
	for index: u32 = 0; index < result.memory_properties.memoryTypeCount; index += 1 {
		if !is_usable_memory_type(&result.memory_properties, index) do continue
		flags := result.memory_properties.memoryTypes[index].propertyFlags
		if (flags & CPU_VISIBLE_REQUIRED_PROPERTIES) == CPU_VISIBLE_REQUIRED_PROPERTIES {
			cpu_visible_memory = true
			break
		}
	}
	if !cpu_visible_memory {
		output.rejection_reason = "no usable host-visible coherent memory type"
		return false, nil
	}

	features: Queried_Features
	init_queried_features(
		&features,
		has_maintenance5_support,
		can_try_native_heap,
		buffer_extension,
		address_commands_extension,
		unified_image_layouts_extension,
		has_swapchain_maint_ext,
	)
	vk.GetPhysicalDeviceFeatures2(physical_device, &features.core)

	native_heap_ok := can_try_native_heap &&
		bool(features.descriptor_heap.descriptorHeap) &&
		bool(features.untyped_pointers.shaderUntypedPointers) &&
		bool(features.maintenance5.maintenance5) &&
		bool(features.core.features.shaderStorageImageWriteWithoutFormat) &&
		u64(result.heap_properties.maxPushDataSize) >= size_of(u64)

	buffer_fallback_ok := buffer_extension &&
		bool(features.descriptor_buffer.descriptorBuffer) &&
		bool(features.vulkan12.descriptorIndexing) &&
		bool(features.vulkan12.runtimeDescriptorArray) &&
		bool(features.vulkan12.shaderSampledImageArrayNonUniformIndexing) &&
		bool(features.vulkan12.shaderStorageImageArrayNonUniformIndexing) &&
		bool(features.vulkan12.descriptorBindingVariableDescriptorCount) &&
		bool(features.core.features.shaderSampledImageArrayDynamicIndexing) &&
		bool(features.core.features.shaderStorageImageArrayDynamicIndexing) &&
		result.properties.limits.maxPushConstantsSize >= size_of(u64) &&
		result.properties.limits.maxBoundDescriptorSets >= 3

	if !native_heap_ok && !buffer_fallback_ok {
		if can_try_native_heap && !buffer_extension {
			output.rejection_reason = "missing required descriptor heap features (descriptorHeap, shaderUntypedPointers, maintenance5, shaderStorageImageWriteWithoutFormat)"
		} else {
			output.rejection_reason = "missing required descriptor buffer features (descriptorBuffer, runtimeDescriptorArray, variableDescriptorCount, nonUniformIndexing)"
		}
		return false, nil
	}

	Required_Feature :: struct {
		available: b32,
		name:      string,
	}
	required_checks := [?]Required_Feature{
		{features.core.features.shaderInt16,                                     "missing required feature: shaderInt16"},
		{features.core.features.shaderInt64,                                     "missing required feature: shaderInt64"},
		{features.core.features.samplerAnisotropy,                               "missing required feature: samplerAnisotropy"},
		{features.core.features.depthBiasClamp,                                  "missing required feature: depthBiasClamp"},
		{features.core.features.independentBlend,                                "missing required feature: independentBlend"},
		{features.core.features.fragmentStoresAndAtomics,                        "missing required feature: fragmentStoresAndAtomics"},
		{features.core.features.multiDrawIndirect,                               "missing required feature: multiDrawIndirect"},
		{features.core.features.drawIndirectFirstInstance,                       "missing required feature: drawIndirectFirstInstance"},
		{features.vulkan11.storageBuffer16BitAccess,                             "missing required feature: storageBuffer16BitAccess"},
		{features.vulkan11.shaderDrawParameters,                                 "missing required feature: shaderDrawParameters"},
		{features.vulkan12.shaderFloat16,                                        "missing required feature: shaderFloat16"},
		{features.vulkan12.scalarBlockLayout,                                    "missing required feature: scalarBlockLayout"},
		{features.vulkan12.bufferDeviceAddress,                                  "missing required feature: bufferDeviceAddress"},
		{features.vulkan12.timelineSemaphore,                                    "missing required feature: timelineSemaphore"},
		{features.vulkan13.synchronization2,                                     "missing required feature: synchronization2"},
		{features.vulkan13.dynamicRendering,                                     "missing required feature: dynamicRendering"},
		{features.vulkan13.maintenance4,                                         "missing required feature: maintenance4"},
	}
	for check in required_checks {
		if !check.available {
			output.rejection_reason = check.name
			return false, nil
		}
	}

	result.descriptor_heap                    = native_heap_ok
	result.maintenance5                       = native_heap_ok
	result.needs_maintenance5_ext             = native_heap_ok && !has_core_maintenance5
	result.address_commands                   = address_commands_extension && bool(features.address_commands.deviceAddressCommands)
	result.unified_image_layouts              = unified_image_layouts_extension && bool(features.unified_image_layouts.unifiedImageLayouts)
	result.image_cube_array                   = bool(features.core.features.imageCubeArray)
	result.texture_compression_bc             = bool(features.core.features.textureCompressionBC)
	result.texture_compression_astc           = bool(features.core.features.textureCompressionASTC_LDR)
	result.texture_compression_etc2           = bool(features.core.features.textureCompressionETC2)
	result.storage_input_output16             = bool(features.vulkan11.storageInputOutput16)
	result.storage_push_constant16            = bool(features.vulkan11.storagePushConstant16)
	result.storage_read_without_format        = bool(features.core.features.shaderStorageImageReadWithoutFormat)
	result.storage_write_without_format       = bool(features.core.features.shaderStorageImageWriteWithoutFormat)
	result.vertex_pipeline_stores_and_atomics = bool(features.core.features.vertexPipelineStoresAndAtomics)
	result.shader_demote_to_helper_invocation = bool(features.vulkan13.shaderDemoteToHelperInvocation)
	result.draw_indirect_count                = bool(features.vulkan12.drawIndirectCount)
	result.depth_clamp                        = bool(features.core.features.depthClamp)
	result.fill_mode_non_solid                = bool(features.core.features.fillModeNonSolid)
	result.swapchain_maintenance              = has_swapchain_maint_ext && bool(features.swapchain_maintenance.swapchainMaintenance1)
	result.khr_swapchain_maintenance          = khr_swapchain_maintenance1

	when WVK_DISABLE_DEVICE_ADDRESS_COMMANDS     do result.address_commands                   = false
	when WVK_DISABLE_UNIFIED_IMAGE_LAYOUTS       do result.unified_image_layouts              = false
	when WVK_DISABLE_STORAGE_READ_WITHOUT_FORMAT do result.storage_read_without_format        = false
	when WVK_DISABLE_VERTEX_STORES               do result.vertex_pipeline_stores_and_atomics = false
	when WVK_DISABLE_SHADER_DEMOTE               do result.shader_demote_to_helper_invocation = false
	when WVK_DISABLE_DRAW_INDIRECT_COUNT         do result.draw_indirect_count                = false
	when WVK_DISABLE_DEPTH_CLAMP                 do result.depth_clamp                        = false
	when WVK_DISABLE_WIREFRAME                   do result.fill_mode_non_solid                = false

	available_queue_count: u32 = 0
	vk.GetPhysicalDeviceQueueFamilyProperties(physical_device, &available_queue_count, nil)
	if available_queue_count > MAX_QUEUE_FAMILIES do return false, nil
	queues: [MAX_QUEUE_FAMILIES]vk.QueueFamilyProperties
	queue_count := available_queue_count
	vk.GetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_count, &queues[0])
	for index: u32 = 0; index < queue_count; index += 1 {
		if queues[index].queueCount == 0 do continue
		flags := queues[index].queueFlags
		type: u32 = 0
		if .GRAPHICS in flags {
			if .COMPUTE not_in flags do continue
		} else if .COMPUTE in flags {
			type = 1
		} else if .TRANSFER in flags && (flags - {.TRANSFER, .SPARSE_BINDING, .PROTECTED}) == {} {
			type = 2
		} else {
			continue
		}
		if result.queue_present[type] do continue
		presentation_supported: b32 = true
		if surface != 0 && type == 0 {
			vk_check(
				vk.GetPhysicalDeviceSurfaceSupportKHR(physical_device, index, surface, &presentation_supported),
				"vkGetPhysicalDeviceSurfaceSupportKHR",
				0,
				loc,
			) or_return
		}
		if presentation_supported {
			result.queue_families[type] = index
			result.queue_flags[type] = flags
			result.queue_present[type] = true
			result.timestamps[type] = desc.timestamp_query_count != 0 && queues[index].timestampValidBits == 64 && bool(features.vulkan12.hostQueryReset)
			if type == 2 {
				result.copy_texture_granularity = {
					queues[index].minImageTransferGranularity.width,
					queues[index].minImageTransferGranularity.height,
					queues[index].minImageTransferGranularity.depth,
				}
			}
		}
	}
	when WVK_DISABLE_MULTI_QUEUE {
		result.queue_present[1] = false
		result.queue_present[2] = false
		result.queue_flags[1] = {}
		result.queue_flags[2] = {}
		result.timestamps[1] = false
		result.timestamps[2] = false
		result.copy_texture_granularity = {1, 1, 1}
	}
	if !result.queue_present[0] {
		return false, nil
	}

	output^ = result
	return true, nil
}

physical_device_type_score :: proc "contextless" (t: vk.PhysicalDeviceType) -> int {
	#partial switch t {
	case .DISCRETE_GPU:   return 4
	case .INTEGRATED_GPU: return 3
	case .VIRTUAL_GPU:    return 2
	case .OTHER:          return 1
	case .CPU:            return 0
	}
	return 0
}

add_unique_extension :: proc(list: ^[dynamic; $N]cstring, name: cstring) {
	for existing in list^ {
		if existing == name do return
	}
	append(list, name)
}

create_descriptor_bindings :: proc(d: ^Device, loc := #caller_location) -> Error {
	if d.descriptor_heap {
		// DXC emits `ArrayStrideIdEXT = max(imageDescriptorSize, bufferDescriptorSize)` for ResourceDescriptorHeap
		// and `samplerDescriptorSize` for SamplerDescriptorHeap.
		d.resource_descriptor_stride = max(u64(d.heap_properties.imageDescriptorSize), u64(d.heap_properties.bufferDescriptorSize))
		d.sampler_descriptor_stride  = u64(d.heap_properties.samplerDescriptorSize)
		if d.resource_descriptor_stride == 0 || d.sampler_descriptor_stride == 0 {
			return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap descriptor size is zero", loc)
		}

		res_reserved := u64(d.heap_properties.minResourceHeapReservedRange)
		res_max      := u64(d.heap_properties.maxResourceHeapSize)
		smp_reserved := u64(d.heap_properties.minSamplerHeapReservedRange)
		smp_max      := u64(d.heap_properties.maxSamplerHeapSize)
		if res_max <= res_reserved || smp_max <= smp_reserved {
			return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap max size does not exceed reserved range", loc)
		}

		res_align := max(u64(d.heap_properties.imageDescriptorAlignment), u64(d.heap_properties.bufferDescriptorAlignment), 1)
		smp_align := max(u64(d.heap_properties.samplerDescriptorAlignment), 1)

		max_tex := min(u64(MAX_DESCRIPTOR_HEAP_SLOTS), (res_max - res_reserved) / d.resource_descriptor_stride)
		for max_tex > 0 && align_up(max_tex * d.resource_descriptor_stride, res_align, loc) + res_reserved > res_max {
			max_tex -= 1
		}
		max_smp := min(u64(MAX_DESCRIPTOR_HEAP_SLOTS), (smp_max - smp_reserved) / d.sampler_descriptor_stride)
		for max_smp > 0 && align_up(max_smp * d.sampler_descriptor_stride, smp_align, loc) + smp_reserved > smp_max {
			max_smp -= 1
		}
		if max_tex == 0 || max_smp == 0 {
			return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor heap limits are zero", loc)
		}

		d.max_sampled_descriptors = u32(max_tex)
		d.max_storage_descriptors = u32(max_tex)
		d.max_sampler_descriptors = u32(max_smp)
		return nil
	}

	limits := d.physical_properties.limits
	props  := d.descriptor_properties
	if props.maxDescriptorBufferBindings < 2 ||
	   props.maxResourceDescriptorBufferBindings == 0 ||
	   props.maxSamplerDescriptorBufferBindings == 0 ||
	   limits.maxBoundDescriptorSets < 3 {
		return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer binding limits are insufficient", loc)
	}
	if props.sampledImageDescriptorSize <= 0 || props.storageImageDescriptorSize <= 0 || props.samplerDescriptorSize <= 0 {
		return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer descriptor sizes are invalid", loc)
	}

	types        := [3]vk.DescriptorType{.SAMPLED_IMAGE, .STORAGE_IMAGE, .SAMPLER}
	set_limits   := [3]u32{limits.maxDescriptorSetSampledImages, limits.maxDescriptorSetStorageImages, limits.maxDescriptorSetSamplers}
	stage_limits := [3]u32{limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorStorageImages, limits.maxPerStageDescriptorSamplers}
	binding_flags := vk.DescriptorBindingFlags{.VARIABLE_DESCRIPTOR_COUNT}
	flags_info := vk.DescriptorSetLayoutBindingFlagsCreateInfo {
		sType         = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		bindingCount  = 1,
		pBindingFlags = &binding_flags,
	}

	sampler_limit := min(set_limits[2], stage_limits[2])
	if sampler_limit > limits.maxPerStageResources / 3 {
		sampler_limit = limits.maxPerStageResources / 3
	}
	image_limit := (limits.maxPerStageResources - sampler_limit) / 2 if limits.maxPerStageResources > sampler_limit else 0

	for index := 0; index < 3; index += 1 {
		count := min(set_limits[index], stage_limits[index])
		budget := sampler_limit if index == 2 else image_limit
		if count > budget do count = budget
		if count == 0 {
			return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer set count limit is zero", loc)
		}
		binding := vk.DescriptorSetLayoutBinding {
			binding         = 0,
			descriptorType  = types[index],
			descriptorCount = 1,
			stageFlags      = WVK_SHADER_STAGES,
		}
		layout_info := vk.DescriptorSetLayoutCreateInfo {
			sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			pNext        = &flags_info,
			flags        = {.DESCRIPTOR_BUFFER_EXT},
			bindingCount = 1,
			pBindings    = &binding,
		}
		variable_support := vk.DescriptorSetVariableDescriptorCountLayoutSupport {
			sType = .DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
		}
		support := vk.DescriptorSetLayoutSupport {
			sType = .DESCRIPTOR_SET_LAYOUT_SUPPORT,
			pNext = &variable_support,
		}
		vk.GetDescriptorSetLayoutSupport(d.device, &layout_info, &support)
		if !support.supported || variable_support.maxVariableDescriptorCount == 0 {
			return unsupported_err(.Descriptor_Limit_Exceeded, "variable descriptor count layout unsupported", loc)
		}
		binding.descriptorCount = min(count, variable_support.maxVariableDescriptorCount)
		vk.GetDescriptorSetLayoutSupport(d.device, &layout_info, &support)
		if !support.supported {
			return unsupported_err(.Descriptor_Limit_Exceeded, "descriptor buffer set layout unsupported", loc)
		}
		vk_check(vk.CreateDescriptorSetLayout(d.device, &layout_info, nil, &d.descriptor_layouts[index]), "vkCreateDescriptorSetLayout (descriptor buffer)", 0, loc) or_return
		d.descriptor_counts[index] = binding.descriptorCount
		vk.GetDescriptorSetLayoutBindingOffsetEXT(d.device, d.descriptor_layouts[index], 0, &d.descriptor_offsets[index])
	}

	sampled_size := u64(props.sampledImageDescriptorSize)
	storage_size := u64(props.storageImageDescriptorSize)
	sampler_size := u64(props.samplerDescriptorSize)
	offset_align := max(u64(props.descriptorBufferOffsetAlignment), 1)
	d.resource_descriptor_stride = sampled_size + storage_size
	d.sampler_descriptor_stride  = sampler_size

	res_range := u64(props.maxResourceDescriptorBufferRange)
	smp_range := u64(props.maxSamplerDescriptorBufferRange)
	off0 := u64(d.descriptor_offsets[0])
	off1 := u64(d.descriptor_offsets[1])
	off2 := u64(d.descriptor_offsets[2])

	max_tex := min(u64(d.descriptor_counts[0]), u64(d.descriptor_counts[1]), u64(MAX_DESCRIPTOR_HEAP_SLOTS))
	if res_range <= off0 + off1 {
		max_tex = 0
	} else {
		max_tex = min(max_tex, (res_range - off0 - off1) / (sampled_size + storage_size))
		for max_tex > 0 {
			storage_off := align_up(off0 + max_tex * sampled_size, offset_align, loc)
			if storage_off + off1 + max_tex * storage_size <= res_range do break
			max_tex -= 1
		}
	}

	max_smp := min(u64(d.descriptor_counts[2]), u64(limits.maxSamplerAllocationCount), u64(MAX_DESCRIPTOR_HEAP_SLOTS))
	if smp_range <= off2 {
		max_smp = 0
	} else {
		max_smp = min(max_smp, (smp_range - off2) / sampler_size)
	}
	if max_tex == 0 || max_smp == 0 {
		return unsupported_err(.Descriptor_Limit_Exceeded, "device descriptor buffer range limits are zero", loc)
	}

	d.max_sampled_descriptors = u32(max_tex)
	d.max_storage_descriptors = u32(max_tex)
	d.max_sampler_descriptors = u32(max_smp)

	push_range := vk.PushConstantRange {
		stageFlags = WVK_SHADER_STAGES,
		offset     = 0,
		size       = size_of(u64),
	}
	pipeline_layout_info := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = u32(len(d.descriptor_layouts)),
		pSetLayouts            = &d.descriptor_layouts[0],
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &push_range,
	}
	return vk_check(vk.CreatePipelineLayout(d.device, &pipeline_layout_info, nil, &d.pipeline_layout), "vkCreatePipelineLayout", 0, loc)
}

// -----------------------------------------------------------------------------
// Swapchain Internal Helpers
// -----------------------------------------------------------------------------

retire_swapchain_handle :: proc(swapchain: ^Swapchain, loc := #caller_location) -> Error {
	device := swapchain.state
	if swapchain.handle == 0 {
		assert(swapchain.image_count == 0, "empty swapchain must have zero images", loc)
		swapchain.width = 0
		swapchain.height = 0
		return nil
	}

	if !device.swapchain_maintenance {
		// Core WSI has no present-completion fence: drain the presentation queue only on retirement.
		main_q := device_queue(device, .Main)
		sync.mutex_lock(&main_q.mutex)
		wait_res := vk.QueueWaitIdle(main_q.queue)
		sync.mutex_unlock(&main_q.mutex)
		vk_check(wait_res, "vkQueueWaitIdle (swapchain retirement)", 0, loc) or_return
		device_drain_contexts(device, loc) or_return
		for index: u32 = 0; index < swapchain.image_count; index += 1 {
			if swapchain.render_views[index].view != 0 {
				vk.DestroyImageView(device.device, swapchain.render_views[index].view, nil)
			}
			if swapchain.rendered[index] != 0 {
				vk.DestroySemaphore(device.device, swapchain.rendered[index], nil)
			}
			swapchain.render_views[index] = {}
			swapchain.rendered[index] = 0
			swapchain.images[index] = 0
			swapchain.initialized[index] = false
		}
		vk.DestroySwapchainKHR(device.device, swapchain.handle, nil)
		swapchain.image_count = 0
		swapchain.handle = 0
		swapchain.width = 0
		swapchain.height = 0
		return nil
	}

	device_poll_present_contexts(device, loc) or_return
	retired := Retired_Swapchain {
		handle = swapchain.handle,
	}
	for index: u32 = 0; index < swapchain.image_count; index += 1 {
		render_view := &swapchain.render_views[index]
		append(&retired.views, render_view.view)
		render_view^ = {}
		swapchain.images[index] = 0
		swapchain.initialized[index] = false
	}
	swapchain.image_count = 0
	swapchain.handle = 0
	swapchain.width = 0
	swapchain.height = 0

	present_pending := false
	for index: u32 = 0; index < device.present_context_count; index += 1 {
		ctx := &device.present_contexts[index]
		if ctx.present_pending && ctx.swapchain == retired.handle {
			present_pending = true
			break
		}
	}
	if !present_pending {
		return device_queue_retired_swapchain(device, &retired, loc)
	}
	for &slot in device.retired_swapchains {
		if slot.handle == 0 {
			slot = retired
			return nil
		}
	}
	for index: u32 = 0; index < device.present_context_count; index += 1 {
		ctx := &device.present_contexts[index]
		if ctx.present_pending && ctx.swapchain == retired.handle {
			device_wait_present_context(device, ctx, loc) or_return
		}
	}
	return device_queue_retired_swapchain(device, &retired, loc)
}

destroy_owned_swapchain :: proc(device: ^Device, loc := #caller_location) {
	if device.swapchain == nil do return
	swapchain := device.swapchain
	assert(!swapchain.acquired && device.acquired_swapchain != swapchain, "swapchain destroyed while acquired", loc)
	_ = retire_swapchain_handle(swapchain, loc)
	swapchain.state = nil
	free(swapchain, device.allocator, loc)
	device.swapchain = nil
}

choose_composite_alpha :: proc "contextless" (supported: vk.CompositeAlphaFlagsKHR) -> vk.CompositeAlphaFlagsKHR {
	choices := [?]vk.CompositeAlphaFlagKHR{
		.OPAQUE,
		.PRE_MULTIPLIED,
		.POST_MULTIPLIED,
		.INHERIT,
	}
	for choice in choices {
		if choice in supported do return {choice}
	}
	return {}
}

from_vk_surface_transform :: proc "contextless" (transform: vk.SurfaceTransformFlagsKHR) -> Surface_Transform {
	if .ROTATE_90  in transform do return .Rotate_90
	if .ROTATE_180 in transform do return .Rotate_180
	if .ROTATE_270 in transform do return .Rotate_270
	return .Identity
}

resolve_surface_extent :: proc "contextless" (
	capabilities: ^vk.SurfaceCapabilitiesKHR,
	fallback_width, fallback_height: u32,
	has_fallback: bool,
) -> (vk.Extent2D, bool) {
	extent := capabilities.currentExtent
	if extent.width == ~u32(0) || extent.height == ~u32(0) {
		if !has_fallback do return extent, false
		if fallback_width == 0 || fallback_height == 0 do return {0, 0}, true
		extent.width = clamp(fallback_width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width)
		extent.height = clamp(fallback_height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height)
	}
	return extent, true
}

swapchain_surface_configuration_changed :: proc(swapchain: ^Swapchain, loc := #caller_location) -> (changed: bool, err: Error) {
	capabilities: vk.SurfaceCapabilitiesKHR
	vk_check(
		vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(swapchain.state.physical_device, swapchain.state.surface, &capabilities),
		"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
		0,
		loc,
	) or_return

	extent, ok := resolve_surface_extent(&capabilities, swapchain.fallback_width, swapchain.fallback_height, swapchain.has_fallback_extent)
	return !ok ||
	       extent.width != swapchain.width ||
	       extent.height != swapchain.height ||
	       capabilities.currentTransform != swapchain.transform ||
	       choose_composite_alpha(capabilities.supportedCompositeAlpha) != swapchain.composite_alpha, nil
}

recreate_swapchain :: proc(swapchain: ^Swapchain, loc := #caller_location) -> Error {
	device := swapchain.state
	assert(!swapchain.acquired && device.acquired_swapchain == nil, "cannot recreate swapchain while an image is acquired", loc)

	supported_vk_modes: [MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	supported_vk_mode_count: u32 = 0
	vk_check(
		vk.GetPhysicalDeviceSurfacePresentModesKHR(device.physical_device, device.surface, &supported_vk_mode_count, nil),
		"vkGetPhysicalDeviceSurfacePresentModesKHR",
		0,
		loc,
	) or_return
	if supported_vk_mode_count == 0 do return unsupported_err(.Present_Mode_Unsupported, "surface exposes no present modes", loc)
	if supported_vk_mode_count > MAX_SURFACE_PRESENT_MODES {
		supported_vk_mode_count = MAX_SURFACE_PRESENT_MODES
	}
	vk_check(
		vk.GetPhysicalDeviceSurfacePresentModesKHR(device.physical_device, device.surface, &supported_vk_mode_count, &supported_vk_modes[0]),
		"vkGetPhysicalDeviceSurfacePresentModesKHR",
		0,
		loc,
	) or_return

	supported_modes: Present_Modes
	present_mode := swapchain.present_mode
	present_mode_supported := false
	for index: u32 = 0; index < supported_vk_mode_count; index += 1 {
		if m, ok := from_vk_present_mode(supported_vk_modes[index]); ok {
			supported_modes += {m}
		}
		if supported_vk_modes[index] == present_mode {
			present_mode_supported = true
		}
	}
	swapchain.supported_present_modes = supported_modes
	if !present_mode_supported do return unsupported_err(.Present_Mode_Unsupported, "requested present mode is not supported by surface", loc)

	capabilities: vk.SurfaceCapabilitiesKHR
	raw_compat_modes: [MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	raw_compat_count: u32 = 0
	if device.swapchain_maintenance {
		present_mode_info := vk.SurfacePresentModeKHR {
			sType       = .SURFACE_PRESENT_MODE_KHR,
			presentMode = present_mode,
		}
		surface_info := vk.PhysicalDeviceSurfaceInfo2KHR {
			sType   = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
			pNext   = &present_mode_info,
			surface = device.surface,
		}
		compat_info := vk.SurfacePresentModeCompatibilityKHR {
			sType = .SURFACE_PRESENT_MODE_COMPATIBILITY_KHR,
		}
		capabilities_info := vk.SurfaceCapabilities2KHR {
			sType = .SURFACE_CAPABILITIES_2_KHR,
			pNext = &compat_info,
		}
		vk_check(
			vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &surface_info, &capabilities_info),
			"vkGetPhysicalDeviceSurfaceCapabilities2KHR",
			0,
			loc,
		) or_return

		raw_compat_count = min(compat_info.presentModeCount, MAX_SURFACE_PRESENT_MODES)
		if raw_compat_count > 0 {
			compat_info.presentModeCount = raw_compat_count
			compat_info.pPresentModes = &raw_compat_modes[0]
			vk_check(
				vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &surface_info, &capabilities_info),
				"vkGetPhysicalDeviceSurfaceCapabilities2KHR",
				0,
				loc,
			) or_return
			raw_compat_count = compat_info.presentModeCount
		}
		capabilities = capabilities_info.surfaceCapabilities
	} else {
		vk_check(
			vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(device.physical_device, device.surface, &capabilities),
			"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
			0,
			loc,
		) or_return
	}

	extent, extent_ok := resolve_surface_extent(&capabilities, swapchain.fallback_width, swapchain.fallback_height, swapchain.has_fallback_extent)
	if !extent_ok do return unsupported_err(.Surface_Configuration, "surface has variable extent without fallback dimensions", loc)
	if .COLOR_ATTACHMENT not_in capabilities.supportedUsageFlags {
		return unsupported_err(.Surface_Configuration, "surface does not support VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT", loc)
	}

	formats: [MAX_SURFACE_FORMATS]vk.SurfaceFormatKHR
	surface_format_count: u32 = 0
	vk_check(
		vk.GetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &surface_format_count, nil),
		"vkGetPhysicalDeviceSurfaceFormatsKHR",
		0,
		loc,
	) or_return
	if surface_format_count == 0 || surface_format_count > MAX_SURFACE_FORMATS {
		return unsupported_err(.Swapchain_Format_Unsupported, "surface format count is invalid or exceeds limit", loc)
	}
	vk_check(
		vk.GetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &surface_format_count, &formats[0]),
		"vkGetPhysicalDeviceSurfaceFormatsKHR",
		0,
		loc,
	) or_return

	requested_format := to_vk_format(swapchain.format)
	format_supported := false
	for index: u32 = 0; index < surface_format_count; index += 1 {
		if (formats[index].format == requested_format || formats[index].format == .UNDEFINED) &&
		   formats[index].colorSpace == swapchain.color_space {
			format_supported = true
			break
		}
	}
	if !format_supported do return unsupported_err(.Swapchain_Format_Unsupported, "requested swapchain format or color space is unsupported", loc)

	if extent.width == 0 || extent.height == 0 {
		swapchain.width = 0
		swapchain.height = 0
		clear(&swapchain.compatible_present_modes)
		swapchain.recreate_required = true
		return nil
	}

	min_image_count := capabilities.minImageCount
	max_image_count := capabilities.maxImageCount
	compatible_modes: [dynamic; MAX_SURFACE_PRESENT_MODES]vk.PresentModeKHR
	append(&compatible_modes, present_mode)
	for index: u32 = 0; index < raw_compat_count; index += 1 {
		cand_vk := raw_compat_modes[index]
		if cand_vk == present_mode do continue
		cand_mode, known := from_vk_present_mode(cand_vk)
		if !known || cand_mode not_in supported_modes do continue
		already_added := false
		for existing in compatible_modes {
			if existing == cand_vk {
				already_added = true
				break
			}
		}
		if already_added do continue

		cand_pm_info := vk.SurfacePresentModeKHR {
			sType       = .SURFACE_PRESENT_MODE_KHR,
			presentMode = cand_vk,
		}
		cand_surface_info := vk.PhysicalDeviceSurfaceInfo2KHR {
			sType   = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
			pNext   = &cand_pm_info,
			surface = device.surface,
		}
		cand_caps_info := vk.SurfaceCapabilities2KHR {
			sType = .SURFACE_CAPABILITIES_2_KHR,
		}
		if vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &cand_surface_info, &cand_caps_info) != .SUCCESS {
			continue
		}
		cand_caps := cand_caps_info.surfaceCapabilities
		combined_min := max(min_image_count, cand_caps.minImageCount)
		combined_max := cand_caps.maxImageCount if max_image_count == 0 else (max_image_count if cand_caps.maxImageCount == 0 else min(max_image_count, cand_caps.maxImageCount))
		if combined_min > MAX_SWAPCHAIN_IMAGES || (combined_max != 0 && combined_min > combined_max) {
			continue
		}
		min_image_count = combined_min
		max_image_count = combined_max
		append(&compatible_modes, cand_vk)
	}

	requested_image_count := device.present_context_count
	if requested_image_count < min_image_count do requested_image_count = min_image_count
	if max_image_count != 0 && requested_image_count > max_image_count {
		requested_image_count = max_image_count
	}
	if requested_image_count == 0 || requested_image_count > MAX_SWAPCHAIN_IMAGES {
		return unsupported_err(.Surface_Configuration, "requested swapchain image count is unsupported", loc)
	}

	composite_alpha := choose_composite_alpha(capabilities.supportedCompositeAlpha)
	if composite_alpha == {} {
		return unsupported_err(.Surface_Configuration, "surface exposes no supported composite alpha mode", loc)
	}

	old_handle := swapchain.handle
	present_modes_info := vk.SwapchainPresentModesCreateInfoKHR {
		sType            = .SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR,
		presentModeCount = u32(len(compatible_modes)),
		pPresentModes    = raw_data(compatible_modes[:]),
	}
	when ODIN_PLATFORM_SUBTARGET == .Android {
		swapchain_sharing_mode := vk.SharingMode.EXCLUSIVE
		swapchain_q_count: u32 = 0
		swapchain_q_indices: [^]u32 = nil
	} else {
		swapchain_sharing_mode := vk.SharingMode.CONCURRENT if len(device.queue_families) > 1 else vk.SharingMode.EXCLUSIVE
		swapchain_q_count      := u32(len(device.queue_families)) if len(device.queue_families) > 1 else 0
		swapchain_q_indices    := raw_data(device.queue_families[:]) if len(device.queue_families) > 1 else nil
	}
	create_info := vk.SwapchainCreateInfoKHR {
		sType                 = .SWAPCHAIN_CREATE_INFO_KHR,
		pNext                 = &present_modes_info if device.swapchain_maintenance else nil,
		surface               = device.surface,
		minImageCount         = requested_image_count,
		imageFormat           = requested_format,
		imageColorSpace       = swapchain.color_space,
		imageExtent           = extent,
		imageArrayLayers      = 1,
		imageUsage            = {.COLOR_ATTACHMENT},
		imageSharingMode      = swapchain_sharing_mode,
		queueFamilyIndexCount = swapchain_q_count,
		pQueueFamilyIndices   = swapchain_q_indices,
		preTransform          = capabilities.currentTransform,
		compositeAlpha        = composite_alpha,
		presentMode           = present_mode,
		clipped               = true,
		oldSwapchain          = old_handle,
	}
	new_handle: vk.SwapchainKHR
	if err := vk_check(vk.CreateSwapchainKHR(device.device, &create_info, nil, &new_handle), "vkCreateSwapchainKHR", 0, loc); err != nil {
		_ = retire_swapchain_handle(swapchain, loc)
		return err
	}

	images: [MAX_SWAPCHAIN_IMAGES]vk.Image
	image_count: u32 = 0
	result := vk.GetSwapchainImagesKHR(device.device, new_handle, &image_count, nil)
	if result != .SUCCESS || image_count == 0 || image_count > MAX_SWAPCHAIN_IMAGES {
		vk.DestroySwapchainKHR(device.device, new_handle, nil)
		_ = retire_swapchain_handle(swapchain, loc)
		if result != .SUCCESS do return vk_check(result, "vkGetSwapchainImagesKHR", 0, loc)
		return unsupported_err(.Surface_Configuration, "swapchain image count is invalid or exceeds limit", loc)
	}
	result = vk.GetSwapchainImagesKHR(device.device, new_handle, &image_count, &images[0])
	if result != .SUCCESS {
		vk.DestroySwapchainKHR(device.device, new_handle, nil)
		_ = retire_swapchain_handle(swapchain, loc)
		return vk_check(result, "vkGetSwapchainImagesKHR", 0, loc)
	}

	views: [MAX_SWAPCHAIN_IMAGES]vk.ImageView
	for index: u32 = 0; index < image_count; index += 1 {
		view_info := vk.ImageViewCreateInfo {
			sType    = .IMAGE_VIEW_CREATE_INFO,
			image    = images[index],
			viewType = .D2,
			format   = requested_format,
			subresourceRange = {
				aspectMask = {.COLOR},
				levelCount = 1,
				layerCount = 1,
			},
		}
		result = vk.CreateImageView(device.device, &view_info, nil, &views[index])
		if result != .SUCCESS {
			for created: u32 = 0; created < index; created += 1 {
				vk.DestroyImageView(device.device, views[created], nil)
			}
			vk.DestroySwapchainKHR(device.device, new_handle, nil)
			_ = retire_swapchain_handle(swapchain, loc)
			return vk_check(result, "vkCreateImageView (swapchain)", 0, loc)
		}
	}

	rendered: [MAX_SWAPCHAIN_IMAGES]vk.Semaphore
	if !device.swapchain_maintenance {
		semaphore_info := vk.SemaphoreCreateInfo {
			sType = .SEMAPHORE_CREATE_INFO,
		}
		for index: u32 = 0; index < image_count; index += 1 {
			result = vk.CreateSemaphore(device.device, &semaphore_info, nil, &rendered[index])
			if result != .SUCCESS {
				for created: u32 = 0; created < index; created += 1 {
					vk.DestroySemaphore(device.device, rendered[created], nil)
				}
				for image_i: u32 = 0; image_i < image_count; image_i += 1 {
					vk.DestroyImageView(device.device, views[image_i], nil)
				}
				vk.DestroySwapchainKHR(device.device, new_handle, nil)
				_ = retire_swapchain_handle(swapchain, loc)
				return vk_check(result, "vkCreateSemaphore (swapchain image)", 0, loc)
			}
		}
	}

	if err := retire_swapchain_handle(swapchain, loc); err != nil {
		for index: u32 = 0; index < image_count; index += 1 {
			if rendered[index] != 0 do vk.DestroySemaphore(device.device, rendered[index], nil)
			vk.DestroyImageView(device.device, views[index], nil)
		}
		vk.DestroySwapchainKHR(device.device, new_handle, nil)
		return err
	}
	swapchain.handle = new_handle
	swapchain.image_count = image_count
	swapchain.width = extent.width
	swapchain.height = extent.height
	swapchain.transform = capabilities.currentTransform
	swapchain.composite_alpha = composite_alpha
	swapchain.compatible_present_modes = compatible_modes
	swapchain.recreate_required = false
	for index: u32 = 0; index < image_count; index += 1 {
		swapchain.images[index] = images[index]
		swapchain.rendered[index] = rendered[index]
		swapchain.render_views[index] = {
			state          = device,
			view           = views[index],
			width          = extent.width,
			height         = extent.height,
			swapchain_view = true,
		}
	}
	return nil
}

// -----------------------------------------------------------------------------
// Texture Preparation, Shader Module & Command Recording Helpers
// -----------------------------------------------------------------------------

prepare_texture :: proc(device: ^Device, desc: Texture_Desc, output: ^Prepared_Texture) {
	output^ = {}
	output.format_list.sType = .IMAGE_FORMAT_LIST_CREATE_INFO
	output.image_info.sType = .IMAGE_CREATE_INFO

	desc_usage := desc.usage if desc.usage != {} else {.Sampled}
	desc_format := desc.format if desc.format != .Undefined else .Rgba8_Unorm

	usage: vk.ImageUsageFlags
	if .Sampled in desc_usage                  do usage += {.SAMPLED}
	if .Storage in desc_usage                  do usage += {.STORAGE}
	if .Color_Attachment in desc_usage         do usage += {.COLOR_ATTACHMENT}
	if .Depth_Stencil_Attachment in desc_usage do usage += {.DEPTH_STENCIL_ATTACHMENT}
	if .Transfer_Source in desc_usage          do usage += {.TRANSFER_SRC}
	if .Transfer_Destination in desc_usage     do usage += {.TRANSFER_DST}

	image_type := to_vk_image_type(desc.type)
	format := to_vk_format(desc_format)
	sampled_features := required_format_features({.Sampled})
	storage_features := required_format_features({.Storage})
	color_features   := required_format_features({.Color_Attachment})
	append(&output.view_formats, format)
	if desc.mutable_format || desc.srgb_views {
		for view_format in Format {
			if view_format == .Undefined || view_format == desc_format || !compatible_view_formats(desc_format, view_format) {
				continue
			}
			if !desc.mutable_format && view_format != srgb_view_pair(desc_format) {
				continue
			}
			view_features := device.format_features[view_format]
			sampled := (.Sampled in desc_usage) && (view_features & sampled_features) == sampled_features
			storage := (.Storage in desc_usage) && (view_features & storage_features) == storage_features
			color   := (.Color_Attachment in desc_usage) && (view_features & color_features) == color_features
			if !sampled && !storage && !color do continue
			append(&output.view_formats, to_vk_format(view_format))
		}
	}

	image_flags: vk.ImageCreateFlags
	if desc.type == .Cube || desc.type == .Cube_Array do image_flags += {.CUBE_COMPATIBLE}
	if len(output.view_formats) > 1 do image_flags += {.MUTABLE_FORMAT}

	extent_x := desc.extent.x if desc.extent.x != 0 else 1
	extent_y := desc.extent.y if desc.extent.y != 0 else 1
	extent_z := desc.extent.z if desc.extent.z != 0 else 1
	mip_levels := desc.mip_levels if desc.mip_levels != 0 else 1
	layer_count := desc.layer_count if desc.layer_count != 0 else 1

	output.format_list.viewFormatCount = u32(len(output.view_formats))
	output.format_list.pViewFormats = raw_data(output.view_formats[:])
	output.image_info = {
		sType                 = .IMAGE_CREATE_INFO,
		pNext                 = &output.format_list if len(output.view_formats) > 1 else nil,
		flags                 = image_flags,
		imageType             = image_type,
		format                = format,
		extent                = {width = extent_x, height = extent_y, depth = extent_z},
		mipLevels             = mip_levels,
		arrayLayers           = layer_count,
		samples               = {._1},
		tiling                = .OPTIMAL,
		usage                 = usage,
		sharingMode           = .CONCURRENT if len(device.queue_families) > 1 else .EXCLUSIVE,
		queueFamilyIndexCount = u32(len(device.queue_families)) if len(device.queue_families) > 1 else 0,
		pQueueFamilyIndices   = raw_data(device.queue_families[:]) if len(device.queue_families) > 1 else nil,
		initialLayout         = .UNDEFINED,
	}
}

assert_spirv :: proc(code: []byte, loc := #caller_location) {
	assert(
		len(code) >= 5 * size_of(u32) &&
		len(code) % size_of(u32) == 0 &&
		uintptr(raw_data(code)) % align_of(u32) == 0,
		"PSO stages require aligned SPIR-V binaries",
		loc,
	)
	magic := (^u32)(raw_data(code))^
	assert(magic == SPIRV_MAGIC, "PSO stage does not contain SPIR-V", loc)
}

unpack_shader_package :: proc(data: []byte) -> (heap_spv: []byte, buffer_spv: []byte, is_package: bool, valid: bool) {
	HEADER_SIZE :: 4 * size_of(u32)
	if len(data) < HEADER_SIZE || uintptr(raw_data(data)) % align_of(u32) != 0 {
		return nil, nil, false, false
	}
	header := ([^]u32)(raw_data(data))
	if header[0] != SHADER_PACKAGE_MAGIC {
		return nil, nil, false, false
	}
	version     := header[1]
	heap_size   := int(header[2])
	buffer_size := int(header[3])
	if version != SHADER_PACKAGE_VERSION {
		return nil, nil, true, false
	}
	if (heap_size != 0 && heap_size < 20) || (buffer_size != 0 && buffer_size < 20) ||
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

spirv_uses_descriptor_heap :: proc(code: []byte) -> bool {
	SPV_OP_EXTENSION :: u16(10)
	SPV_OP_FUNCTION  :: u16(54)
	if len(code) < 5 * size_of(u32) || (len(code) % size_of(u32)) != 0 || uintptr(raw_data(code)) % align_of(u32) != 0 {
		return false
	}
	words := ([^]u32)(raw_data(code))[:len(code) / size_of(u32)]
	if words[0] != SPIRV_MAGIC do return false
	for pos := 5; pos < len(words); {
		w0 := words[pos]
		wc := int(w0 >> 16)
		op := u16(w0 & 0xFFFF)
		if wc == 0 || pos + wc > len(words) || op == SPV_OP_FUNCTION do break
		if op == SPV_OP_EXTENSION && wc > 1 {
			name_bytes := ([^]byte)(&words[pos + 1])[:(wc - 1) * size_of(u32)]
			name := string(cstring(raw_data(name_bytes)))
			if name == "SPV_EXT_descriptor_heap" do return true
		}
		pos += wc
	}
	return false
}

resolve_shader_code :: proc(device: ^Device, code: []byte, loc := #caller_location) -> (spv: []byte, err: Error) {
	if len(code) == 0 {
		return nil, unsupported_err(.Feature_Unsupported, "shader stage bytecode is empty", loc)
	}
	if uintptr(raw_data(code)) % align_of(u32) != 0 || len(code) < 4 {
		return nil, unsupported_err(.Feature_Unsupported, "shader stage bytecode must be 4-byte aligned", loc)
	}
	heap_spv, buffer_spv, is_package, valid := unpack_shader_package(code)
	if is_package {
		if !valid {
			return nil, unsupported_err(.Feature_Unsupported, "invalid wvk shader package; recompile with tools/compile_shader.py", loc)
		}
		selected := heap_spv if device.descriptor_heap else buffer_spv
		if len(selected) == 0 {
			detail := "shader package lacks VK_EXT_descriptor_heap bytecode; recompile with tools/compile_shader.py" if device.descriptor_heap else "shader package lacks VK_EXT_descriptor_buffer fallback bytecode; recompile with tools/compile_shader.py"
			return nil, unsupported_err(.Feature_Unsupported, detail, loc)
		}
		assert_spirv(selected, loc)
		return selected, nil
	}
	magic := (^u32)(raw_data(code))^
	if magic != SPIRV_MAGIC {
		return nil, unsupported_err(.Feature_Unsupported, "shader stage is neither raw SPIR-V nor a wvk shader package", loc)
	}
	if !device.descriptor_heap && spirv_uses_descriptor_heap(code) {
		return nil, unsupported_err(.Feature_Unsupported, "raw descriptor-heap SPIR-V cannot run on VK_EXT_descriptor_buffer fallback; recompile with tools/compile_shader.py", loc)
	}
	assert_spirv(code, loc)
	return code, nil
}

create_shader_module :: proc(device: ^Device, code: []byte, loc := #caller_location) -> (module: vk.ShaderModule, err: Error) {
	module_info := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(code),
		pCode    = (^u32)(raw_data(code)),
	}
	vk_check(vk.CreateShaderModule(device.device, &module_info, nil, &module), "vkCreateShaderModule", 0, loc) or_return
	return module, nil
}

make_texture_copy_region :: proc(
	texture: ^Texture,
	copy_desc: Texture_Copy_Desc,
	memory: Gpu_Ptr,
	loc := #caller_location,
) -> vk.DeviceMemoryImageCopyKHR {
	mip_width  := max(texture.width >> copy_desc.mip_level, 1)
	mip_height := max(texture.height >> copy_desc.mip_level, 1)
	mip_depth  := max(texture.depth >> copy_desc.mip_level, 1)

	width := (mip_width - copy_desc.offset.x) if copy_desc.extent.x == 0 else copy_desc.extent.x
	format_info := get_texture_format_info(texture.format)
	row_pitch := (divide_up(u64(width), u64(format_info.block_extent.x), loc) * u64(format_info.bytes_per_block)) if copy_desc.row_pitch_bytes == 0 else copy_desc.row_pitch_bytes
	assert(copy_desc.slice_pitch_bytes == 0 || row_pitch != 0, "slice pitch conversion requires a non-zero row pitch", loc)

	return {
		sType = .DEVICE_MEMORY_IMAGE_COPY_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(memory.ptr)),
			size    = vk.DeviceSize(memory.size),
		},
		addressFlags       = ADDRESS_FLAGS,
		addressRowLength   = u32(copy_desc.row_pitch_bytes / u64(format_info.bytes_per_block) * u64(format_info.block_extent.x)),
		addressImageHeight = 0 if copy_desc.slice_pitch_bytes == 0 else u32(copy_desc.slice_pitch_bytes / row_pitch * u64(format_info.block_extent.y)),
		imageSubresource = {
			aspectMask     = image_aspects(texture.format),
			mipLevel       = copy_desc.mip_level,
			baseArrayLayer = copy_desc.base_slice,
			layerCount     = (texture.layer_count - copy_desc.base_slice) if copy_desc.slice_count == 0 else copy_desc.slice_count,
		},
		imageLayout = .GENERAL,
		imageOffset = {
			x = i32(copy_desc.offset.x),
			y = i32(copy_desc.offset.y),
			z = i32(copy_desc.offset.z),
		},
		imageExtent = {
			width  = width,
			height = (mip_height - copy_desc.offset.y) if copy_desc.extent.y == 0 else copy_desc.extent.y,
			depth  = (mip_depth - copy_desc.offset.z) if copy_desc.extent.z == 0 else copy_desc.extent.z,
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

bind_indices :: proc(commands: ^Command_Buffer, indices: Gpu_Ptr, type: Index_Type, loc := #caller_location) {
	if commands.state.buffer_map != nil {
		buffer, offset := buffer_map_resolve(commands.state.buffer_map, indices, loc)
		vk.CmdBindIndexBuffer(commands.command_buffer, buffer, vk.DeviceSize(offset), vk.IndexType(type))
		return
	}
	info := vk.BindIndexBuffer3InfoKHR {
		sType = .BIND_INDEX_BUFFER_3_INFO_KHR,
		addressRange = {
			address = vk.DeviceAddress(uintptr(indices.ptr)),
			size    = vk.DeviceSize(indices.size),
		},
		addressFlags = ADDRESS_FLAGS,
		indexType    = vk.IndexType(type),
	}
	vk.CmdBindIndexBuffer3KHR(commands.command_buffer, &info)
}

emit_root_pointer :: proc(commands: ^Command_Buffer, root: Gpu_Ptr, loc := #caller_location) {
	flush_barriers(commands, loc)
	if root.ptr == nil do return
	address := u64(uintptr(root.ptr))
	assert((address & 15) == 0, "root GPU address must be 16-byte aligned", loc)
	if commands.state.descriptor_heap {
		info := vk.PushDataInfoEXT {
			sType = .PUSH_DATA_INFO_EXT,
			data = {
				address = &address,
				size    = size_of(address),
			},
		}
		vk.CmdPushDataEXT(commands.command_buffer, &info)
		return
	}
	vk.CmdPushConstants(
		commands.command_buffer,
		commands.state.pipeline_layout,
		WVK_SHADER_STAGES,
		0,
		size_of(u64),
		&address,
	)
}

bind_descriptor_buffers :: proc(commands: ^Command_Buffer) {
	device := commands.state
	bindings: [2]vk.DescriptorBufferBindingInfoEXT
	binding_count: u32 = 0
	if commands.bound_texture_heap != nil {
		bindings[binding_count] = {
			sType   = .DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
			address = vk.DeviceAddress(uintptr(commands.bound_texture_heap.storage.range.ptr)),
			usage   = {.RESOURCE_DESCRIPTOR_BUFFER_EXT},
		}
		binding_count += 1
	}
	sampler_binding := binding_count
	if commands.bound_sampler_heap != nil {
		bindings[binding_count] = {
			sType   = .DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
			address = vk.DeviceAddress(uintptr(commands.bound_sampler_heap.storage.range.ptr)),
			usage   = {.SAMPLER_DESCRIPTOR_BUFFER_EXT},
		}
		binding_count += 1
	}
	if binding_count == 0 do return
	vk.CmdBindDescriptorBuffersEXT(commands.command_buffer, binding_count, &bindings[0])
	for point in ([2]vk.PipelineBindPoint{.GRAPHICS, .COMPUTE}) {
		required_flag := vk.QueueFlag.GRAPHICS if point == .GRAPHICS else vk.QueueFlag.COMPUTE
		if required_flag not_in commands.queue_flags do continue
		if commands.bound_texture_heap != nil {
			indices := [2]u32{0, 0}
			offsets := [2]vk.DeviceSize{0, commands.bound_texture_heap.storage_offset}
			vk.CmdSetDescriptorBufferOffsetsEXT(commands.command_buffer, point, device.pipeline_layout, 0, 2, &indices[0], &offsets[0])
		}
		if commands.bound_sampler_heap != nil {
			offset: vk.DeviceSize = 0
			vk.CmdSetDescriptorBufferOffsetsEXT(commands.command_buffer, point, device.pipeline_layout, 2, 1, &sampler_binding, &offset)
		}
	}
}

device_queue :: proc "contextless" (d: ^Device, q: Queue) -> ^Physical_Queue {
	return &d.queues[d.queue_slots[q]]
}

submit_commands :: proc(
	device: ^Device,
	desc: Submit_Desc,
	queue_role: Queue,
	wait_semaphore: vk.Semaphore,
	signal_semaphore: vk.Semaphore,
	fence: vk.Fence = 0,
	loc := #caller_location,
) -> Error {
	q := device_queue(device, queue_role)
	completion := desc.completion.semaphore
	assert(completion != nil, "submit requires a non-nil completion timeline semaphore", loc)

	sync.mutex_lock(&q.mutex)
	defer sync.mutex_unlock(&q.mutex)

	command_count := len(desc.commands)
	for cmd in desc.commands {
		assert(cmd != nil, "submit received a nil command buffer", loc)
		when ODIN_DEBUG {
			assert(cmd.family_index == q.family_index, "command buffer queue family does not match target Queue", loc)
		}
		if cmd.has_epilogue do command_count += 1
	}
	resize(&q.command_submit_infos, command_count, loc) or_return
	for index := 0; index < len(desc.commands); index += 1 {
		commands := desc.commands[index]
		q.command_submit_infos[index] = {
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = commands.command_buffer,
			deviceMask    = 1,
		}
	}
	epilogue_index := len(desc.commands)
	for index := 0; index < len(desc.commands); index += 1 {
		commands := desc.commands[index]
		if commands.has_epilogue {
			q.command_submit_infos[epilogue_index] = {
				sType         = .COMMAND_BUFFER_SUBMIT_INFO,
				commandBuffer = commands.epilogue,
				deviceMask    = 1,
			}
			epilogue_index += 1
		}
	}
	wait_count := len(desc.waits) + (1 if wait_semaphore != 0 else 0)
	resize(&q.wait_submit_infos, wait_count, loc) or_return
	for index := 0; index < len(desc.waits); index += 1 {
		point := desc.waits[index]
		assert(point.semaphore != nil, "submit wait timeline semaphore must not be nil", loc)
		q.wait_submit_infos[index] = {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = point.semaphore.semaphore,
			value     = point.value,
			stageMask = {.ALL_COMMANDS},
		}
	}
	if wait_semaphore != 0 {
		q.wait_submit_infos[len(desc.waits)] = {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = wait_semaphore,
			stageMask = {.COLOR_ATTACHMENT_OUTPUT},
		}
	}
	signal_infos: [dynamic; 3]vk.SemaphoreSubmitInfo
	append(&signal_infos, vk.SemaphoreSubmitInfo{
		sType     = .SEMAPHORE_SUBMIT_INFO,
		semaphore = completion.semaphore,
		value     = desc.completion.value,
		stageMask = {.ALL_COMMANDS},
	})
	if signal_semaphore != 0 {
		retirement_value := device_next_presentation_retirement(device, loc) or_return
		append(&signal_infos, vk.SemaphoreSubmitInfo{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = signal_semaphore,
			stageMask = {.ALL_COMMANDS},
		})
		append(&signal_infos, vk.SemaphoreSubmitInfo{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = device.presentation_retirement,
			value     = retirement_value,
			stageMask = {.ALL_COMMANDS},
		})
	}
	submit_info := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = u32(wait_count),
		pWaitSemaphoreInfos      = raw_data(q.wait_submit_infos) if wait_count > 0 else nil,
		commandBufferInfoCount   = u32(command_count),
		pCommandBufferInfos      = raw_data(q.command_submit_infos) if command_count > 0 else nil,
		signalSemaphoreInfoCount = u32(len(signal_infos)),
		pSignalSemaphoreInfos    = raw_data(signal_infos[:]),
	}
	vk_check(vk.QueueSubmit2(q.queue, 1, &submit_info, fence), "vkQueueSubmit2", 0, loc) or_return
	for cmd in desc.commands {
		cmd.submitted = true
	}
	return nil
}
