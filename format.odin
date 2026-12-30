package wvk

import vk "vendor:vulkan"

// -----------------------------------------------------------------------------
// Pixel & Block-Compressed Texture Formats (Single Source of Truth)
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

@(private)
Texture_Compression :: enum u8 {
	None,
	Etc2,
	Astc,
	Bc,
}

@(private)
Format_Meta :: struct {
	vk_format:       vk.Format,
	srgb_pair:       Format,
	block_extent:    [2]u32,
	bytes_per_block: u32,
	compression:     Texture_Compression,
	depth:           bool,
	stencil:         bool,
}

@(private, rodata)
FORMAT_TABLE := [Format]Format_Meta{
	.Undefined         = {.UNDEFINED,                .Undefined,      {0, 0}, 0,  .None, false, false},
	.R8_Srgb           = {.R8_SRGB,                  .R8_Unorm,       {1, 1}, 1,  .None, false, false},
	.Rg8_Srgb          = {.R8G8_SRGB,                .Rg8_Unorm,      {1, 1}, 2,  .None, false, false},
	.Rgba8_Srgb        = {.R8G8B8A8_SRGB,            .Rgba8_Unorm,    {1, 1}, 4,  .None, false, false},
	.Bgra8_Srgb        = {.B8G8R8A8_SRGB,            .Bgra8_Unorm,    {1, 1}, 4,  .None, false, false},
	.Rgba4_Unorm       = {.R4G4B4A4_UNORM_PACK16,    .Undefined,      {1, 1}, 2,  .None, false, false},
	.R5g5b5a1_Unorm    = {.R5G5B5A1_UNORM_PACK16,    .Undefined,      {1, 1}, 2,  .None, false, false},
	.R5g6b5_Unorm      = {.R5G6B5_UNORM_PACK16,      .Undefined,      {1, 1}, 2,  .None, false, false},
	.R8_Unorm          = {.R8_UNORM,                 .R8_Srgb,        {1, 1}, 1,  .None, false, false},
	.Rg8_Unorm         = {.R8G8_UNORM,               .Rg8_Srgb,       {1, 1}, 2,  .None, false, false},
	.Rgba8_Unorm       = {.R8G8B8A8_UNORM,           .Rgba8_Srgb,     {1, 1}, 4,  .None, false, false},
	.Bgra8_Unorm       = {.B8G8R8A8_UNORM,           .Bgra8_Srgb,     {1, 1}, 4,  .None, false, false},
	.R16_Unorm         = {.R16_UNORM,                .Undefined,      {1, 1}, 2,  .None, false, false},
	.Rg16_Unorm        = {.R16G16_UNORM,             .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rgba16_Unorm      = {.R16G16B16A16_UNORM,       .Undefined,      {1, 1}, 8,  .None, false, false},
	.R8_Uint           = {.R8_UINT,                  .Undefined,      {1, 1}, 1,  .None, false, false},
	.Rg8_Uint          = {.R8G8_UINT,                .Undefined,      {1, 1}, 2,  .None, false, false},
	.Rgba8_Uint        = {.R8G8B8A8_UINT,            .Undefined,      {1, 1}, 4,  .None, false, false},
	.Bgra8_Uint        = {.B8G8R8A8_UINT,            .Undefined,      {1, 1}, 4,  .None, false, false},
	.R16_Uint          = {.R16_UINT,                 .Undefined,      {1, 1}, 2,  .None, false, false},
	.Rg16_Uint         = {.R16G16_UINT,              .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rgba16_Uint       = {.R16G16B16A16_UINT,        .Undefined,      {1, 1}, 8,  .None, false, false},
	.R32_Uint          = {.R32_UINT,                 .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rg32_Uint         = {.R32G32_UINT,              .Undefined,      {1, 1}, 8,  .None, false, false},
	.Rgba32_Uint       = {.R32G32B32A32_UINT,        .Undefined,      {1, 1}, 16, .None, false, false},
	.R16_Float         = {.R16_SFLOAT,               .Undefined,      {1, 1}, 2,  .None, false, false},
	.Rg16_Float        = {.R16G16_SFLOAT,            .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rgba16_Float      = {.R16G16B16A16_SFLOAT,      .Undefined,      {1, 1}, 8,  .None, false, false},
	.R32_Float         = {.R32_SFLOAT,               .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rg32_Float        = {.R32G32_SFLOAT,            .Undefined,      {1, 1}, 8,  .None, false, false},
	.Rgba32_Float      = {.R32G32B32A32_SFLOAT,      .Undefined,      {1, 1}, 16, .None, false, false},
	.Rgb10a2_Unorm     = {.A2B10G10R10_UNORM_PACK32, .Undefined,      {1, 1}, 4,  .None, false, false},
	.Rg11b10_Float     = {.B10G11R11_UFLOAT_PACK32,  .Undefined,      {1, 1}, 4,  .None, false, false},
	.D16_Unorm         = {.D16_UNORM,                .Undefined,      {1, 1}, 2,  .None, true,  false},
	.D24_Unorm_S8_Uint = {.D24_UNORM_S8_UINT,        .Undefined,      {1, 1}, 4,  .None, true,  true},
	.D32_Float         = {.D32_SFLOAT,               .Undefined,      {1, 1}, 4,  .None, true,  false},
	.S8_Uint           = {.S8_UINT,                  .Undefined,      {1, 1}, 1,  .None, false, true},
	.D32_Float_S8_Uint = {.D32_SFLOAT_S8_UINT,       .Undefined,      {1, 1}, 8,  .None, true,  true},
	.Eac_Rg            = {.EAC_R11G11_UNORM_BLOCK,   .Undefined,      {4, 4}, 16, .Etc2, false, false},
	.Astc_4x4_Srgb     = {.ASTC_4x4_SRGB_BLOCK,      .Astc_4x4_Unorm, {4, 4}, 16, .Astc, false, false},
	.Astc_4x4_Unorm    = {.ASTC_4x4_UNORM_BLOCK,     .Astc_4x4_Srgb,  {4, 4}, 16, .Astc, false, false},
	.Bc3_Srgb          = {.BC3_SRGB_BLOCK,           .Bc3_Unorm,      {4, 4}, 16, .Bc,   false, false},
	.Bc3_Unorm         = {.BC3_UNORM_BLOCK,          .Bc3_Srgb,       {4, 4}, 16, .Bc,   false, false},
	.Bc5_Rg            = {.BC5_UNORM_BLOCK,          .Undefined,      {4, 4}, 16, .Bc,   false, false},
	.Bc6h_Ufloat       = {.BC6H_UFLOAT_BLOCK,        .Undefined,      {4, 4}, 16, .Bc,   false, false},
	.Bc6h_Sfloat       = {.BC6H_SFLOAT_BLOCK,        .Undefined,      {4, 4}, 16, .Bc,   false, false},
	.Bc7_Srgb          = {.BC7_SRGB_BLOCK,           .Bc7_Unorm,      {4, 4}, 16, .Bc,   false, false},
	.Bc7_Unorm         = {.BC7_UNORM_BLOCK,          .Bc7_Srgb,       {4, 4}, 16, .Bc,   false, false},
}

/*
Returns block dimensions, bytes per block, and depth/stencil aspect flags for `format`.

Uncompressed formats have `block_extent = {1, 1}` and `bytes_per_block` equal to the pixel size.
Block-compressed formats (`Eac_Rg`, `Astc_4x4_*`, `Bc*`) have `block_extent = {4, 4}` and
`bytes_per_block = 16`. Returns `{}` for `.Undefined`.
*/
get_texture_format_info :: proc "contextless" (format: Format) -> Texture_Format_Info {
	m := FORMAT_TABLE[format]
	return {m.block_extent, m.bytes_per_block, m.depth, m.stencil}
}
