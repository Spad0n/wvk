#pragma once

// wvk Vulkan 1.3+ bindless HLSL 2021 helper header (DXC-first, Buffer Device Address, dual descriptor backend).
//
// Compile dual-backend shader packages ("WVKS") with tools/compile_shader.py:
//   python3 tools/compile_shader.py my_shader.hlsl -T vs_6_6 -E vertexMain   -o my_vs.spv
//   python3 tools/compile_shader.py my_shader.hlsl -T ps_6_6 -E fragmentMain -o my_fs.spv
//   python3 tools/compile_shader.py my_shader.hlsl -T cs_6_6 -E main         -o my_cs.spv
//
// Pure BDA shaders (that do not access textures or samplers) can also be compiled directly to raw SPIR-V:
//   dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main my_shader.hlsl -Fo my_cs.spv
//
// Resource layout expected by `wvk`:
//   - Push data / push constant (8 bytes, offset 0): 64-bit GPU device address (`GpuPtr`) pointing to the root struct
//   - Buffers: direct 64-bit Buffer Device Address via `vk::BufferPointer<T>` (no buffer descriptor set,
//     no `OpTypeForwardPointer`, no pointer `ArrayStride`, canonical `OpConvertUToPtr`, exact scalar alignment)
//   - Native (`-DWVK_DESCRIPTOR_HEAP -fspv-use-descriptor-heap -fspv-use-unknown-image-format`):
//       * `ResourceDescriptorHeap[index]` (`Texture*` / `RWTexture*`, unified `Texture_Descriptor_Heap`)
//       * `SamplerDescriptorHeap[index]`  (`SamplerState` / `SamplerComparisonState`, `Sampler_Descriptor_Heap`)
//       * Note: writing `RWTexture*` requires `Device_Caps.storage_write_without_format` (guaranteed in native mode);
//         reading `RWTexture*` directly requires `Device_Caps.storage_read_without_format` (otherwise sample/Load via `.Sampled`).
//   - Fallback (`-DWVK_DESCRIPTOR_BUFFER`, `VK_EXT_descriptor_buffer`):
//       * Set 0, Binding 0: SAMPLED_IMAGE[] (`Texture*`, `Texture_Descriptor_Heap`)
//       * Set 1, Binding 0: STORAGE_IMAGE[] (`RWTexture*`, `Texture_Descriptor_Heap`)
//       * Set 2, Binding 0: SAMPLER[]       (`SamplerState` / `SamplerComparisonState`, `Sampler_Descriptor_Heap`)
//
// Uniform vs Non-Uniform indexing:
//   - Buffer accesses via `GpuPtr` (BDA) never require `NonUniformResourceIndex` even across divergent threads.
//   - Default `gpu_texture_*` / `gpu_rw_texture_*` / `gpu_sampler*` assume dynamically uniform descriptor
//     indices across a wave/subgroup (zero waterfall overhead).
//   - Whenever a texture or sampler index can diverge across threads in the same wave (e.g. multi-material MDI,
//     deferred shading), use the explicit `*_nonuniform` helpers, which apply `NonUniformResourceIndex(...)`
//     directly inside `[]`.

typedef uint64_t GpuPtr;
static const GpuPtr GPU_NULL = 0ULL;

struct _WvkRootPush
{
    GpuPtr address;
};

[[vk::push_constant]] _WvkRootPush _wvk_root_ptr;

// -----------------------------------------------------------------------------
// Root & Buffer Device Address Helpers (Scalar Layout via vk::BufferPointer<T>)
// -----------------------------------------------------------------------------

// Returns a typed `vk::BufferPointer<T>` at `addr + index * sizeof(T)` (supports `.Get()` for loads,
// stores, field access, and `Interlocked*` atomics).
template<typename T>
vk::BufferPointer<T> gpu_ptr(GpuPtr addr, uint index = 0)
{
    return vk::BufferPointer<T>(addr + uint64_t(index) * uint64_t(sizeof(T)));
}

// Loads the root argument struct pushed at offset 0 of the push-constant / push-data block.
template<typename T>
T gpu_root()
{
    return vk::BufferPointer<T>(_wvk_root_ptr.address).Get();
}

template<typename T>
T gpu_load(GpuPtr addr, uint index = 0)
{
    return vk::BufferPointer<T>(addr + uint64_t(index) * uint64_t(sizeof(T))).Get();
}

template<typename T>
void gpu_store(GpuPtr addr, uint index, T value)
{
    vk::BufferPointer<T>(addr + uint64_t(index) * uint64_t(sizeof(T))).Get() = value;
}

template<typename T>
GpuPtr gpu_ptr_offset(GpuPtr addr, uint index)
{
    return addr + uint64_t(index) * uint64_t(sizeof(T));
}

GpuPtr gpu_ptr_add_bytes(GpuPtr addr, uint byte_delta)
{
    return addr + uint64_t(byte_delta);
}

#ifdef WVK_DESCRIPTOR_HEAP

// -----------------------------------------------------------------------------
// Native VK_EXT_descriptor_heap Helpers (Uniform by Default)
// -----------------------------------------------------------------------------

Texture1D<float4>        gpu_texture_1d(uint index)         { return ResourceDescriptorHeap[index]; }
Texture2D<float4>        gpu_texture_2d(uint index)         { return ResourceDescriptorHeap[index]; }
Texture2D<uint4>         gpu_texture_2d_u4(uint index)      { return ResourceDescriptorHeap[index]; }
Texture2D<int4>          gpu_texture_2d_i4(uint index)      { return ResourceDescriptorHeap[index]; }
Texture2D<float>         gpu_texture_2d_f(uint index)       { return ResourceDescriptorHeap[index]; }
Texture3D<float4>        gpu_texture_3d(uint index)         { return ResourceDescriptorHeap[index]; }
Texture3D<uint4>         gpu_texture_3d_u4(uint index)      { return ResourceDescriptorHeap[index]; }
TextureCube<float4>      gpu_texture_cube(uint index)       { return ResourceDescriptorHeap[index]; }
Texture2DArray<float4>   gpu_texture_2d_array(uint index)   { return ResourceDescriptorHeap[index]; }
TextureCubeArray<float4> gpu_texture_cube_array(uint index) { return ResourceDescriptorHeap[index]; }

RWTexture2D<float4>      gpu_rw_texture_2d_rgba8(uint index)         { return ResourceDescriptorHeap[index]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba16f(uint index)       { return ResourceDescriptorHeap[index]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba32f(uint index)       { return ResourceDescriptorHeap[index]; }
RWTexture2D<uint4>       gpu_rw_texture_2d_rgba32ui(uint index)      { return ResourceDescriptorHeap[index]; }
RWTexture2D<int4>        gpu_rw_texture_2d_rgba32i(uint index)       { return ResourceDescriptorHeap[index]; }
RWTexture2D<float>       gpu_rw_texture_2d_r32f(uint index)          { return ResourceDescriptorHeap[index]; }
RWTexture2D<uint>        gpu_rw_texture_2d_r32ui(uint index)         { return ResourceDescriptorHeap[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba8(uint index)         { return ResourceDescriptorHeap[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba16f(uint index)       { return ResourceDescriptorHeap[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba32f(uint index)       { return ResourceDescriptorHeap[index]; }
RWTexture2DArray<float4> gpu_rw_texture_2d_array_rgba16f(uint index) { return ResourceDescriptorHeap[index]; }

SamplerState           gpu_sampler(uint index)     { return SamplerDescriptorHeap[index]; }
SamplerComparisonState gpu_sampler_cmp(uint index) { return SamplerDescriptorHeap[index]; }

// -----------------------------------------------------------------------------
// Native VK_EXT_descriptor_heap Explicit Non-Uniform Helpers
// -----------------------------------------------------------------------------

Texture1D<float4>        gpu_texture_1d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture2D<float4>        gpu_texture_2d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture2D<uint4>         gpu_texture_2d_u4_nonuniform(uint index)      { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture2D<int4>          gpu_texture_2d_i4_nonuniform(uint index)      { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture2D<float>         gpu_texture_2d_f_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture3D<float4>        gpu_texture_3d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture3D<uint4>         gpu_texture_3d_u4_nonuniform(uint index)      { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
TextureCube<float4>      gpu_texture_cube_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
Texture2DArray<float4>   gpu_texture_2d_array_nonuniform(uint index)   { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
TextureCubeArray<float4> gpu_texture_cube_array_nonuniform(uint index) { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }

RWTexture2D<float4>      gpu_rw_texture_2d_rgba8_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba16f_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba32f_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<uint4>       gpu_rw_texture_2d_rgba32ui_nonuniform(uint index)      { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<int4>        gpu_rw_texture_2d_rgba32i_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<float>       gpu_rw_texture_2d_r32f_nonuniform(uint index)          { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2D<uint>        gpu_rw_texture_2d_r32ui_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba8_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba16f_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba32f_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
RWTexture2DArray<float4> gpu_rw_texture_2d_array_rgba16f_nonuniform(uint index) { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }

SamplerState           gpu_sampler_nonuniform(uint index)     { return SamplerDescriptorHeap[NonUniformResourceIndex(index)]; }
SamplerComparisonState gpu_sampler_cmp_nonuniform(uint index) { return SamplerDescriptorHeap[NonUniformResourceIndex(index)]; }

#else

// -----------------------------------------------------------------------------
// Fallback VK_EXT_descriptor_buffer Bindings & Helpers
// -----------------------------------------------------------------------------

// Set 0, Binding 0: sampled image descriptor table (dimension/type aliases on one Vulkan binding).
[[vk::binding(0, 0)]] Texture1D<float4>        _wvk_tex1d_f4[];
[[vk::binding(0, 0)]] Texture2D<float4>        _wvk_tex2d_f4[];
[[vk::binding(0, 0)]] Texture2D<uint4>         _wvk_tex2d_u4[];
[[vk::binding(0, 0)]] Texture2D<int4>          _wvk_tex2d_i4[];
[[vk::binding(0, 0)]] Texture2D<float>         _wvk_tex2d_f[];
[[vk::binding(0, 0)]] Texture3D<float4>        _wvk_tex3d_f4[];
[[vk::binding(0, 0)]] Texture3D<uint4>         _wvk_tex3d_u4[];
[[vk::binding(0, 0)]] TextureCube<float4>      _wvk_texcube_f4[];
[[vk::binding(0, 0)]] Texture2DArray<float4>   _wvk_tex2d_arr_f4[];
[[vk::binding(0, 0)]] TextureCubeArray<float4> _wvk_texcube_arr_f4[];

// Set 1, Binding 0: storage image descriptor table (explicit image formats stay portable without
// `shaderStorageImageReadWithoutFormat`).
[[vk::binding(0, 1)]] [[vk::image_format("rgba8")]]    RWTexture2D<float4>      _wvk_rw_tex2d_rgba8[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba16f")]]  RWTexture2D<float4>      _wvk_rw_tex2d_rgba16f[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba32f")]]  RWTexture2D<float4>      _wvk_rw_tex2d_rgba32f[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4>       _wvk_rw_tex2d_rgba32ui[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba32i")]]  RWTexture2D<int4>        _wvk_rw_tex2d_rgba32i[];
[[vk::binding(0, 1)]] [[vk::image_format("r32f")]]     RWTexture2D<float>       _wvk_rw_tex2d_r32f[];
[[vk::binding(0, 1)]] [[vk::image_format("r32ui")]]    RWTexture2D<uint>        _wvk_rw_tex2d_r32ui[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba8")]]    RWTexture3D<float4>      _wvk_rw_tex3d_rgba8[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba16f")]]  RWTexture3D<float4>      _wvk_rw_tex3d_rgba16f[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba32f")]]  RWTexture3D<float4>      _wvk_rw_tex3d_rgba32f[];
[[vk::binding(0, 1)]] [[vk::image_format("rgba16f")]]  RWTexture2DArray<float4> _wvk_rw_tex2d_arr_rgba16f[];

// Set 2, Binding 0: sampler descriptor table.
[[vk::binding(0, 2)]] SamplerState           _wvk_samplers[];
[[vk::binding(0, 2)]] SamplerComparisonState _wvk_cmp_samplers[];

Texture1D<float4>        gpu_texture_1d(uint index)         { return _wvk_tex1d_f4[index]; }
Texture2D<float4>        gpu_texture_2d(uint index)         { return _wvk_tex2d_f4[index]; }
Texture2D<uint4>         gpu_texture_2d_u4(uint index)      { return _wvk_tex2d_u4[index]; }
Texture2D<int4>          gpu_texture_2d_i4(uint index)      { return _wvk_tex2d_i4[index]; }
Texture2D<float>         gpu_texture_2d_f(uint index)       { return _wvk_tex2d_f[index]; }
Texture3D<float4>        gpu_texture_3d(uint index)         { return _wvk_tex3d_f4[index]; }
Texture3D<uint4>         gpu_texture_3d_u4(uint index)      { return _wvk_tex3d_u4[index]; }
TextureCube<float4>      gpu_texture_cube(uint index)       { return _wvk_texcube_f4[index]; }
Texture2DArray<float4>   gpu_texture_2d_array(uint index)   { return _wvk_tex2d_arr_f4[index]; }
TextureCubeArray<float4> gpu_texture_cube_array(uint index) { return _wvk_texcube_arr_f4[index]; }

RWTexture2D<float4>      gpu_rw_texture_2d_rgba8(uint index)         { return _wvk_rw_tex2d_rgba8[index]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba16f(uint index)       { return _wvk_rw_tex2d_rgba16f[index]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba32f(uint index)       { return _wvk_rw_tex2d_rgba32f[index]; }
RWTexture2D<uint4>       gpu_rw_texture_2d_rgba32ui(uint index)      { return _wvk_rw_tex2d_rgba32ui[index]; }
RWTexture2D<int4>        gpu_rw_texture_2d_rgba32i(uint index)       { return _wvk_rw_tex2d_rgba32i[index]; }
RWTexture2D<float>       gpu_rw_texture_2d_r32f(uint index)          { return _wvk_rw_tex2d_r32f[index]; }
RWTexture2D<uint>        gpu_rw_texture_2d_r32ui(uint index)         { return _wvk_rw_tex2d_r32ui[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba8(uint index)         { return _wvk_rw_tex3d_rgba8[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba16f(uint index)       { return _wvk_rw_tex3d_rgba16f[index]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba32f(uint index)       { return _wvk_rw_tex3d_rgba32f[index]; }
RWTexture2DArray<float4> gpu_rw_texture_2d_array_rgba16f(uint index) { return _wvk_rw_tex2d_arr_rgba16f[index]; }

SamplerState           gpu_sampler(uint index)     { return _wvk_samplers[index]; }
SamplerComparisonState gpu_sampler_cmp(uint index) { return _wvk_cmp_samplers[index]; }

Texture1D<float4>        gpu_texture_1d_nonuniform(uint index)         { return _wvk_tex1d_f4[NonUniformResourceIndex(index)]; }
Texture2D<float4>        gpu_texture_2d_nonuniform(uint index)         { return _wvk_tex2d_f4[NonUniformResourceIndex(index)]; }
Texture2D<uint4>         gpu_texture_2d_u4_nonuniform(uint index)      { return _wvk_tex2d_u4[NonUniformResourceIndex(index)]; }
Texture2D<int4>          gpu_texture_2d_i4_nonuniform(uint index)      { return _wvk_tex2d_i4[NonUniformResourceIndex(index)]; }
Texture2D<float>         gpu_texture_2d_f_nonuniform(uint index)       { return _wvk_tex2d_f[NonUniformResourceIndex(index)]; }
Texture3D<float4>        gpu_texture_3d_nonuniform(uint index)         { return _wvk_tex3d_f4[NonUniformResourceIndex(index)]; }
Texture3D<uint4>         gpu_texture_3d_u4_nonuniform(uint index)      { return _wvk_tex3d_u4[NonUniformResourceIndex(index)]; }
TextureCube<float4>      gpu_texture_cube_nonuniform(uint index)       { return _wvk_texcube_f4[NonUniformResourceIndex(index)]; }
Texture2DArray<float4>   gpu_texture_2d_array_nonuniform(uint index)   { return _wvk_tex2d_arr_f4[NonUniformResourceIndex(index)]; }
TextureCubeArray<float4> gpu_texture_cube_array_nonuniform(uint index) { return _wvk_texcube_arr_f4[NonUniformResourceIndex(index)]; }

RWTexture2D<float4>      gpu_rw_texture_2d_rgba8_nonuniform(uint index)         { return _wvk_rw_tex2d_rgba8[NonUniformResourceIndex(index)]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba16f_nonuniform(uint index)       { return _wvk_rw_tex2d_rgba16f[NonUniformResourceIndex(index)]; }
RWTexture2D<float4>      gpu_rw_texture_2d_rgba32f_nonuniform(uint index)       { return _wvk_rw_tex2d_rgba32f[NonUniformResourceIndex(index)]; }
RWTexture2D<uint4>       gpu_rw_texture_2d_rgba32ui_nonuniform(uint index)      { return _wvk_rw_tex2d_rgba32ui[NonUniformResourceIndex(index)]; }
RWTexture2D<int4>        gpu_rw_texture_2d_rgba32i_nonuniform(uint index)       { return _wvk_rw_tex2d_rgba32i[NonUniformResourceIndex(index)]; }
RWTexture2D<float>       gpu_rw_texture_2d_r32f_nonuniform(uint index)          { return _wvk_rw_tex2d_r32f[NonUniformResourceIndex(index)]; }
RWTexture2D<uint>        gpu_rw_texture_2d_r32ui_nonuniform(uint index)         { return _wvk_rw_tex2d_r32ui[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba8_nonuniform(uint index)         { return _wvk_rw_tex3d_rgba8[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba16f_nonuniform(uint index)       { return _wvk_rw_tex3d_rgba16f[NonUniformResourceIndex(index)]; }
RWTexture3D<float4>      gpu_rw_texture_3d_rgba32f_nonuniform(uint index)       { return _wvk_rw_tex3d_rgba32f[NonUniformResourceIndex(index)]; }
RWTexture2DArray<float4> gpu_rw_texture_2d_array_rgba16f_nonuniform(uint index) { return _wvk_rw_tex2d_arr_rgba16f[NonUniformResourceIndex(index)]; }

SamplerState           gpu_sampler_nonuniform(uint index)     { return _wvk_samplers[NonUniformResourceIndex(index)]; }
SamplerComparisonState gpu_sampler_cmp_nonuniform(uint index) { return _wvk_cmp_samplers[NonUniformResourceIndex(index)]; }

#endif

// Macro (not a function) so DXC preserves the NonUniform decoration directly inside `[]`.
// Prefer the explicit `*_nonuniform` helpers above whenever possible.
#define gpu_nonuniform_index(index) NonUniformResourceIndex(index)

uint gpu_wave_prefix_count_bits(bool value)
{
    return WavePrefixCountBits(value);
}
