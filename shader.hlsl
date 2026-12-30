#pragma once

// wvk Vulkan 1.3+ bindless HLSL 2021 helper header (DXC-first, Buffer Device Address, dual descriptor backend).
//
// Compile dual-backend shader packages ("WVKS") with tools/compile_shader.py:
//   python3 tools/compile_shader.py my_shader.hlsl -T vs_6_6 -E vertexMain   -o my_vs.spv
//   python3 tools/compile_shader.py my_shader.hlsl -T ps_6_6 -E fragmentMain -o my_fs.spv
//   python3 tools/compile_shader.py my_shader.hlsl -T cs_6_6 -E main         -o my_cs.spv
//
// Pure BDA shaders (that do not access textures or samplers) can also be compiled directly to raw SPIR-V:
//   dxc -spirv -HV 2021 -enable-16bit-types -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main my_shader.hlsl -Fo my_cs.spv
//
// Resource layout expected by `wvk`:
//   - Push data / push constant (8 bytes, offset 0): 64-bit GPU device address (`GpuPtr`) pointing to the root struct
//   - Buffers: direct 64-bit Buffer Device Address via `vk::BufferPointer<T>` (no buffer descriptor set,
//     no `OpTypeForwardPointer`, no pointer `ArrayStride`, canonical `OpConvertUToPtr`, exact scalar alignment).
//     Compiled with `-enable-16bit-types` so `half`/`float16_t`/`uint16_t`/`int16_t` match Odin `f16`/`u16`/`i16`
//     (2 bytes) instead of silently widening `half` to 32-bit float.
//   - Native (`-DWVK_DESCRIPTOR_HEAP -fspv-use-descriptor-heap -fspv-use-unknown-image-format`):
//       * `ResourceDescriptorHeap[index]` (`Texture*<T>` / `RWTexture*<T>`, unified `Texture_Descriptor_Heap`)
//       * `SamplerDescriptorHeap[index]`  (`SamplerState` / `SamplerComparisonState`, `Sampler_Descriptor_Heap`)
//   - Fallback (`-DWVK_DESCRIPTOR_BUFFER -fspv-use-unknown-image-format`, `VK_EXT_descriptor_buffer`):
//       * Set 0, Binding 0: SAMPLED_IMAGE[] (`Texture*<T>`, `Texture_Descriptor_Heap`)
//       * Set 1, Binding 0: STORAGE_IMAGE[] (`RWTexture*<T>`, `Texture_Descriptor_Heap`)
//       * Set 2, Binding 0: SAMPLER[]       (`SamplerState` / `SamplerComparisonState`, `Sampler_Descriptor_Heap`)
//
// Templated texture helpers (HLSL 2021, default `T = float4`):
//   - Sampled: `gpu_texture_1d<T>`, `gpu_texture_2d<T>`, `gpu_texture_3d<T>`, `gpu_texture_cube<T>`,
//              `gpu_texture_2d_array<T>`, `gpu_texture_cube_array<T>`
//   - Storage: `gpu_rw_texture_1d<T>`, `gpu_rw_texture_2d<T>`, `gpu_rw_texture_3d<T>`, `gpu_rw_texture_2d_array<T>`
//   - Supported element types `T` across both backends:
//       `float`, `float2`, `float3`, `float4`, `uint`, `uint2`, `uint3`, `uint4`, `int`, `int2`, `int3`, `int4`
//       (SPIR-V requires 32-bit scalar/vector sampled types on images; 16-bit formats like R16F/RGBA16F use `float`/`float4`).
//   - Storage image notes (Vulkan 1.3 format feature flags2):
//       Any texture created with `.Storage` (validated via `supports_texture_format`) is guaranteed to support
//       both `STORAGE_READ_WITHOUT_FORMAT` and `STORAGE_WRITE_WITHOUT_FORMAT` per-format on Vulkan 1.3+,
//       so `RWTexture*<T>` reads and writes work without format qualifiers on both backends.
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

template<typename T = float4> Texture1D<T>        gpu_texture_1d(uint index)         { return ResourceDescriptorHeap[index]; }
template<typename T = float4> Texture2D<T>        gpu_texture_2d(uint index)         { return ResourceDescriptorHeap[index]; }
template<typename T = float4> Texture3D<T>        gpu_texture_3d(uint index)         { return ResourceDescriptorHeap[index]; }
template<typename T = float4> TextureCube<T>      gpu_texture_cube(uint index)       { return ResourceDescriptorHeap[index]; }
template<typename T = float4> Texture2DArray<T>   gpu_texture_2d_array(uint index)   { return ResourceDescriptorHeap[index]; }
template<typename T = float4> TextureCubeArray<T> gpu_texture_cube_array(uint index) { return ResourceDescriptorHeap[index]; }

template<typename T = float4> RWTexture1D<T>      gpu_rw_texture_1d(uint index)       { return ResourceDescriptorHeap[index]; }
template<typename T = float4> RWTexture2D<T>      gpu_rw_texture_2d(uint index)       { return ResourceDescriptorHeap[index]; }
template<typename T = float4> RWTexture3D<T>      gpu_rw_texture_3d(uint index)       { return ResourceDescriptorHeap[index]; }
template<typename T = float4> RWTexture2DArray<T> gpu_rw_texture_2d_array(uint index) { return ResourceDescriptorHeap[index]; }

SamplerState           gpu_sampler(uint index)     { return SamplerDescriptorHeap[index]; }
SamplerComparisonState gpu_sampler_cmp(uint index) { return SamplerDescriptorHeap[index]; }

// -----------------------------------------------------------------------------
// Native VK_EXT_descriptor_heap Explicit Non-Uniform Helpers
// -----------------------------------------------------------------------------

template<typename T = float4> Texture1D<T>        gpu_texture_1d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> Texture2D<T>        gpu_texture_2d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> Texture3D<T>        gpu_texture_3d_nonuniform(uint index)         { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> TextureCube<T>      gpu_texture_cube_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> Texture2DArray<T>   gpu_texture_2d_array_nonuniform(uint index)   { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> TextureCubeArray<T> gpu_texture_cube_array_nonuniform(uint index) { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }

template<typename T = float4> RWTexture1D<T>      gpu_rw_texture_1d_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> RWTexture2D<T>      gpu_rw_texture_2d_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> RWTexture3D<T>      gpu_rw_texture_3d_nonuniform(uint index)       { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }
template<typename T = float4> RWTexture2DArray<T> gpu_rw_texture_2d_array_nonuniform(uint index) { return ResourceDescriptorHeap[NonUniformResourceIndex(index)]; }

SamplerState           gpu_sampler_nonuniform(uint index)     { return SamplerDescriptorHeap[NonUniformResourceIndex(index)]; }
SamplerComparisonState gpu_sampler_cmp_nonuniform(uint index) { return SamplerDescriptorHeap[NonUniformResourceIndex(index)]; }

#else

// -----------------------------------------------------------------------------
// Fallback VK_EXT_descriptor_buffer Bindings & Templated Helpers
// -----------------------------------------------------------------------------

// Unused binding arrays are dead-stripped by DXC; compiled with `-fspv-use-unknown-image-format`
// so storage image helpers are parameterized only by HLSL element type `T`, matching native heap mode.
#define _WVK_TEX_SPEC(StructName, TexKind, SetIdx, ElemType, VarName)                                \
    [[vk::binding(0, SetIdx)]] TexKind<ElemType> VarName[];                                          \
    template<> struct StructName<ElemType>                                                           \
    {                                                                                                \
        static TexKind<ElemType> get(uint index)    { return VarName[index]; }                       \
        static TexKind<ElemType> get_nu(uint index) { return VarName[NonUniformResourceIndex(index)]; } \
    };

#define _WVK_DEFINE_TEX_TABLE(StructName, TexKind, SetIdx, Prefix) \
    template<typename T> struct StructName;                        \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, float,  Prefix##_f1) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, float2, Prefix##_f2) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, float3, Prefix##_f3) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, float4, Prefix##_f4) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, uint,   Prefix##_u1) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, uint2,  Prefix##_u2) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, uint3,  Prefix##_u3) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, uint4,  Prefix##_u4) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, int,    Prefix##_i1) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, int2,   Prefix##_i2) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, int3,   Prefix##_i3) \
    _WVK_TEX_SPEC(StructName, TexKind, SetIdx, int4,   Prefix##_i4)

// Set 0, Binding 0: sampled image descriptor tables.
_WVK_DEFINE_TEX_TABLE(_WvkTex1D,        Texture1D,        0, _wvk_tex1d)
_WVK_DEFINE_TEX_TABLE(_WvkTex2D,        Texture2D,        0, _wvk_tex2d)
_WVK_DEFINE_TEX_TABLE(_WvkTex3D,        Texture3D,        0, _wvk_tex3d)
_WVK_DEFINE_TEX_TABLE(_WvkTexCube,      TextureCube,      0, _wvk_texcube)
_WVK_DEFINE_TEX_TABLE(_WvkTex2DArray,   Texture2DArray,   0, _wvk_tex2d_arr)
_WVK_DEFINE_TEX_TABLE(_WvkTexCubeArray, TextureCubeArray, 0, _wvk_texcube_arr)

// Set 1, Binding 0: storage image descriptor tables.
_WVK_DEFINE_TEX_TABLE(_WvkRWTex1D,      RWTexture1D,      1, _wvk_rw_tex1d)
_WVK_DEFINE_TEX_TABLE(_WvkRWTex2D,      RWTexture2D,      1, _wvk_rw_tex2d)
_WVK_DEFINE_TEX_TABLE(_WvkRWTex3D,      RWTexture3D,      1, _wvk_rw_tex3d)
_WVK_DEFINE_TEX_TABLE(_WvkRWTex2DArray, RWTexture2DArray, 1, _wvk_rw_tex2d_arr)

#undef _WVK_DEFINE_TEX_TABLE
#undef _WVK_TEX_SPEC

// Set 2, Binding 0: sampler descriptor tables.
[[vk::binding(0, 2)]] SamplerState           _wvk_samplers[];
[[vk::binding(0, 2)]] SamplerComparisonState _wvk_cmp_samplers[];

template<typename T = float4> Texture1D<T>        gpu_texture_1d(uint index)         { return _WvkTex1D<T>::get(index); }
template<typename T = float4> Texture2D<T>        gpu_texture_2d(uint index)         { return _WvkTex2D<T>::get(index); }
template<typename T = float4> Texture3D<T>        gpu_texture_3d(uint index)         { return _WvkTex3D<T>::get(index); }
template<typename T = float4> TextureCube<T>      gpu_texture_cube(uint index)       { return _WvkTexCube<T>::get(index); }
template<typename T = float4> Texture2DArray<T>   gpu_texture_2d_array(uint index)   { return _WvkTex2DArray<T>::get(index); }
template<typename T = float4> TextureCubeArray<T> gpu_texture_cube_array(uint index) { return _WvkTexCubeArray<T>::get(index); }

template<typename T = float4> RWTexture1D<T>      gpu_rw_texture_1d(uint index)       { return _WvkRWTex1D<T>::get(index); }
template<typename T = float4> RWTexture2D<T>      gpu_rw_texture_2d(uint index)       { return _WvkRWTex2D<T>::get(index); }
template<typename T = float4> RWTexture3D<T>      gpu_rw_texture_3d(uint index)       { return _WvkRWTex3D<T>::get(index); }
template<typename T = float4> RWTexture2DArray<T> gpu_rw_texture_2d_array(uint index) { return _WvkRWTex2DArray<T>::get(index); }

SamplerState           gpu_sampler(uint index)     { return _wvk_samplers[index]; }
SamplerComparisonState gpu_sampler_cmp(uint index) { return _wvk_cmp_samplers[index]; }

template<typename T = float4> Texture1D<T>        gpu_texture_1d_nonuniform(uint index)         { return _WvkTex1D<T>::get_nu(index); }
template<typename T = float4> Texture2D<T>        gpu_texture_2d_nonuniform(uint index)         { return _WvkTex2D<T>::get_nu(index); }
template<typename T = float4> Texture3D<T>        gpu_texture_3d_nonuniform(uint index)         { return _WvkTex3D<T>::get_nu(index); }
template<typename T = float4> TextureCube<T>      gpu_texture_cube_nonuniform(uint index)       { return _WvkTexCube<T>::get_nu(index); }
template<typename T = float4> Texture2DArray<T>   gpu_texture_2d_array_nonuniform(uint index)   { return _WvkTex2DArray<T>::get_nu(index); }
template<typename T = float4> TextureCubeArray<T> gpu_texture_cube_array_nonuniform(uint index) { return _WvkTexCubeArray<T>::get_nu(index); }

template<typename T = float4> RWTexture1D<T>      gpu_rw_texture_1d_nonuniform(uint index)       { return _WvkRWTex1D<T>::get_nu(index); }
template<typename T = float4> RWTexture2D<T>      gpu_rw_texture_2d_nonuniform(uint index)       { return _WvkRWTex2D<T>::get_nu(index); }
template<typename T = float4> RWTexture3D<T>      gpu_rw_texture_3d_nonuniform(uint index)       { return _WvkRWTex3D<T>::get_nu(index); }
template<typename T = float4> RWTexture2DArray<T> gpu_rw_texture_2d_array_nonuniform(uint index) { return _WvkRWTex2DArray<T>::get_nu(index); }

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
