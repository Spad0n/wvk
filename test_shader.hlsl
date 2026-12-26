/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E computeMain test_shader.hlsl -Fo test_shader_cs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain test_shader.hlsl -Fo test_shader_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E pointVertexMain test_shader.hlsl -Fo test_shader_points_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain test_shader.hlsl -Fo test_shader_fs.spv" -*- */

#include "shader.hlsl"

struct ComputeRoot
{
    GpuPtr values;
    uint   count;
    uint   storage_slot;
    uint   width;
    uint   height;
};

[numthreads(4, 4, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    ComputeRoot root = gpu_root<ComputeRoot>();
    uint idx = tid.y * root.width + tid.x;
    if (tid.x < root.width && tid.y < root.height)
    {
        if (idx < root.count)
        {
            uint v = gpu_load<uint>(root.values, idx);
            gpu_store<uint>(root.values, idx, v * 2u + 7u);
        }
        RWTexture2D<float4> dst = gpu_rw_texture_2d_rgba8(root.storage_slot);
        dst[tid.xy] = float4(0.25f, 0.5f, 0.75f, 1.0f);
    }
}

struct TestVertex
{
    float4 position;
    float2 uv;
};

struct GraphicsRoot
{
    GpuPtr vertices;
    uint   sampled_slot;
    uint   storage_slot;
    uint   sampler_slot;
    uint   _pad;
};

struct VertexOut
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

VertexOut vertexMain(uint vid : SV_VertexID)
{
    // Read-only GPU pointer access (compatible with vertexPipelineStoresAndAtomics == false).
    GraphicsRoot root = gpu_root<GraphicsRoot>();
    TestVertex v = gpu_load<TestVertex>(root.vertices, vid);
    VertexOut out_v;
    out_v.position = v.position;
    out_v.uv = v.uv;
    return out_v;
}

struct PointVertexOut
{
    float4 position   : SV_Position;
    float2 uv         : TEXCOORD0;
    [[vk::builtin("PointSize")]] float point_size : PSIZE;
};

PointVertexOut pointVertexMain(uint vid : SV_VertexID)
{
    GraphicsRoot root = gpu_root<GraphicsRoot>();
    TestVertex v = gpu_load<TestVertex>(root.vertices, vid);
    PointVertexOut out_v;
    out_v.position = v.position;
    out_v.uv = v.uv;
    out_v.point_size = 1.0f;
    return out_v;
}

float4 fragmentMain(VertexOut input) : SV_Target0
{
    // Exercise explicit non-uniform texture and sampler helpers alongside uniform gpu_root.
    GraphicsRoot root = gpu_root<GraphicsRoot>();
    Texture2D<float4>   sampled_tex = gpu_texture_2d_nonuniform(root.sampled_slot);
    RWTexture2D<float4> storage_tex = gpu_rw_texture_2d_rgba8_nonuniform(root.storage_slot);
    SamplerState        smp         = gpu_sampler_nonuniform(root.sampler_slot);

    float4 a = sampled_tex.Sample(smp, input.uv);
    float4 b = storage_tex[uint2(0, 0)];
    return float4(a.r + b.r, a.g + b.g, a.b + b.b, 1.0f);
}
