/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain cube.hlsl -Fo cube_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain cube.hlsl -Fo cube_fs.spv" -*- */

#include "../../shader.hlsl"

struct CubeVertex
{
    float3 pos;
    float3 normal;
    float2 uv;
};

struct CubeRootArgs
{
    GpuPtr   vertices;
    uint     tex_index;
    uint     smp_index;
    float4x4 mvp;
    float4x4 model;
    float4   color;
    float3   sun_dir;
    float    tex_mix;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float3 normal_w : TEXCOORD0;
    float2 uv       : TEXCOORD1;
};

VertexOutput vertexMain(uint vertex_id : SV_VertexID)
{
    CubeRootArgs root = gpu_root<CubeRootArgs>();
    CubeVertex   v    = gpu_load<CubeVertex>(root.vertices, vertex_id);

    VertexOutput output;
    output.position = mul(root.mvp, float4(v.pos, 1.0f));
    output.normal_w = normalize(mul((float3x3)root.model, v.normal));
    output.uv       = v.uv;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    CubeRootArgs root = gpu_root<CubeRootArgs>();
    float3 n = normalize(input.normal_w);
    float3 l = normalize(root.sun_dir);

    float ndotl = max(dot(n, l), 0.0f);
    float hemi  = 0.5f + 0.5f * n.y;
    float3 ambient = lerp(float3(0.08f, 0.10f, 0.16f), float3(0.24f, 0.30f, 0.42f), hemi);

    float3 tex_col = gpu_texture_2d(root.tex_index).Sample(gpu_sampler(root.smp_index), input.uv).rgb;
    float3 albedo  = lerp(root.color.rgb, tex_col * root.color.rgb, saturate(root.tex_mix));

    float3 lit = albedo * (ambient + float3(1.15f, 1.08f, 0.96f) * ndotl);
    return float4(lit, 1.0f);
}
