/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain cube.hlsl -Fo cube_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain cube.hlsl -Fo cube_fs.spv" -*- */

#include "../../shader.hlsl"

struct CubeVertex
{
    float4 position;
    float2 uv;
};

struct CubeRootArguments
{
    GpuPtr                vertices;
    uint                  root_alignment_padding0[2];
    column_major float4x4 transform;
};

struct VertexOutput
{
    float4 position          : SV_Position;
    float2 uv                : TEXCOORD0;
    float3 fragment_position : TEXCOORD1;
};

VertexOutput vertexMain(uint vertex_id : SV_VertexID)
{
    CubeRootArguments root = gpu_root<CubeRootArguments>();
    CubeVertex vertex = gpu_load<CubeVertex>(root.vertices, vertex_id);
    float4 clip_position = mul(root.transform, vertex.position);

    VertexOutput output;
    output.position = clip_position;
    output.uv = vertex.uv;
    output.fragment_position = clip_position.xyz;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    Texture2D<float4> tex = gpu_texture_2d(0);
    SamplerState      smp = gpu_sampler(0);

    float3 normal = normalize(cross(ddx(input.fragment_position), ddy(input.fragment_position)));
    float  light  = max(0.0f, dot(float3(0.424f, 0.566f, 0.707f), normal));
    float4 texel  = tex.Sample(smp, input.uv);
    return float4(light * texel.rgb, texel.a);
}
