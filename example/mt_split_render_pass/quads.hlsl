/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain quads.hlsl -Fo quads_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain quads.hlsl -Fo quads_fs.spv" -*- */

#include "../../shader.hlsl"

struct QuadRoot
{
    GpuPtr vertices;
    float2 center;
    float2 scale_rot; // x = half_size, y = angle_rad
    float4 color;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float2 local_uv : TEXCOORD0;
    float4 color    : TEXCOORD1;
};

VertexOutput vertexMain(uint vertex_id : SV_VertexID)
{
    QuadRoot root = gpu_root<QuadRoot>();
    float2   unit = gpu_load<float2>(root.vertices, vertex_id);

    float s = sin(root.scale_rot.y);
    float c = cos(root.scale_rot.y);
    float2 rotated = float2(
        unit.x * c - unit.y * s,
        unit.x * s + unit.y * c
    );
    float2 pos = root.center + rotated * root.scale_rot.x;

    VertexOutput output;
    output.position = float4(pos, 0.0f, 1.0f);
    output.local_uv = unit;
    output.color    = root.color;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    float edge = max(abs(input.local_uv.x), abs(input.local_uv.y));
    float shade = lerp(1.0f, 0.72f, smoothstep(0.65f, 1.0f, edge));
    return float4(input.color.rgb * shade, input.color.a);
}
