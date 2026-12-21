/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain triangle.hlsl -Fo triangle_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain triangle.hlsl -Fo triangle_fs.spv" -*- */
#include "../../shader.hlsl"

struct Vertex {
    float3 position;
    float3 color;
};

struct RootArgument {
    GpuPtr vertices;
};

struct VertexOutput {
    float4 position : SV_Position;
    float3 color    : TEXCOORD0;
};

VertexOutput vertexMain(uint vertex_id : SV_VertexID) {
    RootArgument root = gpu_root<RootArgument>();
    Vertex vertex = gpu_load<Vertex>(root.vertices, vertex_id);

    VertexOutput output;
    output.position = float4(vertex.position, 1.0f);
    output.color = vertex.color;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    return float4(input.color, 1.0f);
}
