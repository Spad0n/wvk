/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain imgui_wvk.hlsl -Fo imgui_wvk_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain imgui_wvk.hlsl -Fo imgui_wvk_fs.spv" -*- */

#include "../shader.hlsl"

static const uint IMGUI_FLAG_SRGB_TARGET     = 1u << 0;
static const uint IMGUI_FLAG_ALPHA8          = 1u << 1;
static const uint IMGUI_FLAG_FORCE_OPAQUE    = 1u << 2;
static const uint IMGUI_FLAG_DEPTH_GRAYSCALE = 1u << 3;

struct ImGuiVertex
{
    float2 pos;
    float2 uv;
    uint   col; // packed ABGR8 (R = bits 0..7, G = 8..15, B = 16..23, A = 24..31)
};

struct ImGuiRootArgs
{
    GpuPtr vertices;
    float2 scale;
    float2 translate;
    uint   texture_index;
    uint   sampler_index;
    uint   flags;
    uint   rot_steps; // 0 = Identity, 1 = Rotate_90, 2 = Rotate_180, 3 = Rotate_270
    uint   _pad0;
    uint   _pad1;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
};

float4 unpack_abgr8(uint c)
{
    return float4(
        float((c >>  0u) & 0xFFu),
        float((c >>  8u) & 0xFFu),
        float((c >> 16u) & 0xFFu),
        float((c >> 24u) & 0xFFu)
    ) * (1.0f / 255.0f);
}

float3 srgb_to_linear(float3 c)
{
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, float3(0.0f, 0.0f, 0.0f)), 2.4f);
    return lerp(hi, lo, step(c, float3(0.04045f, 0.04045f, 0.04045f)));
}

VertexOutput vertexMain(uint vertex_id : SV_VertexID)
{
    ImGuiRootArgs root = gpu_root<ImGuiRootArgs>();
    ImGuiVertex   v    = gpu_load<ImGuiVertex>(root.vertices, vertex_id);

    float2 pos = v.pos * root.scale + root.translate;
    if (root.rot_steps == 1u)
        pos = float2(-pos.y,  pos.x);
    else if (root.rot_steps == 2u)
        pos = float2(-pos.x, -pos.y);
    else if (root.rot_steps == 3u)
        pos = float2( pos.y, -pos.x);

    float4 col = unpack_abgr8(v.col);
    if ((root.flags & IMGUI_FLAG_SRGB_TARGET) != 0u)
    {
        col.rgb = srgb_to_linear(col.rgb);
    }

    VertexOutput output;
    output.position = float4(pos, 0.0f, 1.0f);
    output.uv       = v.uv;
    output.color    = col;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    ImGuiRootArgs root = gpu_root<ImGuiRootArgs>();
    SamplerState  smp  = gpu_sampler(root.sampler_index);

    float4 texel;
    if ((root.flags & IMGUI_FLAG_DEPTH_GRAYSCALE) != 0u)
    {
        float d = gpu_texture_2d_f(root.texture_index).Sample(smp, input.uv);
        float3 gray = float3(d, d, d);
        if ((root.flags & IMGUI_FLAG_SRGB_TARGET) != 0u)
        {
            gray = srgb_to_linear(gray);
        }
        texel = float4(gray, 1.0f);
    }
    else if ((root.flags & IMGUI_FLAG_ALPHA8) != 0u)
    {
        float a = gpu_texture_2d_f(root.texture_index).Sample(smp, input.uv);
        texel = float4(1.0f, 1.0f, 1.0f, a);
    }
    else
    {
        texel = gpu_texture_2d(root.texture_index).Sample(smp, input.uv);
        if ((root.flags & IMGUI_FLAG_FORCE_OPAQUE) != 0u)
        {
            texel.a = 1.0f;
        }
    }

    return input.color * texel;
}
