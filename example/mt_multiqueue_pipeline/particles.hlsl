/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E computeMain particles.hlsl -Fo particles_cs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T vs_6_6 -E vertexMain particles.hlsl -Fo particles_vs.spv && dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T ps_6_6 -E fragmentMain particles.hlsl -Fo particles_fs.spv" -*- */

#include "../../shader.hlsl"

struct SimParams
{
    float  time;
    float  dt;
    float2 attractor;
    uint   particle_count;
    uint   _pad;
};

struct Particle
{
    float2 pos;
    float2 vel;
    float4 color;
};

struct SimRoot
{
    GpuPtr params;
    GpuPtr particles_in;
    GpuPtr particles_out;
};

struct DrawRoot
{
    GpuPtr particles;
    float  particle_size;
    float  aspect;
};

[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    SimRoot   root   = gpu_root<SimRoot>();
    SimParams params = gpu_load<SimParams>(root.params, 0);
    if (tid.x >= params.particle_count)
    {
        return;
    }

    Particle p = gpu_load<Particle>(root.particles_in, tid.x);

    float2 to_attractor = params.attractor - p.pos;
    float  dist_sq      = dot(to_attractor, to_attractor) + 0.04f;
    float2 dir          = to_attractor * rsqrt(dist_sq);
    float2 swirl        = float2(-dir.y, dir.x);

    float2 accel = dir * 1.15f + swirl * 0.75f;
    p.vel = (p.vel + accel * params.dt) * 0.992f;
    p.pos += p.vel * params.dt;

    // Soft bounce within [-0.92, 0.92]
    if (p.pos.x < -0.92f) { p.pos.x = -0.92f; p.vel.x = abs(p.vel.x) * 0.7f; }
    if (p.pos.x >  0.92f) { p.pos.x =  0.92f; p.vel.x = -abs(p.vel.x) * 0.7f; }
    if (p.pos.y < -0.92f) { p.pos.y = -0.92f; p.vel.y = abs(p.vel.y) * 0.7f; }
    if (p.pos.y >  0.92f) { p.pos.y =  0.92f; p.vel.y = -abs(p.vel.y) * 0.7f; }

    float speed = saturate(length(p.vel) * 0.85f);
    p.color = float4(
        lerp(0.15f, 1.00f, speed),
        lerp(0.55f, 0.85f, sin(params.time + float(tid.x) * 0.01f) * 0.5f + 0.5f),
        lerp(0.95f, 0.25f, speed),
        1.0f
    );

    gpu_store<Particle>(root.particles_out, tid.x, p);
}

struct VertexOutput
{
    float4 position : SV_Position;
    float2 local    : TEXCOORD0;
    float4 color    : TEXCOORD1;
};

static const float2 QUAD_CORNERS[4] = {
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
    float2( 1.0f,  1.0f),
    float2(-1.0f,  1.0f),
};

VertexOutput vertexMain(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID)
{
    DrawRoot root   = gpu_root<DrawRoot>();
    Particle p      = gpu_load<Particle>(root.particles, instance_id);
    float2   corner = QUAD_CORNERS[vertex_id & 3];

    float2 offset = corner * root.particle_size;
    offset.x /= max(root.aspect, 0.001f);

    VertexOutput output;
    output.position = float4(p.pos + offset, 0.0f, 1.0f);
    output.local    = corner;
    output.color    = p.color;
    return output;
}

float4 fragmentMain(VertexOutput input) : SV_Target0
{
    float r2 = dot(input.local, input.local);
    if (r2 > 1.0f)
    {
        discard;
    }
    float glow = 1.0f - r2 * 0.45f;
    return float4(input.color.rgb * glow, 1.0f);
}
