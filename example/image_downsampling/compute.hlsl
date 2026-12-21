/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main compute.hlsl -Fo compute.spv" -*- */
#include "../../shader.hlsl"

struct RootArguments {
    uint   width_out;
    uint   height_out;
    uint   width_in;
    uint   height_in;
    uint   factor;
    GpuPtr output;
    GpuPtr input;
};

uint4 unpack_rgba8(uint p) {
    return uint4(p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF, (p >> 24) & 0xFF);
}

uint pack_rgba8(uint4 c) {
    return (c.r & 0xFF) | ((c.g & 0xFF) << 8) | ((c.b & 0xFF) << 16) | ((c.a & 0xFF) << 24);
}

[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID) {
    RootArguments root = gpu_root<RootArguments>();
    uint x = threadId.x;
    uint y = threadId.y;

    if (x >= root.width_out || y >= root.height_out) return;

    uint idx_out = y * root.width_out + x;

    uint4 p00 = unpack_rgba8(gpu_load<uint>(root.input, (y * root.factor) * root.width_in + (x * root.factor)));
    uint4 p01 = unpack_rgba8(gpu_load<uint>(root.input, (y * root.factor) * root.width_in + (x * root.factor + 1)));
    uint4 p10 = unpack_rgba8(gpu_load<uint>(root.input, (y * root.factor + 1) * root.width_in + (x * root.factor)));
    uint4 p11 = unpack_rgba8(gpu_load<uint>(root.input, (y * root.factor + 1) * root.width_in + (x * root.factor + 1)));

    gpu_store<uint>(root.output, idx_out, pack_rgba8((p00 + p01 + p10 + p11) / 4));
}
