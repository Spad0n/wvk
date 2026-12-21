/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main reduction.hlsl -Fo reduction.spv" -*- */
#include "../../shader.hlsl"

static const uint LOCAL_SIZE = 256;

struct RootArguments {
    GpuPtr input;
    GpuPtr output;
    int    cols;
    int    rows;
    int    _pad0;
    int    _pad1;
};

groupshared int local_sum[LOCAL_SIZE];

[numthreads(LOCAL_SIZE, 1, 1)]
void main(
    uint3 groupThreadId    : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupId          : SV_GroupID
) {
    RootArguments root = gpu_root<RootArguments>();
    uint lid      = groupThreadId.x;
    uint gid      = dispatchThreadId.x;
    uint group_id = groupId.x;

    if (gid < uint(root.rows) && gid < uint(root.cols)) {
        local_sum[lid] = gpu_load<int>(root.input, gid * uint(root.cols) + gid);
    } else {
        local_sum[lid] = 0;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint stride = LOCAL_SIZE / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            local_sum[lid] += local_sum[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0) {
        gpu_store<int>(root.output, group_id, local_sum[0]);
    }
}
