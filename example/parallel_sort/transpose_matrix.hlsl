/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main transpose_matrix.hlsl -Fo transpose_matrix.spv" -*- */
#include "../../shader.hlsl"

struct RootArguments {
    GpuPtr input;
    GpuPtr output;
    int    n;
    int    _pad0;
    int    _pad1;
    int    _pad2;
};

[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID) {
    RootArguments root = gpu_root<RootArguments>();
    int col = int(threadId.x);
    int row = int(threadId.y);

    if (col < root.n && row < root.n) {
        int v = gpu_load<int>(root.input, uint(row * root.n + col));
        gpu_store<int>(root.output, uint(col * root.n + row), v);
    }
}
