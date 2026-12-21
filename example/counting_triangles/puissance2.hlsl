/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main puissance2.hlsl -Fo puissance2.spv" -*- */
#include "../../shader.hlsl"

struct RootArguments {
    GpuPtr input;
    GpuPtr output;
    GpuPtr temp;
    int    cols;
    int    rows;
};

[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID) {
    RootArguments root = gpu_root<RootArguments>();
    int col = int(threadId.x);
    int row = int(threadId.y);

    if (row < root.rows && col < root.cols) {
        int sum = 0;
        for (int k = 0; k < root.cols; k++) {
            int a = gpu_load<int>(root.temp,  uint(row * root.cols + k));
            int b = gpu_load<int>(root.input, uint(k * root.cols + col));
            sum += a * b;
        }
        gpu_store<int>(root.output, uint(row * root.cols + col), sum);
    }
}
