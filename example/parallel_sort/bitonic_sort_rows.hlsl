/* -*- compile-command: "dxc -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout -T cs_6_6 -E main bitonic_sort_rows.hlsl -Fo bitonic_sort_rows.spv" -*- */
#include "../../shader.hlsl"

static const uint LOCAL_SIZE = 256;

struct RootArguments {
    GpuPtr mat;
    int    n;
    int    stage;
    int    pass_of_stage;
    int    snake_mode;
    int    _pad0;
    int    _pad1;
};

[numthreads(LOCAL_SIZE, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID) {
    RootArguments root = gpu_root<RootArguments>();
    int gid = int(threadId.x);
    if (gid >= root.n * root.n) return;

    int row = gid / root.n;
    int col = gid % root.n;

    bool sort_ascending = ((col & root.stage) == 0);

    // Shearsort (Snake mode)
    if (root.snake_mode == 1) {
        if (row % 2 != 0) {
            sort_ascending = !sort_ascending;
        }
    }

    int pair_index = gid ^ root.pass_of_stage;

    if (pair_index > gid) {
        int my_val   = gpu_load<int>(root.mat, uint(gid));
        int pair_val = gpu_load<int>(root.mat, uint(pair_index));

        int min_val = (my_val < pair_val) ? my_val : pair_val;
        int max_val = (my_val > pair_val) ? my_val : pair_val;

        if (sort_ascending) {
            gpu_store<int>(root.mat, uint(gid),        min_val);
            gpu_store<int>(root.mat, uint(pair_index), max_val);
        } else {
            gpu_store<int>(root.mat, uint(gid),        max_val);
            gpu_store<int>(root.mat, uint(pair_index), min_val);
        }
    }
}
