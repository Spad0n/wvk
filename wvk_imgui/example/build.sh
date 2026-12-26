#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DXC_FLAGS=(-spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout)

echo "==> Compilation du shader cube.hlsl..."
dxc "${DXC_FLAGS[@]}" -T vs_6_6 -E vertexMain   cube.hlsl -Fo cube_vs.spv
dxc "${DXC_FLAGS[@]}" -T ps_6_6 -E fragmentMain cube.hlsl -Fo cube_fs.spv

echo "==> Compilation de l'exemple wvk_imgui..."
odin build . -out:imgui_demo "$@"
echo "==> Termine : ./imgui_demo"
