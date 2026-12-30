#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "==> Compilation du shader cube.hlsl..."
python3 ../../tools/compile_shader.py cube.hlsl -T vs_6_6 -E vertexMain   -o cube_vs.spv
python3 ../../tools/compile_shader.py cube.hlsl -T ps_6_6 -E fragmentMain -o cube_fs.spv

echo "==> Compilation de l'exemple wvk_imgui..."
odin build . -out:imgui_demo "$@"
echo "==> Termine : ./imgui_demo"
