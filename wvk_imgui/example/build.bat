@echo off
setlocal

cd /d "%~dp0"

set "DXC_FLAGS=-spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout"

echo ==^> Compilation du shader cube.hlsl...
dxc %DXC_FLAGS% -T vs_6_6 -E vertexMain   cube.hlsl -Fo cube_vs.spv || exit /b 1
dxc %DXC_FLAGS% -T ps_6_6 -E fragmentMain cube.hlsl -Fo cube_fs.spv || exit /b 1

echo ==^> Compilation de l'exemple wvk_imgui...
odin build . -out:imgui_demo.exe %* || exit /b 1
echo ==^> Termine : imgui_demo.exe
