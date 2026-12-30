@echo off
setlocal

cd /d "%~dp0"

echo ==^> Compilation du shader cube.hlsl...
python ..\..\tools\compile_shader.py cube.hlsl -T vs_6_6 -E vertexMain   -o cube_vs.spv || exit /b 1
python ..\..\tools\compile_shader.py cube.hlsl -T ps_6_6 -E fragmentMain -o cube_fs.spv || exit /b 1

echo ==^> Compilation de l'exemple wvk_imgui...
odin build . -out:imgui_demo.exe %* || exit /b 1
echo ==^> Termine : imgui_demo.exe
