@echo off
setlocal enabledelayedexpansion

REM Compile la bibliothèque statique C++ Dear ImGui pour Windows (backends SDL3 + GLFW + Win32)
REM directement dans ..\odin-imgui\imgui_windows_x64.lib.
REM À exécuter depuis un "x64 Native Tools Command Prompt for VS" (cl.exe + lib.exe dans le PATH).

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "ODIN_IMGUI_DIR=%REPO_ROOT%\odin-imgui"

set "ODIN_IMGUI_URL=https://gitlab.com/L-4/odin-imgui.git"
set "ODIN_IMGUI_REV=4c951ed04e0e2b9bd682f88a4e80e877167aabc0"
set "IMGUI_TAG=v1.93.0-docking"
set "SDL3_TAG=release-3.4.2"
set "GLFW_TAG=3.4"
set "OUT_LIB=%ODIN_IMGUI_DIR%\imgui_windows_x64.lib"

where git >nul 2>&1 || (
	echo Erreur : 'git' est introuvable dans le PATH.
	exit /b 1
)
where cl >nul 2>&1 || (
	echo Erreur : 'cl.exe' est introuvable. Lancez ce script depuis "x64 Native Tools Command Prompt for VS" ou appelez vcvarsall.bat x64.
	exit /b 1
)
where lib >nul 2>&1 || (
	echo Erreur : 'lib.exe' est introuvable dans le PATH.
	exit /b 1
)

if not exist "%ODIN_IMGUI_DIR%\dcimgui" (
	call :ensure_odin_imgui || exit /b 1
)

if not exist "%ODIN_IMGUI_DIR%\backend_deps" mkdir "%ODIN_IMGUI_DIR%\backend_deps"

call :ensure_repo "%ODIN_IMGUI_DIR%\imgui"            "https://github.com/ocornut/imgui.git"  "%IMGUI_TAG%" || exit /b 1
call :ensure_repo "%ODIN_IMGUI_DIR%\backend_deps\SDL3" "https://github.com/libsdl-org/SDL.git" "%SDL3_TAG%"  || exit /b 1
call :ensure_repo "%ODIN_IMGUI_DIR%\backend_deps\glfw" "https://github.com/glfw/glfw.git"      "%GLFW_TAG%"  || exit /b 1

set "BUILD_DIR=%ODIN_IMGUI_DIR%\temp"
if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
mkdir "%BUILD_DIR%"

copy /y "%ODIN_IMGUI_DIR%\imgui\*.h"   "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\imgui\*.cpp" "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\dcimgui\*.h"   "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\dcimgui\*.cpp" "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\imgui\backends\imgui_impl_sdl3.*"  "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\imgui\backends\imgui_impl_glfw.*"  "%BUILD_DIR%\" >nul || exit /b 1
copy /y "%ODIN_IMGUI_DIR%\imgui\backends\imgui_impl_win32.*" "%BUILD_DIR%\" >nul || exit /b 1

REM Corrige "extern IMGUI_IMPL_API" -> "IMGUI_IMPL_API" uniquement dans la copie temporaire
REM afin que /DIMGUI_IMPL_API=extern"C" ne produise pas "extern extern\"C\"" (erreur MSVC C2159).
powershell -NoProfile -Command ^
	"(Get-Content -Raw '%BUILD_DIR%\imgui_impl_win32.cpp') -replace 'extern IMGUI_IMPL_API', 'IMGUI_IMPL_API' | Set-Content -NoNewline '%BUILD_DIR%\imgui_impl_win32.cpp'" || exit /b 1

echo ==^> Compilation des sources Dear ImGui + dcimgui + sdl3 + glfw + win32 avec cl.exe...
pushd "%BUILD_DIR%" || exit /b 1
cl /nologo /c /O2 /MP /DIMGUI_DISABLE_OBSOLETE_FUNCTIONS /DIMGUI_IMPL_API=extern\"C\" ^
	"/I%ODIN_IMGUI_DIR%\backend_deps\SDL3\include" ^
	"/I%ODIN_IMGUI_DIR%\backend_deps\glfw\include" ^
	*.cpp
if errorlevel 1 (
	popd
	exit /b 1
)
popd

echo ==^> Creation de la bibliotheque statique %OUT_LIB%...
if exist "%OUT_LIB%" del /f /q "%OUT_LIB%"
lib /nologo "/OUT:%OUT_LIB%" "%BUILD_DIR%\*.obj" || exit /b 1

rmdir /s /q "%BUILD_DIR%"
echo ==^> Termine : %OUT_LIB%
exit /b 0

:ensure_odin_imgui
set "USE_SUBMODULE=0"
git -C "%REPO_ROOT%" rev-parse --is-inside-work-tree >nul 2>&1
if not errorlevel 1 (
	git -C "%REPO_ROOT%" config -f "%REPO_ROOT%\.gitmodules" --get submodule.odin-imgui.url >nul 2>&1
	if not errorlevel 1 set "USE_SUBMODULE=1"
)
if "!USE_SUBMODULE!"=="1" (
	echo ==^> Initialisation du submodule odin-imgui...
	git -C "%REPO_ROOT%" submodule update --init -- odin-imgui || exit /b 1
) else (
	echo ==^> Clonage de %ODIN_IMGUI_URL% (%ODIN_IMGUI_REV%) dans %ODIN_IMGUI_DIR%...
	git clone "%ODIN_IMGUI_URL%" "%ODIN_IMGUI_DIR%" || exit /b 1
	git -c advice.detachedHead=false -C "%ODIN_IMGUI_DIR%" checkout --force "%ODIN_IMGUI_REV%" || exit /b 1
)
exit /b 0

:ensure_repo
set "REPO_DIR=%~1"
set "REPO_URL=%~2"
set "REPO_REF=%~3"
if not exist "%REPO_DIR%\.git" (
	echo ==^> Clonage de %REPO_URL% (%REPO_REF%) dans %REPO_DIR%
	git clone --depth 1 --branch "%REPO_REF%" "%REPO_URL%" "%REPO_DIR%" || exit /b 1
) else (
	echo ==^> Mise a jour de %REPO_DIR% vers %REPO_REF%
	git -C "%REPO_DIR%" fetch --depth 1 origin "refs/tags/%REPO_REF%:refs/tags/%REPO_REF%" >nul 2>&1 || git -C "%REPO_DIR%" fetch origin || exit /b 1
	git -c advice.detachedHead=false -C "%REPO_DIR%" checkout --force "%REPO_REF%" || exit /b 1
)
exit /b 0
