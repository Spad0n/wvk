#!/usr/bin/env bash
set -euo pipefail

# Compile la bibliothèque statique C++ Dear ImGui pour Linux (backends SDL3 + GLFW)
# directement dans ../odin-imgui/imgui_linux_<arch>.a afin qu'Odin puisse linker
# `wvk_imgui` sans avoir à exécuter le build complet de tous les backends.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ODIN_IMGUI_DIR="${REPO_ROOT}/odin-imgui"

ODIN_IMGUI_URL="https://gitlab.com/L-4/odin-imgui.git"
ODIN_IMGUI_REV="4c951ed04e0e2b9bd682f88a4e80e877167aabc0"
IMGUI_TAG="v1.93.0-docking"
SDL3_TAG="release-3.4.2"
GLFW_TAG="3.4"

# Vérification des outils requis
for tool in git clang ar; do
	if ! command -v "${tool}" >/dev/null 2>&1; then
		echo "Erreur : l'outil '${tool}' est introuvable dans le PATH." >&2
		exit 1
	fi
done

case "$(uname -m)" in
	x86_64)        ARCH="x64" ;;
	aarch64|arm64)
		ARCH="arm64"
		echo "Attention : les bindings upstream odin-imgui/imgui_impl_{sdl3,glfw} référencent actuellement ../imgui_linux_x64.a sur Linux." >&2
		;;
	*)
		echo "Erreur : architecture non supportée '$(uname -m)'." >&2
		exit 1
		;;
esac

OUT_LIB="${ODIN_IMGUI_DIR}/imgui_linux_${ARCH}.a"

if [ ! -d "${ODIN_IMGUI_DIR}/dcimgui" ]; then
	if git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
		&& git -C "${REPO_ROOT}" config -f "${REPO_ROOT}/.gitmodules" --get submodule.odin-imgui.url >/dev/null 2>&1; then
		echo "==> Initialisation du submodule odin-imgui..."
		git -C "${REPO_ROOT}" submodule update --init -- odin-imgui
	else
		echo "==> Clonage de ${ODIN_IMGUI_URL} (${ODIN_IMGUI_REV}) dans ${ODIN_IMGUI_DIR}..."
		git clone "${ODIN_IMGUI_URL}" "${ODIN_IMGUI_DIR}"
		git -c advice.detachedHead=false -C "${ODIN_IMGUI_DIR}" checkout --force "${ODIN_IMGUI_REV}"
	fi
fi

ensure_repo() {
	local dir="$1"
	local url="$2"
	local ref="$3"
	if [ ! -d "${dir}/.git" ]; then
		echo "==> Clonage de ${url} (${ref}) dans ${dir}"
		git clone --depth 1 --branch "${ref}" "${url}" "${dir}"
	else
		echo "==> Mise à jour de ${dir} vers ${ref}"
		git -C "${dir}" fetch --depth 1 origin "refs/tags/${ref}:refs/tags/${ref}" 2>/dev/null \
			|| git -C "${dir}" fetch origin
		git -c advice.detachedHead=false -C "${dir}" checkout --force "${ref}"
	fi
}

mkdir -p "${ODIN_IMGUI_DIR}/backend_deps"
ensure_repo "${ODIN_IMGUI_DIR}/imgui"            "https://github.com/ocornut/imgui.git"  "${IMGUI_TAG}"
ensure_repo "${ODIN_IMGUI_DIR}/backend_deps/SDL3" "https://github.com/libsdl-org/SDL.git" "${SDL3_TAG}"
ensure_repo "${ODIN_IMGUI_DIR}/backend_deps/glfw" "https://github.com/glfw/glfw.git"      "${GLFW_TAG}"

BUILD_DIR="${ODIN_IMGUI_DIR}/temp"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cp "${ODIN_IMGUI_DIR}/imgui/"*.h   "${BUILD_DIR}/"
cp "${ODIN_IMGUI_DIR}/imgui/"*.cpp "${BUILD_DIR}/"
cp "${ODIN_IMGUI_DIR}/dcimgui/"*.h   "${BUILD_DIR}/"
cp "${ODIN_IMGUI_DIR}/dcimgui/"*.cpp "${BUILD_DIR}/"
cp "${ODIN_IMGUI_DIR}/imgui/backends/imgui_impl_sdl3."* "${BUILD_DIR}/"
cp "${ODIN_IMGUI_DIR}/imgui/backends/imgui_impl_glfw."* "${BUILD_DIR}/"

CFLAGS=(
	-DIMGUI_DISABLE_OBSOLETE_FUNCTIONS
	'-DIMGUI_IMPL_API=extern"C"'
	-fPIC
	-fno-exceptions
	-fno-rtti
	-fno-threadsafe-statics
	-std=c++11
	-O3
	"-I${ODIN_IMGUI_DIR}/backend_deps/SDL3/include"
	"-I${ODIN_IMGUI_DIR}/backend_deps/glfw/include"
)

echo "==> Compilation des sources Dear ImGui + dcimgui + sdl3 + glfw avec clang..."
pushd "${BUILD_DIR}" >/dev/null
SOURCES=(*.cpp)
clang "${CFLAGS[@]}" -c "${SOURCES[@]}"
popd >/dev/null

echo "==> Création de l'archive statique ${OUT_LIB}..."
rm -f "${OUT_LIB}"
ar rcs "${OUT_LIB}" "${BUILD_DIR}/"*.o

rm -rf "${BUILD_DIR}"
echo "==> Terminé : ${OUT_LIB}"
