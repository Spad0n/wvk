#!/usr/bin/env python3
"""Compile one HLSL entry point into a dual-backend wvk Vulkan shader package ("WVKS").

Each package embeds both (compiled with HLSL 2021, `-enable-16bit-types`, and `-fspv-use-unknown-image-format`):
  1. Native VK_EXT_descriptor_heap SPIR-V (-DWVK_DESCRIPTOR_HEAP -fspv-use-descriptor-heap)
  2. Fallback VK_EXT_descriptor_buffer SPIR-V (-DWVK_DESCRIPTOR_BUFFER)

Binary format (little-endian, 4-byte aligned for Odin `#load(..., []u32)`):
  struct Header { u32 magic = 0x534B5657 ("WVKS"); u32 version = 1; u32 heap_size; u32 buffer_size; }
  byte heap_spv[heap_size];
  byte buffer_spv[buffer_size];
"""

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


HEADER = struct.Struct("<4I")
MAGIC = 0x534B5657  # "WVKS"
VERSION = 1
SPIRV_MAGIC = 0x07230203


def find_dxc(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_dxc = os.environ.get("WVK_DXC")
    if env_dxc:
        return env_dxc
    opt_dxc = Path("/opt/dxc/bin/dxc")
    if opt_dxc.is_file() and os.access(opt_dxc, os.X_OK):
        return str(opt_dxc)
    found = shutil.which("dxc")
    if found:
        return found
    raise RuntimeError(
        "DXC compiler not found. Pass --dxc, set WVK_DXC, install /opt/dxc/bin/dxc, or add dxc to PATH."
    )


def unpack_shader(data: bytes) -> tuple[bytes, bytes]:
    if len(data) < HEADER.size:
        raise ValueError("Truncated wvk shader package")
    magic, version, heap_size, buffer_size = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION:
        raise ValueError("Unsupported wvk shader package header")
    if (heap_size and heap_size < 20) or (buffer_size and buffer_size < 20):
        raise ValueError("Invalid SPIR-V section size in wvk shader package")
    if (heap_size | buffer_size) & 3 or (heap_size == 0 and buffer_size == 0):
        raise ValueError("Unaligned or empty wvk shader package")
    if HEADER.size + heap_size + buffer_size != len(data):
        raise ValueError("Mismatched wvk shader package length")
    heap_spv = data[HEADER.size : HEADER.size + heap_size]
    buffer_spv = data[HEADER.size + heap_size :]
    for section in (heap_spv, buffer_spv):
        if section and struct.unpack_from("<I", section)[0] != SPIRV_MAGIC:
            raise ValueError("Invalid SPIR-V magic inside wvk shader package")
    return heap_spv, buffer_spv


def pack_shader(heap_spv: bytes = b"", buffer_spv: bytes = b"") -> bytes:
    package = HEADER.pack(MAGIC, VERSION, len(heap_spv), len(buffer_spv)) + heap_spv + buffer_spv
    unpack_shader(package)
    return package


def run(command: list[str]) -> None:
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    result = subprocess.run([str(arg) for arg in command], **kwargs)
    if result.returncode != 0:
        cmd_str = " ".join(str(a) for a in command)
        raise RuntimeError(f"Command failed ({result.returncode}): {cmd_str}\n{result.stdout}{result.stderr}")


def publish(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def compile_shader(
    source: Path,
    output: Path,
    entry: str,
    profile: str,
    *,
    dxc: str,
    spirv_val: str | None,
    validate: bool,
    heap_only: bool,
    buffer_only: bool,
    extra_args: list[str],
) -> None:
    if heap_only and buffer_only:
        raise ValueError("Cannot specify both --heap-only and --buffer-only")
    source = source.resolve()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".wvk-shader-", dir=output.parent) as tmp:
        scratch = Path(tmp)
        base_cmd = [
            dxc,
            "-spirv",
            "-HV",
            "2021",
            "-enable-16bit-types",
            "-fspv-target-env=vulkan1.3",
            "-fvk-use-scalar-layout",
            "-fspv-use-unknown-image-format",
            "-T",
            profile,
            "-E",
            entry,
            *extra_args,
        ]

        heap_spv = b""
        if not buffer_only:
            heap_path = scratch / "heap.spv"
            run(
                base_cmd
                + [
                    "-DWVK_DESCRIPTOR_HEAP",
                    "-fspv-use-descriptor-heap",
                    str(source),
                    "-Fo",
                    str(heap_path),
                ]
            )
            if validate and spirv_val:
                run([spirv_val, "--target-env", "vulkan1.3", "--scalar-block-layout", str(heap_path)])
            heap_spv = heap_path.read_bytes()

        buffer_spv = b""
        if not heap_only:
            buffer_path = scratch / "buffer.spv"
            run(
                base_cmd
                + [
                    "-DWVK_DESCRIPTOR_BUFFER",
                    str(source),
                    "-Fo",
                    str(buffer_path),
                ]
            )
            if validate and spirv_val:
                run([spirv_val, "--target-env", "vulkan1.3", "--scalar-block-layout", str(buffer_path)])
            buffer_spv = buffer_path.read_bytes()

        publish(pack_shader(heap_spv, buffer_spv), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input HLSL source file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .spv package path")
    parser.add_argument("-E", "--entry", required=True, help="Shader entry point name")
    parser.add_argument("-T", "--profile", required=True, help="DXC shader profile (e.g. vs_6_6, ps_6_6, cs_6_6)")
    parser.add_argument("--dxc", default=None, help="Path to DXC executable (defaults to WVK_DXC or /opt/dxc/bin/dxc)")
    parser.add_argument("--spirv-val", default=None, help="Path to spirv-val executable")
    parser.add_argument("--no-validate", action="store_true", help="Skip spirv-val validation")
    parser.add_argument("--heap-only", action="store_true", help="Emit only VK_EXT_descriptor_heap SPIR-V")
    parser.add_argument("--buffer-only", action="store_true", help="Emit only VK_EXT_descriptor_buffer SPIR-V")
    args, extra = parser.parse_known_args()
    if extra[:1] == ["--"]:
        extra = extra[1:]

    dxc = find_dxc(args.dxc)
    spirv_val = args.spirv_val or shutil.which("spirv-val")
    compile_shader(
        args.source,
        args.output,
        args.entry,
        args.profile,
        dxc=dxc,
        spirv_val=spirv_val,
        validate=not args.no_validate,
        heap_only=args.heap_only,
        buffer_only=args.buffer_only,
        extra_args=extra,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
