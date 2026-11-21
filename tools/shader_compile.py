"""Shared GLSL include expansion for source-contract compilation audits."""

from functools import cache
import os
from pathlib import Path
import re
from shutil import which


ROOT = Path(__file__).resolve().parents[1]


@cache
def vulkan_tool(name: str) -> Path:
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        executable = name + (".exe" if os.name == "nt" else "")
        for bin_dir in ("Bin", "bin"):
            candidate = Path(sdk) / bin_dir / executable
            if candidate.is_file():
                return candidate.resolve()
    command = which(name)
    if command:
        return Path(command).resolve()
    raise FileNotFoundError(f"{name} is required. Set VULKAN_SDK or add it to PATH.")


def expand(path: Path) -> str:
    parts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r'^\s*#include\s+"([^"]+)"\s*$', line)
        if match:
            name = match[1]
            child = (ROOT / "shaders" / name.lstrip("/")
                     if name.startswith("/") else path.parent / name)
            parts.append(expand(child))
        else:
            parts.append(line)
    return "\n".join(parts)
