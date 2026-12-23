from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RETIRED_ARCH = "dflash" + "-draft"


def main() -> None:
    needle = RETIRED_ARCH.encode("utf-8")
    source_suffixes = {
        ".c",
        ".cc",
        ".cpp",
        ".cuh",
        ".cu",
        ".h",
        ".hpp",
        ".inl",
        ".cmake",
    }
    hits: list[str] = []

    for current, directories, filenames in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in {".git", "build", "out"}]
        current_path = Path(current)
        for filename in filenames:
            path = current_path / filename
            if path.name != "CMakeLists.txt" and path.suffix.lower() not in source_suffixes:
                continue

            relative = path.relative_to(ROOT).as_posix()
            if RETIRED_ARCH in relative.lower():
                hits.append(relative)
                continue

            if needle in path.read_bytes().lower():
                hits.append(relative)

    assert not hits, "retired DFlash architecture remains in tracked files: " + ", ".join(hits)


if __name__ == "__main__":
    main()
