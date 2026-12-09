"""Compile protocol-only Java wrappers for BOS and DBAL using JDK 17 (`JAVA_HOME` or `PATH`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINES_DIR = Path(__file__).resolve().parent
EXT_DIR = BASELINES_DIR / "external"


def resolve_jdk_tool(name: str) -> str:
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        cand = Path(java_home) / "bin" / (f"{name}.exe" if os.name == "nt" else name)
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"Could not find `{name}` on PATH or under JAVA_HOME (OpenJDK 17 required).")
    return found


def single_source_dir(path: Path) -> Path:
    dirs = [item for item in path.iterdir() if item.is_dir()]
    if len(dirs) != 1:
        raise RuntimeError(f"Expected one upstream directory under {path}, found {dirs}")
    return dirs[0]


def main() -> int:
    javac = resolve_jdk_tool("javac")
    jar_tool = resolve_jdk_tool("jar")
    bos_dir = single_source_dir(EXT_DIR / "official" / "BOS")
    dbal_dir = single_source_dir(EXT_DIR / "official" / "DBAL")
    fat_jar = bos_dir / "budgetbasedoversampling-1.0-jar-with-dependencies.jar"
    if not fat_jar.exists():
        raise FileNotFoundError(f"Missing BOS/MOA runtime JAR: {fat_jar}. Run setup_official_baselines.py first.")

    dbal_classes = EXT_DIR / "build" / "dbal-thin" / "classes"
    dbal_classes.mkdir(parents=True, exist_ok=True)
    dbal_sources = [
        dbal_dir / "src/main/java/moa/classifiers/active/DBAL.java",
        dbal_dir / "src/main/java/moa/classifiers/active/DynamicFixed.java",
        dbal_dir / "src/main/java/utils/Uncertainty.java",
    ]
    subprocess.run(
        [javac, "-encoding", "UTF-8", "-source", "17", "-target", "17", "-cp", str(fat_jar), "-d", str(dbal_classes), *map(str, dbal_sources)],
        check=True,
    )
    dbal_jar = EXT_DIR / "build" / "dbal-thin" / "DBAL-official-thin.jar"
    subprocess.run([jar_tool, "--create", "--file", str(dbal_jar), "-C", str(dbal_classes), "."], check=True)

    wrap_classes = EXT_DIR / "build" / "seed-wrapper" / "classes"
    wrap_classes.mkdir(parents=True, exist_ok=True)
    wrap_src = BASELINES_DIR / "wrappers/src/main/java/rehedge/baselines/SeededALRandom.java"
    subprocess.run(
        [javac, "-encoding", "UTF-8", "-source", "17", "-target", "17", "-cp", str(fat_jar), "-d", str(wrap_classes), str(wrap_src)],
        check=True,
    )
    wrap_jar = EXT_DIR / "build" / "seed-wrapper" / "rehedge-baseline-wrappers.jar"
    subprocess.run([jar_tool, "--create", "--file", str(wrap_jar), "-C", str(wrap_classes), "."], check=True)
    print(f"[ok] Built {dbal_jar.relative_to(REPO_ROOT)} and {wrap_jar.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
