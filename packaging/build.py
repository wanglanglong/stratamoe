#!/usr/bin/env python3
"""Build stratamoe's packages: one per GPU vendor and backend.

Every package carries the same launcher and one `backend.json`, because that
is the whole difference between them: `stratamoe-amd-rocm` and
`stratamoe-amd-vulkan` are the same program pinned to different engines, so
the menu, the models and the reply ceiling do not fork per vendor.

    python3 packaging/build.py              # every variant into dist/
    python3 packaging/build.py amd-rocm     # just this one
    python3 packaging/build.py --list       # what it would build

Each variant produces a `.deb` (installed with `dpkg -i`) and a relocatable
`.tar.gz` with an `install.sh` for everything else, plus a `SHA256SUMS` over
what was built. `dpkg-deb` is used when it is installed; the tarballs always
build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SOURCES = ("stratamoe.py", "easymoe.py", "easymoe_core.py")
TABLE = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))

SHIM = """#!/bin/sh
# {package} -- stratamoe, pinned to {label}
#
# One Python file and the easymoe chat under it, standard library only. The
# backend this copy starts is in share/stratamoe/backend.json beside it; the
# engine itself comes from the PolyStrata install ($POLYSTRATA_HOME, default
# ~/polystrata) unless the backend is Vulkan, which runs the bundled easymoe's
# llama.cpp. `stratamoe --backend NAME` overrides the package for one run.
set -e
self=$(readlink -f "$0")
lib=${{self%%/bin/*}}/lib/stratamoe
: "${{STRATAMOE_BACKEND_FILE:=$lib/../../share/stratamoe/backend.json}}"
export STRATAMOE_BACKEND_FILE
exec python3 "$lib/stratamoe.py" "$@"
"""

INSTALL = """#!/bin/sh
# Install stratamoe into a prefix. The engine it drives is separate: ROCm, CUDA
# and Level Zero variants need a PolyStrata install of the same backend; the
# Vulkan ones need a llama-server built with Vulkan on PATH.
#
#     ./install.sh                 # /usr/local
#     PREFIX=$HOME/.local ./install.sh
set -e
prefix=${PREFIX:-/usr/local}
cd "$(dirname "$0")"
install -d "$prefix/bin" "$prefix/lib" "$prefix/share"
cp -a usr/lib/stratamoe "$prefix/lib/"
cp -a usr/share/stratamoe "$prefix/share/"
install -m 755 usr/bin/stratamoe "$prefix/bin/stratamoe"
echo "stratamoe installed: $prefix/bin/stratamoe"
"""


def write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def backend_file(variant: dict) -> str:
    return json.dumps({
        "package": f"stratamoe-{variant['slug']}",
        "version": TABLE["version"],
        "vendor": variant["vendor"],
        "backend": variant["backend"],
        "engine": variant["engine"],
        "label": variant["label"],
        "env": variant.get("env") or {},
        "requires": variant.get("requires") or [],
    }, indent=1) + "\n"


def doc(variant: dict) -> str:
    needs = "\n".join(f"  - {line}" for line in variant.get("requires") or [])
    return (
        f"# stratamoe-{variant['slug']}\n\n"
        f"{variant['label']}\n\n"
        f"{variant['blurb']}\n\n"
        f"This package pins the launcher to `{variant['backend']}` "
        f"({variant['engine']}); `stratamoe --backend auto` or "
        f"`STRATAMOE_BACKEND=<name>` changes it for one run.\n\n"
        f"## What it needs\n\n{needs}\n\n"
        f"The full manual is the project README; `stratamoe doctor` in the menu\n"
        f"(or `stratamoe --list`) says what this machine actually has.\n"
    )


def stage(variant: dict, root: Path) -> None:
    """The `usr/` tree both package formats ship."""
    lib = root / "usr/lib/stratamoe"
    for name in SOURCES:
        target = lib / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
        target.chmod(0o755)
    write(root / "usr/bin/stratamoe",
          SHIM.format(package=f"stratamoe-{variant['slug']}", label=variant["label"]),
          0o755)
    write(root / "usr/share/stratamoe/backend.json", backend_file(variant))
    write(root / "usr/share/doc/stratamoe/README.md",
          (REPO / "README.md").read_text(encoding="utf-8"))
    write(root / "usr/share/doc/stratamoe/BACKEND.md", doc(variant))


def control(variant: dict, installed_kb: int) -> str:
    lines = [
        f"Package: stratamoe-{variant['slug']}",
        f"Version: {TABLE['version']}",
        "Section: utils",
        "Priority: optional",
        "Architecture: all",
        "Depends: python3 (>= 3.9)",
        f"Installed-Size: {installed_kb}",
        f"Maintainer: {TABLE['maintainer']}",
    ]
    if TABLE.get("homepage"):
        lines.append(f"Homepage: {TABLE['homepage']}")
    lines += [
        f"Description: stratamoe, a launcher for local MoE models ({variant['label']})",
        " A menu in front of PolyStrata's engine: every installed model, its",
        f" settings, and the reply ceiling pi caps at 16k. This package is the",
        f" {variant['backend']} build ({variant['engine']}).",
        " .",
        " It needs a PolyStrata install for the engine, or a Vulkan llama-server",
        " for the Vulkan variants; `stratamoe doctor` says what is missing.",
    ]
    return "\n".join(lines) + "\n"


def build_deb(variant: dict, root: Path, dist: Path) -> Path | None:
    dpkg = shutil.which("dpkg-deb")
    if not dpkg:
        return None
    size_kb = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) // 1024
    write(root / "DEBIAN/control", control(variant, size_kb))
    out = dist / f"stratamoe-{variant['slug']}_{TABLE['version']}_all.deb"
    subprocess.run([dpkg, "--root-owner-group", "--build", str(root), str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return out


def build_tarball(variant: dict, root: Path, dist: Path) -> Path:
    out = dist / f"stratamoe-{variant['slug']}-{TABLE['version']}.tar.gz"
    top = f"stratamoe-{variant['slug']}-{TABLE['version']}"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / top
        shutil.copytree(root / "usr", tree / "usr")
        write(tree / "install.sh", INSTALL, 0o755)
        write(tree / "BACKEND.md", doc(variant))
        with tarfile.open(out, "w:gz") as tar:
            for path in sorted(tree.rglob("*")):
                tar.add(path, arcname=f"{top}/{path.relative_to(tree)}")
    return out


def checksums(paths: list[Path], dist: Path) -> Path:
    lines = []
    for path in sorted(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    out = dist / "SHA256SUMS"
    write(out, "\n".join(lines) + "\n")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="build the stratamoe packages")
    ap.add_argument("only", nargs="*", help="variant slugs (default: all)")
    ap.add_argument("--dist", default=str(REPO / "dist"))
    ap.add_argument("--list", action="store_true", help="print the variants, then exit")
    ap.add_argument("--no-deb", action="store_true", help="tarballs only")
    args = ap.parse_args(argv)

    variants = TABLE["variants"]
    if args.list:
        for v in variants:
            print(f"stratamoe-{v['slug']:<16} {v['backend']:<7} {v['label']}")
        return 0
    wanted = [v for v in variants if not args.only or v["slug"] in args.only]
    if args.only and len(wanted) != len(args.only):
        names = ", ".join(v["slug"] for v in variants)
        missing = set(args.only) - {v["slug"] for v in wanted}
        raise SystemExit(f"no such variant: {', '.join(sorted(missing))}\nthe variants: {names}")

    for name in SOURCES:
        if not (REPO / name).is_file():
            raise SystemExit(f"missing source: {REPO / name}")

    dist = Path(args.dist)
    dist.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for variant in wanted:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            stage(variant, root)
            deb = None if args.no_deb else build_deb(variant, root, dist)
            if deb:
                built.append(deb)
            built.append(build_tarball(variant, root, dist))
        print(f"  stratamoe-{variant['slug']:<16} {variant['label']:<28}"
              f"{'(deb + tar.gz)' if deb else '(tar.gz)'}")
    checksums(built, dist)
    print(f"\n{len(built)} files in {dist}  ·  SHA256SUMS written")
    if not shutil.which("dpkg-deb"):
        print("  note: dpkg-deb is not installed, so only the tarballs were built")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
