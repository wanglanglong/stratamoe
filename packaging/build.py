#!/usr/bin/env python3
"""Build stratamoe's packages: one per GPU vendor and backend.

Every package carries the same launcher and one `backend.json`, because that
is the whole difference between them: `stratamoe-amd-rocm` and
`stratamoe-amd-vulkan` are the same program pinned to different engines, so
the menu, the models and the reply ceiling do not fork per vendor.

    python3 packaging/build.py              # every variant into dist/
    python3 packaging/build.py amd-rocm     # just this one
    python3 packaging/build.py --list       # what it would build

Each variant produces a `.deb` (installed with `dpkg -i`), a relocatable
`.tar.gz` with an `install.sh` for everything else, a `-win64.zip` with a
`stratamoe.cmd` and an `install.ps1`, and a `SHA256SUMS` over what was built.
`dpkg-deb` is used when it is installed; the tarballs and zips always build."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SOURCES = ("stratamoe.py", "easymoe.py", "easymoe_core.py")
# shipped inside every package: the folder a model goes in, and a note saying so
MODELS_NOTE = REPO / "models" / "PUT-MODELS-HERE.txt"
# the uninstaller: one POSIX script for the tarballs and the .deb, a .ps1 for
# the zips, because dpkg and PowerShell need a different kind of goodbye
UNINSTALL = REPO / "uninstall.sh"
TABLE = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))

SHIM = """#!/bin/sh
# {package} -- stratamoe, pinned to {label}
#
# One Python file and the easymoe chat under it, standard library only. The
# backend this copy starts is in share/stratamoe/backend.json beside it; the
# engine itself comes from the engine install ($STRATA_HOME, default ~/strata)
# unless the backend is Vulkan, which runs the bundled easymoe's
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
# and Level Zero variants need an engine install of the same backend; the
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
install -m 755 uninstall.sh "$prefix/bin/stratamoe-uninstall"
echo "stratamoe installed: $prefix/bin/stratamoe"
echo "to remove it again: $prefix/bin/stratamoe-uninstall --purge"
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
        f"(or `stratamoe --list`) says what this machine actually has.\n\n"
        f"## Where the models go\n\n"
        f"`stratamoe` lists every `.gguf` in its `models/` folder -- beside\n"
        f"`stratamoe.py` for an unpacked copy, and under\n"
        f"`~/.local/share/stratamoe/models` when the package was installed by\n"
        f"`dpkg` and the install tree belongs to root. That folder is made on the\n"
        f"first run with the same `PUT-MODELS-HERE.txt` in it, `~/models` is read\n"
        f"as well, and `$STRATAMOE_MODELS` points at a folder somewhere else.\n\n"
        f"## Removing it\n\n"
        f"`stratamoe-uninstall` removes this install. Your `.gguf` files are moved\n"
        f"to `~/models` rather than deleted; add `--models` to delete them and\n"
        f"`--purge` to take the settings, logs and chat history with it.\n"
    )


def stage(variant: dict, root: Path) -> None:
    """The `usr/` tree both package formats ship."""
    lib = root / "usr/lib/stratamoe"
    for name in SOURCES:
        target = lib / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
        target.chmod(0o755)
    write(lib / "models" / MODELS_NOTE.name,
          MODELS_NOTE.read_text(encoding="utf-8"))
    write(root / "usr/bin/stratamoe",
          SHIM.format(package=f"stratamoe-{variant['slug']}", label=variant["label"]),
          0o755)
    write(root / "usr/bin/stratamoe-uninstall",
          UNINSTALL.read_text(encoding="utf-8"), 0o755)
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
        " A menu in front of the strata engine: every installed model, its",
        f" settings, and the reply ceiling pi caps at 16k. This package is the",
        f" {variant['backend']} build ({variant['engine']}).",
        " .",
        " It needs an engine install, or a Vulkan llama-server",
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
        write(tree / "uninstall.sh", UNINSTALL.read_text(encoding="utf-8"), 0o755)
        write(tree / "BACKEND.md", doc(variant))
        # one recursive add of the tree: walking it and adding every path as
        # well put each file in the tarball once per directory level above it
        with tarfile.open(out, "w:gz") as tar:
            tar.add(tree, arcname=top)
    return out


WIN_SHIM = """@echo off
rem {package} -- stratamoe, pinned to {label}
rem
rem Python 3.9+ and nothing else: the launcher, the menu and the chat are three
rem standard-library files. The backend this copy starts is in
rem share\\stratamoe\\backend.json beside it; `stratamoe --backend NAME`
rem overrides that for one run.
setlocal
set "STRATAMOE_BACKEND_FILE=%~dp0share\\stratamoe\\backend.json"
where python >nul 2>nul
if errorlevel 1 (
  py -3 "%~dp0lib\\stratamoe\\stratamoe.py" %*
) else (
  python "%~dp0lib\\stratamoe\\stratamoe.py" %*
)
"""

INSTALL_PS1 = """# install {package} for this user: copy the tree, put it on PATH
param([string]$Prefix = "$env:LOCALAPPDATA\\stratamoe")
$ErrorActionPreference = "Stop"
$src = Split-Path -Parent $MyInvocation.MyCommand.Path
$dest = Join-Path $Prefix "{package}"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -Recurse -Force (Join-Path $src "*") $dest
$current = [Environment]::GetEnvironmentVariable("Path", "User")
if (($current -split ";") -notcontains $dest) {{
    [Environment]::SetEnvironmentVariable("Path", ($current.TrimEnd(";") + ";" + $dest), "User")
    Write-Host "added $dest to your PATH: open a new terminal"
}}
Write-Host "installed: $dest\\stratamoe.cmd"
"""

UNINSTALL_PS1 = """# undo install.ps1: take the folder off PATH and remove the tree again
param(
    [string]$Prefix = "$env:LOCALAPPDATA\\stratamoe",
    [switch]$Models,
    [switch]$Purge
)
$ErrorActionPreference = "Stop"
$dest = Join-Path $Prefix "@PACKAGE@"
$models = Join-Path $dest "lib\\stratamoe\\models"
$gguf = @(Get-ChildItem -Path $models -Filter *.gguf -ErrorAction SilentlyContinue)
if ($gguf.Count -gt 0 -and -not $Models) {
    Write-Host "these model files are inside the install:"
    $gguf | ForEach-Object { Write-Host "  $($_.FullName)" }
    Write-Host "move them somewhere else first, or rerun with -Models to delete them"
    exit 1
}
$current = [Environment]::GetEnvironmentVariable("Path", "User")
if ($current) {
    $kept = $current -split ";" | Where-Object { $_ -and $_ -ne $dest }
    [Environment]::SetEnvironmentVariable("Path", ($kept -join ";"), "User")
}
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
Write-Host "removed $dest (open a new terminal to see the PATH change)"
if ($Purge) {
    $state = @(
        (Join-Path $HOME ".local\\share\\stratamoe"),
        (Join-Path $HOME ".local\\share\\easymoe"),
        (Join-Path $HOME ".config\\easymoe")
    )
    foreach ($d in $state) {
        if (Test-Path $d) { Remove-Item -Recurse -Force $d; Write-Host "removed $d" }
    }
}
"""

WIN_COMMON = (
    "## Windows\n\n"
    "Unzip anywhere and run `stratamoe.cmd`, or run\n"
    "`powershell -ExecutionPolicy Bypass -File install.ps1` to put it on your\n"
    "PATH. It needs Python 3.9 or newer: `python` on PATH, or the `py` launcher.\n\n"
    "There is no raw-mode menu on Windows (no `termios`), so the flags are the\n"
    "whole tool there: `stratamoe --list`, `--harnesses`, `--dry-run`,\n"
    "`--session serve --model NAME`, `--set KEY=VALUE`.\n\n"
    "To undo `install.ps1`, run `powershell -ExecutionPolicy Bypass -File\n"
    "uninstall.ps1`: it takes the folder off `PATH` and removes the tree, keeping\n"
    "your `.gguf` files unless you pass `-Models`, and your settings unless you\n"
    "pass `-Purge`.\n\n"
    "### The engine\n\n"
    "This zip pins `{backend}`, and it runs that backend through **llama.cpp**\n"
    "rather than through the strata engine. `strata-poly` is built for a POSIX\n"
    "install\n"
    "(`venv/bin/python`, `env-amd.sh`, the `render` group for `/dev/kfd`), so it\n"
    "does not start on native Windows. What starts here is `llama-server.exe`\n"
    "from llama.cpp's Windows build. That is {llama}. Put that folder on `PATH`\n"
    "and easymoe plans the placement exactly as it does on Linux. `--backend\n"
    "vulkan` works on any of these zips as well, if the Vulkan build is the one\n"
    "you have.\n"
)


def win_doc(variant: dict) -> str:
    return doc(variant) + "\n" + WIN_COMMON.format(
        backend=variant["backend"], llama=variant.get("llama") or "matching")


def build_zip(variant: dict, root: Path, dist: Path) -> Path:
    """The Windows build: the same three files, a .cmd shim and an installer."""
    package = f"stratamoe-{variant['slug']}"
    top = f"{package}-{TABLE['version']}-win64"
    out = dist / f"{top}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / top
        shutil.copytree(root / "usr/lib/stratamoe", tree / "lib/stratamoe")
        shutil.copytree(root / "usr/share/stratamoe", tree / "share/stratamoe")
        write(tree / "stratamoe.cmd",
              WIN_SHIM.format(package=package, label=variant["label"]), 0o755)
        write(tree / "install.ps1", INSTALL_PS1.format(package=package))
        write(tree / "uninstall.ps1",
              UNINSTALL_PS1.replace("@PACKAGE@", package), 0o755)
        write(tree / "README.md", (REPO / "README.md").read_text(encoding="utf-8"))
        write(tree / "BACKEND.md", win_doc(variant))
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(tree.rglob("*")):
                if path.is_file():
                    zf.write(path, arcname=f"{top}/{path.relative_to(tree).as_posix()}")
    return out


MAC_INSTALL = """#!/bin/sh
# install @PACKAGE@ into a prefix; POSIX sh and python3, so a Mac is fine.
#
#     ./install.sh                    # /usr/local
#     PREFIX=$HOME/.local ./install.sh
set -e
prefix=${PREFIX:-/usr/local}
here=$(cd "$(dirname "$0")" && pwd)
install -d "$prefix/bin" "$prefix/lib/stratamoe" "$prefix/share/stratamoe"
cp -a "$here/lib/stratamoe/." "$prefix/lib/stratamoe/"
cp -a "$here/share/stratamoe/." "$prefix/share/stratamoe/"
# the shim works the backend file out from its own location, so it needs no
# readlink -f (BSD readlink does not have one)
cat > "$prefix/bin/stratamoe" <<'SHIM'
#!/bin/sh
here=$(cd "$(dirname "$0")" && pwd)
: "${STRATAMOE_BACKEND_FILE:=$here/../share/stratamoe/backend.json}"
export STRATAMOE_BACKEND_FILE
exec python3 "$here/../lib/stratamoe/stratamoe.py" "$@"
SHIM
chmod 755 "$prefix/bin/stratamoe"
install -m 755 "$here/uninstall.sh" "$prefix/bin/stratamoe-uninstall"
echo "stratamoe installed: $prefix/bin/stratamoe"
echo "to remove it again: $prefix/bin/stratamoe-uninstall --purge"
"""

MAC_COMMON = (
    "## macOS\n\n"
    "Unpack and run `./install.sh` (or `PREFIX=$HOME/.local ./install.sh`): it is\n"
    "POSIX sh and needs nothing but `python3`, 3.9 or newer. The menu is a raw-mode\n"
    "terminal, so it behaves exactly as it does on Linux.\n\n"
    "One archive covers every Mac, because the backend is not a choice there:\n"
    "macOS has no ROCm, no CUDA and no Level Zero, and llama.cpp reaches the Apple\n"
    "GPU through Metal. Install llama.cpp's `llama-server` (`brew install\n"
    "llama.cpp`, or the `bin-macos-arm64` release zip) and put it on `PATH`;\n"
    "easymoe plans the placement the same way it does everywhere else.\n"
)


def mac_doc(variant: dict) -> str:
    return doc(variant) + "\n" + MAC_COMMON

def build_macos(variant: dict, root: Path, dist: Path) -> Path:
    """The macOS archive: one universal tree, the shell installer beside it."""
    package = f"stratamoe-{variant['slug']}"
    top = f"stratamoe-{TABLE['version']}-macos"
    out = dist / f"{top}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / top
        shutil.copytree(root / "usr/lib/stratamoe", tree / "lib/stratamoe")
        shutil.copytree(root / "usr/share/stratamoe", tree / "share/stratamoe")
        write(tree / "install.sh", MAC_INSTALL.replace("@PACKAGE@", package), 0o755)
        write(tree / "uninstall.sh", UNINSTALL.read_text(encoding="utf-8"), 0o755)
        write(tree / "README.md", (REPO / "README.md").read_text(encoding="utf-8"))
        write(tree / "BACKEND.md", mac_doc(variant))
        with tarfile.open(out, "w:gz") as tar:
            tar.add(tree, arcname=top)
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
    ap.add_argument("--no-zip", action="store_true", help="skip the Windows zips")
    ap.add_argument("--no-mac", action="store_true", help="skip the macOS tarballs")
    args = ap.parse_args(argv)

    linux = TABLE["variants"]
    windows = TABLE.get("windows") or []
    macos = TABLE.get("macos")
    if args.list:
        for title, group in (("linux", linux), ("windows", windows),
                             ("macos", [macos] if macos else [])):
            print(f"{title}:")
            for v in group:
                print(f"  stratamoe-{v['slug']:<16} {v['backend']:<7} {v['label']}")
        return 0
    known = {v["slug"] for v in linux + windows} | ({macos["slug"]} if macos else set())
    if args.only and not set(args.only) <= known:
        raise SystemExit(f"no such variant: {', '.join(sorted(set(args.only) - known))}"
                         f"\nthe variants: {', '.join(sorted(known))}")

    def wanted(group: list) -> list:
        return [v for v in group if not args.only or v["slug"] in args.only]

    linux, windows = wanted(linux), wanted(windows)
    macs = wanted([macos]) if macos else []

    for path in [REPO / name for name in SOURCES] + [MODELS_NOTE, UNINSTALL]:
        if not path.is_file():
            raise SystemExit(f"missing source: {path}")

    dist = Path(args.dist)
    dist.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for variant in linux:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            stage(variant, root)
            deb = None if args.no_deb else build_deb(variant, root, dist)
            if deb:
                built.append(deb)
            built.append(build_tarball(variant, root, dist))
        formats = ["tar.gz"] + (["deb"] if deb else [])
        print(f"  stratamoe-{variant['slug']:<16} {variant['label']:<28}"
              f"({', '.join(formats)})")
    for variant in ([] if args.no_zip else windows):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            stage(variant, root)
            built.append(build_zip(variant, root, dist))
        print(f"  stratamoe-{variant['slug']:<16} {variant['label']:<28}(win64 zip)")
    for variant in ([] if args.no_mac else macs):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            stage(variant, root)
            built.append(build_macos(variant, root, dist))
        print(f"  stratamoe-{variant['slug']:<16} {variant['label']:<28}(macos)")
    checksums(built, dist)
    print(f"\n{len(built)} files in {dist}  ·  SHA256SUMS written")
    if not shutil.which("dpkg-deb"):
        print("  note: dpkg-deb is not installed, so only the tarballs were built")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
