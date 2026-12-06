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
`.tar.gz` with an `install.sh` for everything else, and a `SHA256SUMS` over what
was built. `dpkg-deb` is used when it is installed; the tarballs always build."""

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
SOURCES = ("stratamoe.py", "stratamoe_ui.py", "stratamoe_core.py")
# shipped inside every package: the folder a model goes in, and a note saying so
MODELS_NOTE = REPO / "models" / "PUT-MODELS-HERE.txt"
# the uninstaller: one POSIX script for the tarballs and the .deb, a .ps1 for
# the zips, because dpkg and PowerShell need a different kind of goodbye
UNINSTALL = REPO / "uninstall.sh"
TABLE = json.loads((HERE / "variants.json").read_text(encoding="utf-8"))

SHIM = """#!/bin/sh
# {package} -- stratamoe, pinned to {label}
#
# Three standard-library files: the launcher, its menu and the chat behind it.
# The backend this copy starts is in share/stratamoe/backend.json beside it; the
# engine itself comes from the engine install ($STRATA_HOME, default ~/strata)
# and is never bundled. `stratamoe --backend NAME` overrides the package for one
# run.
set -e
self=$(readlink -f "$0")
lib=${{self%%/bin/*}}/lib/stratamoe
: "${{STRATAMOE_BACKEND_FILE:=$lib/../../share/stratamoe/backend.json}}"
export STRATAMOE_BACKEND_FILE
exec python3 "$lib/stratamoe.py" "$@"
"""

# The engine half of both POSIX installers: fetch PolyStrata's engine when this
# machine has none, leave an install that is already there alone. It is appended
# to the Linux and the macOS installer, with @BACKEND_JSON@ the path to this
# package's backend.json inside the unpacked archive.
ENGINE_INSTALL = """
# ---------------------------------------------------------------- the engine
# The backend this package pins, so setup builds the engine stratamoe will drive.
backend=$(grep '"backend"' "$here/@BACKEND_JSON@" | head -n 1 | cut -d'"' -f4)

# A finished install: the server stratamoe runs, the env the engine's setup
# made for it, and the run config that setup writes once the engine is built and
# a model is prepared. Its setup makes .venv first and compiles later, so a
# checkout that stopped half-way has the first two and none of the configs; that
# one is finished by running setup again, not skipped.
engine_ready() {
	[ -f "$1/terminal/serve/server.py" ] && [ -x "$1/terminal/.venv/bin/python" ] &&
		ls "$1"/terminal/strata-*.json >/dev/null 2>&1
}

# Where stratamoe looks, in its order: $STRATA_HOME (or the older
# $POLYSTRATA_HOME), else the first of these home folders that holds an engine.
engine_root=${STRATA_HOME:-${POLYSTRATA_HOME:-}}
if [ -z "$engine_root" ]; then
	for candidate in "$HOME/strata" "$HOME/polystrata" "$HOME/PolyStrata"; do
		if engine_ready "$candidate"; then
			engine_root=$candidate
			break
		fi
	done
fi
[ -n "$engine_root" ] || engine_root=$HOME/strata

if engine_ready "$engine_root"; then
	echo "the strata engine is already installed: $engine_root"
	echo "start it with: stratamoe"
	exit 0
fi

if [ -e "$engine_root" ] && [ ! -f "$engine_root/setup.sh" ]; then
	echo "install.sh: $engine_root is not a PolyStrata checkout." >&2
	echo "  move it aside, or point STRATA_HOME at where the engine should go." >&2
	exit 1
fi

echo "no strata engine at $engine_root: installing PolyStrata's"
if [ ! -f "$engine_root/setup.sh" ]; then
	command -v git >/dev/null 2>&1 || {
		echo "install.sh: git is needed to fetch PolyStrata (install git first)." >&2
		exit 1
	}
	git clone --depth 1 https://github.com/simplexai-labs/PolyStrata.git "$engine_root"
fi

cd "$engine_root"
# The engine's setup asks for this opt-in on gfx101X (RX 5500, Radeon Pro
# 5500M) and ignores it on every other GPU.
if [ "$backend" = hip ]; then
	STRATA_EXPERIMENTAL_GFX1012=1
	export STRATA_EXPERIMENTAL_GFX1012
fi
# setup installs the engine and a model, and leaves starting it to stratamoe.
# Its own flags pass through, so a model that fits this machine can be named
# here (`--family tiel`, `--model UD-IQ3_XXS`, ...).
if [ -n "$backend" ]; then
	./setup.sh --backend "$backend" --yes --no-start "$@"
else
	./setup.sh --yes --no-start "$@"
fi

echo
echo "the engine is at $engine_root -- start it with: stratamoe"
"""

INSTALL = """#!/bin/sh
# Install stratamoe into a prefix, and the engine it drives with it.
#
# stratamoe runs one engine: PolyStrata's own build, compiled for one vendor's
# backend. With no engine install under $STRATA_HOME (default ~/strata) this
# fetches PolyStrata there and runs the engine's own setup.sh with this
# package's backend from backend.json; an engine already installed is left
# exactly as it is.
#
#     ./install.sh                          # /usr/local
#     PREFIX=$HOME/.local ./install.sh      # no sudo
#     STRATA_HOME=/opt/strata ./install.sh  # engine somewhere else
#     ./install.sh --family tiel            # ...and any setup.sh flag, like a
#                                           # model that fits less RAM
#     STRATAMOE_SKIP_ENGINE=1 ./install.sh  # stratamoe only
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
prefix=${PREFIX:-/usr/local}
engine_only=0
[ "${1:-}" = "--engine-only" ] && { engine_only=1; shift; }

if [ "$engine_only" = 0 ]; then
	install -d "$prefix/bin" "$prefix/lib" "$prefix/share"
	cp -a usr/lib/stratamoe "$prefix/lib/"
	cp -a usr/share/stratamoe "$prefix/share/"
	install -m 755 usr/bin/stratamoe "$prefix/bin/stratamoe"
	install -m 755 uninstall.sh "$prefix/bin/stratamoe-uninstall"
	echo "stratamoe installed: $prefix/bin/stratamoe"
	echo "to remove it again: $prefix/bin/stratamoe-uninstall --purge"

	[ "${STRATAMOE_SKIP_ENGINE:-0}" = 1 ] && exit 0

	# sudo makes the prefix root's, but the engine lives in the user's home and
	# has to stay theirs: hand that half to the user who ran it, with their HOME.
	if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
		exec sudo -u "$SUDO_USER" -H env "STRATA_HOME=${STRATA_HOME:-}" sh "$here/install.sh" --engine-only "$@"
	fi
fi
""" + ENGINE_INSTALL.replace("@BACKEND_JSON@",
                             "usr/share/stratamoe/backend.json")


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
        "label": variant["label"],
        "env": variant.get("env") or {},
        "requires": variant.get("requires") or [],
    }, indent=1) + "\n"


def engine_doc(variant: dict, deb: bool) -> str:
    """The BACKEND.md paragraph about the engine the installer makes."""
    text = (
        "## Getting the engine\n\n"
        "With no engine install, `install.sh` fetches PolyStrata into `$STRATA_HOME`\n"
        "(default `~/strata`) and runs the engine's own setup for this package's\n"
        f"backend (`--backend {variant['backend']}`). That compiles the engine for the\n"
        "card and installs a model; `stratamoe` starts it.\n\n"
    )
    if deb:
        text += (
            "A `.deb` install writes only this package, so there the same setup runs\n"
            f"by hand: `setup.sh --backend {variant['backend']}` in a PolyStrata\n"
            "checkout.\n\n"
        )
    return text


def doc(variant: dict, engine: str = "linux") -> str:
    """The BACKEND.md shipped with this package: what it needs, how it gets its
    engine (`engine="none"` leaves that out, as the Windows zip's own text
    covers it), where models go, how to remove it."""
    needs = "\n".join(f"  - {line}" for line in variant.get("requires") or [])
    getting = ""
    if engine == "linux":
        getting = engine_doc(variant, deb=True)
    elif engine == "mac":
        getting = engine_doc(variant, deb=False)
    return (
        f"# stratamoe-{variant['slug']}\n\n"
        f"{variant['label']}\n\n"
        f"{variant['blurb']}\n\n"
        f"This package pins the launcher to `{variant['backend']}` "
        f"and runs the strata engine on this vendor's hardware; "
        f"`stratamoe --backend auto` or "
        f"`STRATAMOE_BACKEND=<name>` changes it for one run.\n\n"
        f"## What it needs\n\n{needs}\n\n{getting}"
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
                f" {variant['backend']} build of the strata engine.", 
        " .",
        " It needs an engine install built for the same backend;",
        " `stratamoe doctor` says what is missing.",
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
    "This zip pins `{backend}`. The engine is the one PolyStrata's setup installs\n"
    "on Windows: `START-HERE.bat` (or `python setup.py`) puts it in `terminal/`\n"
    "with its own `.venv`, takes the ready-made CUDA build or compiles one, and\n"
    "writes the model's config. On an AMD card setup compiles the HIP build from\n"
    "TheRock's wheels instead. Set `STRATA_HOME` when the engine is not at\n"
    "`~/strata` or `~/PolyStrata`; `stratamoe doctor` says which path it used and\n"
    "what is missing.\n"
)


def win_doc(variant: dict) -> str:
    return doc(variant, engine="none") + "\n" + WIN_COMMON.format(backend=variant["backend"])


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
# install @PACKAGE@ into a prefix, and the Metal engine with it; POSIX sh and
# python3, so a Mac is fine.
#
#     ./install.sh                         # /usr/local
#     PREFIX=$HOME/.local ./install.sh
#     ./install.sh --family tiel           # ...and any setup.sh flag
#     STRATAMOE_SKIP_ENGINE=1 ./install.sh
set -e
prefix=${PREFIX:-/usr/local}
here=$(cd "$(dirname "$0")" && pwd)
engine_only=0
[ "${1:-}" = "--engine-only" ] && { engine_only=1; shift; }

if [ "$engine_only" = 0 ]; then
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

	[ "${STRATAMOE_SKIP_ENGINE:-0}" = 1 ] && exit 0

	# sudo makes the prefix root's, but the engine lives in the user's home and
	# has to stay theirs: hand that half to the user who ran it, with their HOME.
	if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
		exec sudo -u "$SUDO_USER" -H env "STRATA_HOME=${STRATA_HOME:-}" sh "$here/install.sh" --engine-only "$@"
	fi
fi
""" + ENGINE_INSTALL.replace("@BACKEND_JSON@", "share/stratamoe/backend.json")

MAC_COMMON = (
    "## macOS\n\n"
    "Unpack and run `./install.sh` (or `PREFIX=$HOME/.local ./install.sh`): it is\n"
    "POSIX sh and needs nothing but `python3`, 3.9 or newer. The menu is a raw-mode\n"
    "terminal, so it behaves exactly as it does on Linux.\n\n"
    "One archive covers every Apple Silicon Mac: the engine's own setup builds\n"
    "the Metal engine there (`./setup.sh` in the PolyStrata folder; macOS 15 or\n"
    "newer) and writes the model configs. Intel Macs cannot run it. Set\n"
    "`STRATA_HOME` when the engine is not at `~/strata` or `~/PolyStrata`.\n"
)


def mac_doc(variant: dict) -> str:
    return doc(variant, engine="mac") + "\n" + MAC_COMMON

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
    ap.add_argument("--no-mac", action="store_true", help="skip the macOS archive")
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
