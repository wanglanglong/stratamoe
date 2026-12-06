# Packages

`stratamoe` is one Python file, so a "package" here is not a compiled binary.
It is the same launcher plus a `backend.json` that says which backend and which
engine this copy starts -- the only thing that differs between a Radeon and a
GeForce install. Which backends a platform can offer *is* a real difference,
though, so the matrix is per platform rather than one list for all three.

## Linux

Six packages, one per vendor and backend. `hip`/`cuda`/`sycl` drive the
engine install you already have (`$STRATA_HOME`, default `~/strata`); the `vulkan` ones drive a `llama-server` built with Vulkan,
which the bundled easymoe plans and starts:

| package | vendor | backend | engine |
|---|---|---|---|
| `stratamoe-amd-rocm` | AMD | `hip` | `strata-poly` (ROCm wheels) |
| `stratamoe-amd-vulkan` | AMD | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-intel-vulkan` | Intel | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-intel-sycl` | Intel | `sycl` | `strata-poly` (Level Zero) |
| `stratamoe-nvidia-vulkan` | NVIDIA | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-nvidia-cuda` | NVIDIA | `cuda` | `strata-poly` (CUDA) |

Every package also carries an empty `models/` folder beside the launcher
(`lib/stratamoe/models`): put your `.gguf` files there and `stratamoe --list`
finds them, which is the whole setup. A `.deb` installs it under `/usr/lib`,
where root owns it; use a `PREFIX=~/.local` tarball install to keep it yours.

The launcher reads `share/stratamoe/backend.json` (written by the package), and
`$STRATAMOE_BACKEND` or `--backend` override it for one run. What each backend
actually needs is in the `requires` list in [`variants.json`](variants.json) and
in the `BACKEND.md` that ships inside the package.

## Windows

Windows has no engine install to drive: `strata-poly` is built for a POSIX
tree (`venv/bin/python`, `env-amd.sh`, the `render` group for `/dev/kfd`), so a
`hip`/`cuda`/`sycl` start cannot run natively there. The six names still ship --
and each one is genuinely that backend -- because the zip pins **llama.cpp** for
it instead: a real `llama-server.exe`, the same planner, the same port, no WSL.

| package | backend | llama.cpp build to put on `PATH` |
|---|---|---|
| `stratamoe-amd-rocm` | `hip` | `llama-b*-bin-win-rocm-*-x64.zip` (older releases: `-bin-win-hip-radeon-x64`) |
| `stratamoe-amd-vulkan` | `vulkan` | `llama-b*-bin-win-vulkan-x64.zip` |
| `stratamoe-intel-vulkan` | `vulkan` | `llama-b*-bin-win-vulkan-x64.zip` |
| `stratamoe-intel-sycl` | `sycl` | `llama-b*-bin-win-sycl-x64.zip` |
| `stratamoe-nvidia-vulkan` | `vulkan` | `llama-b*-bin-win-vulkan-x64.zip` |
| `stratamoe-nvidia-cuda` | `cuda` | `llama-b*-bin-win-cuda-12.4-x64.zip` plus `cudart-llama-bin-win-cuda-12.4-x64.zip` |

So `stratamoe-nvidia-cuda-<version>-win64.zip` is the CUDA one on Windows too:
it is the engine behind the name that changes, not the name. `--backend vulkan`
works on any of the zips if the Vulkan build is the one you have, and
`--backend hip` still means the engine's HIP build (POSIX only).

Each zip carries a `stratamoe.cmd` that pins `STRATAMOE_BACKEND_FILE` to the
`backend.json` beside it, and an `install.ps1` that copies the tree under
`%LOCALAPPDATA%\stratamoe` and adds it to the user `PATH`:

```
stratamoe-nvidia-cuda-0.2.0-win64/
  stratamoe.cmd                      shim: sets the backend file, runs python
  install.ps1                        copy + PATH, for the current user
  uninstall.ps1                      off PATH, then remove (keeps .gguf files)
  lib/stratamoe/                     the three .py files
  lib/stratamoe/models/              drop the .gguf in here
  share/stratamoe/backend.json        cuda, through llama.cpp
  BACKEND.md                         what this variant needs, on Windows too
  README.md
```

One limit is real rather than a packaging detail: Windows has no `termios`, so
there is no raw-mode menu there. The flags are the whole tool (`--list`,
`--harnesses`, `--dry-run`, `--session serve --model NAME`, `--set KEY=VALUE`).

## macOS

One archive, `stratamoe-0.2.0-macos.tar.gz`, because the backend is not a choice
on a Mac: macOS has no ROCm, no CUDA and no Level Zero, and llama.cpp reaches
the Apple GPU through Metal. The package pins `metal` and starts llama.cpp's
Metal `llama-server` (`brew install llama.cpp`, or the `bin-macos-arm64` release
zip), on Apple Silicon and Intel alike.

The tree is the Windows one with a POSIX `install.sh` in place of the `.cmd`
and `uninstall.sh` in place of the `.ps1` (and no `readlink -f`, which BSD
`readlink` does not have). The menu is a raw-mode terminal, so it works there
unchanged.

## Build

```sh
python3 packaging/build.py --list            # the matrix, per platform
python3 packaging/build.py                   # all of it into dist/
python3 packaging/build.py amd-rocm          # the Linux and Windows amd-rocm
```

```
dist/stratamoe-amd-rocm_0.2.0_all.deb             dpkg -i ...            (Linux)
dist/stratamoe-amd-rocm-0.2.0.tar.gz              ./install.sh           (Linux)
dist/stratamoe-amd-rocm-0.2.0-win64.zip           stratamoe.cmd          (Windows)
dist/stratamoe-0.2.0-macos.tar.gz                 ./install.sh           (macOS, once)
dist/SHA256SUMS
```

`--no-deb`, `--no-zip` and `--no-mac` drop one platform; the Linux tarballs
always build. `dpkg-deb` is used when it is on `PATH`; without it the tarballs
are still built and the run says so. Nothing is compiled, so a package built
here is the same file on any machine.

## What is inside

```
usr/bin/stratamoe                    shim: finds the library, exports the backend file
usr/bin/stratamoe-uninstall          removes this install again
usr/lib/stratamoe/stratamoe.py       the launcher
usr/lib/stratamoe/easymoe.py         the menu and terminal reader it is built on
usr/lib/stratamoe/easymoe_core.py    colours, the star field, the chat behind --url
usr/lib/stratamoe/models/            where the .gguf files go
usr/share/stratamoe/backend.json     which backend and engine this package starts
usr/share/doc/stratamoe/             the README, and BACKEND.md for this variant
```

The engine is never bundled.

## Changing the metadata

`variants.json` holds the version, the maintainer, the six Linux variants, the
six Windows ones and the macOS archive. Set `homepage` there before publishing
so the `.deb` carries it.
