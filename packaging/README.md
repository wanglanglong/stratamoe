# Packages

`stratamoe` is one Python file, so a "package" here is not a compiled binary.
It is the same launcher plus a `backend.json` that says which engine this copy
starts -- which is the only thing that differs between a Radeon and a GeForce
install:

| package | vendor | backend | engine |
|---|---|---|---|
| `stratamoe-amd-rocm` | AMD | `hip` | PolyStrata's `strata-poly` (ROCm wheels) |
| `stratamoe-amd-vulkan` | AMD | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-intel-vulkan` | Intel | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-intel-sycl` | Intel | `sycl` | PolyStrata's `strata-poly` (Level Zero) |
| `stratamoe-nvidia-vulkan` | NVIDIA | `vulkan` | llama.cpp through the bundled easymoe |
| `stratamoe-nvidia-cuda` | NVIDIA | `cuda` | PolyStrata's `strata-poly` (CUDA) |

The launcher reads `share/stratamoe/backend.json` (written by the package), and
`$STRATAMOE_BACKEND` or `--backend` override it for one run. What each backend
actually needs is in the `requires` list in [`variants.json`](variants.json) and
in the `BACKEND.md` that ships inside the package.

## Build

```sh
python3 packaging/build.py --list            # the six variants
python3 packaging/build.py                   # all of them into dist/
python3 packaging/build.py amd-rocm          # one
```

Each variant produces:

```
dist/stratamoe-amd-rocm_0.3.0_all.deb             dpkg -i ...
dist/stratamoe-amd-rocm-0.3.0.tar.gz              ./install.sh, or PREFIX=~/.local ./install.sh
dist/stratamoe-amd-rocm-0.3.0-win64.zip           stratamoe.cmd, or install.ps1
dist/stratamoe-amd-rocm-0.3.0-macos.tar.gz        ./install.sh, or PREFIX=~/.local ./install.sh
dist/SHA256SUMS
```

`--no-deb`, `--no-zip` and `--no-mac` drop one format; the Linux tarballs
always build.

`dpkg-deb` is used when it is on `PATH`; without it the tarballs are still
built and the run says so. Nothing is compiled, so a package built here is the
same file on any machine.

## What is inside

```
usr/bin/stratamoe                    shim: finds the library, exports the backend file
usr/lib/stratamoe/stratamoe.py       the launcher
usr/lib/stratamoe/easymoe.py         the menu and terminal reader it is built on
usr/lib/stratamoe/easymoe_core.py    colours, the star field, the chat behind --url
usr/share/stratamoe/backend.json     which backend this package starts
usr/share/doc/stratamoe/             the README, and BACKEND.md for this variant
```

The engine is never bundled. A `hip`/`cuda`/`sycl` package drives the
PolyStrata install you already have (`$POLYSTRATA_HOME`, default
`~/polystrata`); the `vulkan` packages drive a `llama-server` built with Vulkan,
which easymoe plans and starts. `stratamoe doctor` in the menu reports which of
those it can see.

## Windows

Each variant also builds a `.zip` with the same three files, a `stratamoe.cmd`
that pins `STRATAMOE_BACKEND_FILE` to the `backend.json` beside it, and an
`install.ps1` that copies the tree under `%LOCALAPPDATA%\stratamoe` and adds it
to the user `PATH`:

```
stratamoe-amd-vulkan-0.3.0-win64/
  stratamoe.cmd                      shim: sets the backend file, runs python
  install.ps1                        copy + PATH, for the current user
  lib/stratamoe/                     the three .py files
  share/stratamoe/backend.json        which backend this package starts
  BACKEND.md                         what this variant needs, on Windows too
  README.md
```

Two limits are real rather than packaging details. Windows has no `termios`, so
there is no raw-mode menu there: the flags are the whole tool (`--list`,
`--harnesses`, `--dry-run`, `--session serve --model NAME`, `--set KEY=VALUE`).
And the `hip`/`cuda`/`sycl` start path is a POSIX install (`venv/bin/python`,
`env-amd.sh`, the `render` group for `/dev/kfd`), so on native Windows the
launcher stops with a message saying so — the Vulkan zips run `llama-server.exe`
there, and the engine variants want WSL with the matching Linux package.

Nothing here is cross-compiled: a zip is the same Python files, so it is
byte-identical in behaviour to the `.deb` apart from the backend it pins.

## macOS

Same three files, a POSIX `install.sh` and no readlink -f (BSD readlink has
none), as `stratamoe-<slug>-0.3.0-macos.tar.gz`. The menu is a raw-mode
terminal, so it works there unchanged -- macOS is a better citizen than Windows
in that respect.

What runs is the only real difference: the `vulkan` packages start
`llama-server`, so on a Mac that is the Metal build of llama.cpp; ROCm, CUDA
and Level Zero do not exist there, so the `hip`/`cuda`/`sycl` macOS archives
say so in their `BACKEND.md` and point at the llama.cpp package instead.

## Changing the metadata

`variants.json` holds the version, the maintainer and the six variants. Set
`homepage` there before publishing so the `.deb` carries it.
