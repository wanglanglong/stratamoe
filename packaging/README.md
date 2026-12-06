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
dist/stratamoe-amd-rocm_0.1.0_all.deb            dpkg -i ...
dist/stratamoe-amd-rocm-0.1.0.tar.gz             ./install.sh, or PREFIX=~/.local ./install.sh
dist/SHA256SUMS
```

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

## Changing the metadata

`variants.json` holds the version, the maintainer and the six variants. Set
`homepage` there before publishing so the `.deb` carries it.
