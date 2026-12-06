# Packages

`stratamoe` is one Python file, so a "package" here is not a compiled binary.
It is the same launcher plus a `backend.json` that says which engine build this
copy drives -- the only thing that differs between a Radeon and a GeForce
install.

## Linux

Three packages, one per vendor. All of them drive the one engine, `strata-poly`,
from the engine install you already have (`$STRATA_HOME`, default `~/strata`):

| package | vendor | backend | engine |
|---|---|---|---|
| `stratamoe-amd-rocm` | AMD | `hip` | `strata-poly` (ROCm wheels) |
| `stratamoe-intel-sycl` | Intel | `sycl` | `strata-poly` (Level Zero) |
| `stratamoe-nvidia-cuda` | NVIDIA | `cuda` | `strata-poly` (CUDA) |

Every package also carries an empty `models/` folder beside the launcher
(`lib/stratamoe/models`): put your `.gguf` files there and `stratamoe --list`
finds them, which is the whole setup. A `.deb` installs it under `/usr/lib`,
where root owns it, so there the launcher uses `~/.local/share/stratamoe/models`
instead, made on the first run.

The launcher reads `share/stratamoe/backend.json` (written by the package), and
`$STRATAMOE_BACKEND` or `--backend` override it for one run. What each backend
actually needs is in the `requires` list in [`variants.json`](variants.json) and
in the `BACKEND.md` that ships inside the package.

The engine is never bundled, and it is the only engine: there is no Vulkan
variant, no bundled `llama-server`, and nothing that runs on a machine without
an engine install. `stratamoe` says so and stops when it cannot find one.

The zips and the macOS archive that 0.2.x shipped under the same names are gone
with that second engine: `strata-poly` starts from a POSIX engine install
(`venv/bin/python`, `env-amd.sh`, the `render` group for `/dev/kfd`), so there
is nothing honest to put in a `.zip` or a `.dmg`-shaped tar.

## What is inside

```
usr/bin/stratamoe                    shim: finds the library, exports the backend file
usr/bin/stratamoe-uninstall          removes this install again
usr/lib/stratamoe/stratamoe.py       the launcher
usr/lib/stratamoe/stratamoe_ui.py    the menu and terminal reader it is built on
usr/lib/stratamoe/stratamoe_core.py  colours, the star field, the chat behind --url
usr/lib/stratamoe/models/            where the .gguf files go
usr/share/stratamoe/backend.json     which backend and engine this package starts
usr/share/doc/stratamoe/             the README, and BACKEND.md for this variant
```

Three standard-library files, no dependencies beyond `python3` (3.9+). The
engine is not among them.

## Build

```sh
python3 packaging/build.py --list            # the matrix
python3 packaging/build.py                   # all of it into dist/
python3 packaging/build.py amd-rocm          # just this one
```

```
dist/stratamoe-amd-rocm_0.3.0_all.deb      dpkg -i ...       (Linux)
dist/stratamoe-amd-rocm-0.3.0.tar.gz       ./install.sh      (Linux)
dist/SHA256SUMS
```

`--no-deb` builds the tarballs only; they always build. `dpkg-deb` is used when
it is on `PATH`; without it the tarballs are still built and the run says so.
Nothing is compiled, so a package built here is the same file on any machine.

## Changing the metadata

`variants.json` holds the version, the maintainer and the three Linux variants.
Set `homepage` there before publishing so the `.deb` carries it.
