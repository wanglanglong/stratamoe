#!/usr/bin/env python3
"""stratamoe -- a menu in front of the strata engine.

Type `stratamoe`, pick the installed model, poke the settings, press enter. The
engine starts on the card its own setup configured -- same executable,
same expert profile -- with the context, the KV format, the speculation window
and the thread count you see on the screen. Then the session you picked talks to
it: `pi` (the engine's model entry is rewritten with the reply ceiling you
chose, so a tool call is no longer cut off at pi's 16k default), `chat` or
`files` (easymoe's terminal chat and tools, pointed at the engine with
`--url`), or `serve` (the OpenAI/Anthropic API left up).

The models are the ones the engine's setup installed -- every
`terminal/strata-*.json` beside its own configs -- plus every GGUF in the
`models/` folder beside this file, or after a system-wide install in this
user's `~/.local/share/stratamoe/models` (and under `$STRATAMOE_MODELS`, a
`:`-separated list), split sets counted once, biggest first. A GGUF in
`models/` has no config of its own, so one is built for it from an installed
model: same engine, same library dirs,
same tuned KV and speculation flags, plus the file itself. The expert profile is
left out, because it is a measurement of the quant it was written for. A start
writes a copy of the chosen model's config under
`~/.local/share/stratamoe/configs` with your settings in its argv, so nothing
the engine wrote is edited and `./start-amd.sh` keeps working exactly as before.

The `settings` screen is the launcher's own numbers -- context, reply ceiling,
sampling, threads, port, the session and the sandbox for `files`, and the
server's idle-unload, lazy load, API monitor, strict model and offline switches.
`x` opens the engine screen: the knobs the engine's tuning lives in (KV format,
whole-window KV, the speculative window and its lookup, expert swaps, the VRAM
reserve, RAM for the experts, the prompt batch and the prompt cache). Every row
is a real flag of `strata-poly` or of `serve/server.py`; the flags a start would
use are printed above the hint line, `p` prints the whole argv, `d` is the
doctor (what is installed, what is answering, where the log is) and `a` asks one
question and quit.

    stratamoe                  interactive menu
    stratamoe --list           print the installed models, then exit
    stratamoe --session pi --model qwen4 --max 32768
    stratamoe --attach http://127.0.0.1:8080 --session chat --ask "hi"
    stratamoe --harnesses               # the agents it knows, and how each connects
    stratamoe --session harness --harness qwen   # start the engine, hand over
    stratamoe --set idle=900 --set kv=q4_0 --dry-run

`max tokens` is the reply ceiling: 32768 by default, 0 for "whatever the
context leaves". pi caps every request at its model entry's `maxTokens`, and
an entry without one gets 16384 -- which is the 16k a large `write` tool call
runs into. This menu writes the number you pick into `~/.pi/agent/models.json`
before pi starts, and hands it to easymoe's chat as `--max`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error as urlerror
import urllib.request as urlrequest
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import easymoe_core as me  # noqa: E402  colours, sizes, the stars, and the chat behind --url
import easymoe as menu  # noqa: E402  the raw terminal reader the menu is built on

# The engine's own install-root variable: the current spelling first, the
# older one kept so an install that already exists still resolves.
HOME_ENV = ("STRATA_HOME", "POLYSTRATA_HOME")


def engine_root() -> Path:
    """Where the engine lives: `$STRATA_HOME`, then its older spelling, then
    whichever of `~/strata` and the directory that spelling names is installed."""
    for candidate in (os.environ.get(HOME_ENV[0]), os.environ.get(HOME_ENV[1])):
        if candidate:
            return Path(candidate).expanduser()
    # HOME_ENV[1] is `<NAME>_HOME`, and NAME is also the directory an install
    # made before `$STRATA_HOME` existed put itself in
    legacy_dir = HOME_ENV[1].removesuffix("_HOME").lower()
    for name in ("strata", legacy_dir):
        if (HOME / name).is_dir():
            return HOME / name
    return HOME / "strata"


ROOT = engine_root()
TERMINAL = ROOT / "terminal"
SERVER = TERMINAL / "serve" / "server.py"
ENV_SH = ROOT / "env-amd.sh"
VERSION = "0.2.1"
VENV_PY = TERMINAL / ".venv" / "bin" / "python"
# The folder this copy was installed into. `models/` below it is where a GGUF
# goes, so setting up is: unpack, drop the file in, run stratamoe.
INSTALL = Path(__file__).resolve().parent
EASYMOE = INSTALL / "easymoe.py"
PI_CONFIG = HOME / ".pi" / "agent" / "models.json"
STATE = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local" / "share") / "stratamoe"
CONFIG_PATH = STATE / "config.json"
# A package installed system-wide (`/usr/lib/stratamoe` after `dpkg -i`) is
# root's, so nobody else can drop a file in the `models/` beside it. There the
# folder is this user's own, seeded with the same note, so "put your .gguf in
# this folder" stays true for a `.deb` install too.
USER_MODELS = STATE / "models"
MODELS = INSTALL / "models" if os.access(INSTALL, os.W_OK) else USER_MODELS
MODELS_NOTE = "PUT-MODELS-HERE.txt"

# Which engine a start runs on. The engine compiles `strata-poly` for one GPU
# family at a time -- AMD's ROCm/HIP wheels, NVIDIA's CUDA, Intel's Level Zero
# (SYCL) -- and a start drives whichever of those the install is. `vulkan` is
# the portable one: strata-poly has no Vulkan build for text, so the same menu
# runs the same file through llama.cpp instead, placed by the bundled easymoe.
BACKENDS = {
    "auto": {"label": "", "engine": "strata-poly", "env": {}},
    "hip": {"label": "AMD ROCm (HIP)", "engine": "strata-poly",
            # the engine's setup asks for this opt-in on gfx101X; harmless elsewhere
            "env": {"STRATA_EXPERIMENTAL_GFX1012": "1"}},
    "cuda": {"label": "NVIDIA CUDA", "engine": "strata-poly", "env": {}},
    "sycl": {"label": "Intel Arc (Level Zero)", "engine": "strata-poly", "env": {}},
    "vulkan": {"label": "Vulkan", "engine": "llama.cpp", "env": {}},
    # macOS: no ROCm, no CUDA, no Level Zero, and llama.cpp reaches the Apple
    # GPU through Metal, so that is the whole engine on a Mac.
    "metal": {"label": "Apple Metal", "engine": "llama.cpp", "env": {}},
}
BACKEND_FILE = Path("/usr/share/stratamoe/backend.json")
_ACTIVE_BACKEND = "auto"

# easymoe's block letters, plus the two this name needs
FONT = dict(menu.FONT)
FONT.update({
    "T": ["█▀▀▀█", "  █  ", "  ▀  "],
    "R": ["█▀▀█ ", "█▄▄▀ ", "▀  ▀ "],
})

CTX_CHOICES = [8192, 16384, 32768, 65536]
# the rungs above 64k are added per model, up to the file's own ceiling
CTX_LADDER = [8192, 16384, 32768, 65536, 131072, 262144, 524288]
_CTX_INFO: dict[str, tuple[int, float]] = {}
MAX_CHOICES = [0, 8192, 16384, 32768, 49152, 65536]
SESSION_CHOICES = ["pi", "chat", "files", "serve", "harness"]
SESSION_HELP = {
    "pi": "coding agent, reply ceiling above 16k",
    "chat": "easymoe's terminal chat",
    "files": "chat + ls/read/grep/write/run here",
    "serve": "leave the API up",
    "harness": "start the API, hand over",
}
DEFAULT_HARNESS = "claude"


def harness_label(name: str) -> str:
    spec = me.harness_spec(name)
    return spec.get("label") or name or DEFAULT_HARNESS


def harness_note(name: str, session: str = "") -> str:
    """What picking this one would do, said in the row itself.

    A harness that cannot be started from here says so: no point in handing a
    GUI the terminal it does not read.
    """
    spec = me.harness_spec(name)
    if not spec:
        return "unknown: --harnesses lists them"
    kind = spec.get("kind", "cli")
    if kind == "sdk":
        return "a snippet: ⏎ prints how to point it here"
    if kind == "manual":
        return "set the endpoint in its own settings"
    command = spec.get("command") or []
    if command and not (shutil.which(command[0])
                        or Path(command[0]).expanduser().is_file()):
        return f"{command[0]} is not on PATH"
    return ("starts it against this endpoint" if session == "harness"
            else "used when session is harness")
IDLE_CHOICES = [0, 300, 900, 1800, 3600]
KV_CHOICES = ["q8_0", "fp16", "q4_0"]
WINDOW_CHOICES = [1, 4, 8, 12, 16]
LOOKUP_CHOICES = [0, 3, 8]
SWAP_CHOICES = [0, 16, 64, 128]
VRAM_CHOICES = [0, 256, 512, 1024]
RAM_CHOICES = [0, -1, 1024, 2048, 4096]
PROMPT_BATCH_CHOICES = [256, 512, 1024, 2048]
PROMPT_CACHE_CHOICES = [0, 2, 4, 6, 8]
BOOL_FIELDS = {
    "approvals": "yolo",
    "lazy load": "lazy",
    "api monitor": "monitor",
    "strict model": "strict",
    "offline": "offline",
    "kv whole": "kv_whole",
    "gpu experts": "gpu_experts",
}
BARE_FLAGS = {"--kv-whole", "--no-gpu-experts"}
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def splash() -> str:
    """STRATA MOE in the same block letters easymoe's banner uses."""
    word = "STRATA MOE"
    return "\n".join(" ".join(FONT[ch][row] for ch in word) for row in range(3))


def idle_text(seconds: int) -> str:
    if seconds <= 0:
        return "never"
    if seconds < 120:
        return f"{seconds} s"
    minutes = seconds // 60
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h"


def ram_text(mib: int) -> str:
    if mib == 0:
        return "auto"
    return "all of it" if mib < 0 else f"{mib} MiB"


# ---------------------------------------------------------------- backends

def package_pin() -> dict:
    """The `backend.json` of the package that installed this copy.

    Each package writes `share/stratamoe/backend.json` beside the source, so
    `stratamoe-amd-rocm` and `stratamoe-amd-vulkan` are not the same file with
    two names. A plain checkout has no such file and stays `auto`.
    """
    path = Path(os.environ.get("STRATAMOE_BACKEND_FILE") or BACKEND_FILE).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def backend_from_file() -> str:
    return str(package_pin().get("backend") or "").strip().lower()


def backend_engine(name: str | None = None) -> str:
    """Which engine a backend runs here: the package may pin a different one.

    On Linux the backend and the engine are the same choice -- `hip` means
    the engine's ROCm build. On Windows nothing of it starts natively,
    so the `cuda`/`hip`/`sycl` zips run llama.cpp's `llama-server.exe` built for
    that backend instead. A package therefore carries both, and its `engine`
    applies only to the backend it pins: `--backend hip` on a CUDA zip still
    means the engine's HIP build.
    """
    name = name or backend_name()
    pin = package_pin()
    pinned = str(pin.get("backend") or "").strip().lower()
    engine = str(pin.get("engine") or "").strip()
    if pinned == name and engine in ("strata-poly", "llama.cpp"):
        return engine
    return BACKENDS[name]["engine"]


def set_backend(name: str | None) -> str:
    """Pin the backend for this run: --backend, then $STRATAMOE_BACKEND, then the package."""
    global _ACTIVE_BACKEND
    for candidate in (name, os.environ.get("STRATAMOE_BACKEND"), backend_from_file()):
        back = (candidate or "").strip().lower()
        if back in BACKENDS:
            _ACTIVE_BACKEND = back
            return back
    _ACTIVE_BACKEND = "auto"
    return "auto"


def backend_name() -> str:
    return _ACTIVE_BACKEND if _ACTIVE_BACKEND in BACKENDS else "auto"


def backend_short() -> str:
    """A few words for the banner line, where the label above is too long."""
    name = backend_name()
    if name == "auto":
        return "the strata engine"
    if backend_engine(name) == "llama.cpp":
        return BACKENDS[name]["label"] + " · llama.cpp"
    return "strata · " + name.upper()


def backend_label() -> str:
    """What the splash promises the engine is, honest about which one runs."""
    name = backend_name()
    if name == "auto":
        return "the strata engine, as this install built it"
    if backend_engine(name) == "llama.cpp":
        return f"llama.cpp · {BACKENDS[name]['label']}, placed by easymoe"
    return "strata · " + BACKENDS[name]["label"]


# ---------------------------------------------------------------- the engine

def model_dirs() -> list[Path]:
    """The folders searched for plain GGUFs: `$STRATAMOE_MODELS`, then the one
    a GGUF goes in, then any of that folder's other homes, then `~/models` for
    a setup made before it.

    The engine's own install is scanned separately, through the configs its
    setup wrote; these are the files that have no config yet.
    """
    dirs: list[Path] = []
    for piece in (os.environ.get("STRATAMOE_MODELS") or "").split(os.pathsep):
        if piece.strip():
            dirs.append(Path(piece.strip()).expanduser())
    dirs.append(MODELS)
    # a system-wide install reads both: the user's folder, and the root-owned
    # `models/` beside the launcher if anyone put a file there with sudo
    dirs.append(INSTALL / "models")
    dirs.append(USER_MODELS)
    dirs.append(HOME / "models")
    out: list[Path] = []
    for d in dirs:
        if d.is_dir() and d not in out:
            out.append(d)
    return out


def _seed_models_note(folder: Path) -> None:
    """A folder made for the user gets the note the package ships beside it."""
    note = folder / MODELS_NOTE
    source = INSTALL / "models" / MODELS_NOTE
    if note.exists() or note == source or not source.is_file():
        return
    try:
        note.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError:
        pass


def models_dir() -> Path:
    """Where a new GGUF goes, creating the folder when it is not there yet.

    `models/` beside the launcher is the one place, so a package that was just
    unpacked needs no setup at all; under a system-wide install
    (`/usr/lib/stratamoe`, root's) it is `~/.local/share/stratamoe/models`
    instead, made on the first run and holding the same note. `~/models` is the
    last resort if neither can be written.
    """
    for candidate in (MODELS, HOME / "models"):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(candidate, os.W_OK):
            _seed_models_note(candidate)
            return candidate
    return MODELS


def _meta_int(meta: dict, suffix: str) -> int | None:
    """A GGUF scalar by its name after the architecture, e.g. block_count."""
    for key, value in meta.items():
        if key == suffix or key.endswith("." + suffix):
            if isinstance(value, list):
                values = [int(v) for v in value if isinstance(v, (int, float))]
                return max(values) if values else None
            if isinstance(value, (int, float)):
                return int(value)
    return None


def ctx_info(model: dict) -> tuple[int, float]:
    """(the window this model was trained for, f16 KV bytes per token).

    The engine's `--max-context` is a choice, not a ceiling: the file itself
    says what it can hold (`<arch>.context_length`) and how big the attention
    caches are, which is what decides whether the window fits the card. Both
    are cached per file -- a redraw must not re-read a 25 GB header.
    """
    key = str(model.get("path") or "")
    cached = _CTX_INFO.get(key)
    if cached is not None:
        return cached
    cap, per_token = 0, 0.0
    path = model.get("path")
    if path is not None:
        try:
            meta = me.GGUF(Path(path)).meta
        except (OSError, ValueError, me.GGUFError):
            meta = {}
        try:
            cap = max((int(v) for k, v in meta.items()
                       if k.endswith("context_length")), default=0)
        except (TypeError, ValueError):
            cap = 0
        layers = _meta_int(meta, "block_count") or 0
        embed = _meta_int(meta, "embedding_length") or 0
        heads = _meta_int(meta, "attention.head_count") or 0
        kv_heads = _meta_int(meta, "attention.head_count_kv") or heads
        if layers and embed and heads and kv_heads:
            per_token = 2 * layers * kv_heads * (embed // heads) * 2      # K and V, f16
    info = (cap or int(model.get("ctx") or 65536), per_token)
    _CTX_INFO[key] = info
    return info


def ctx_cap(model: dict) -> int:
    return ctx_info(model)[0]


def ctx_choices(model: dict) -> list[int]:
    """Every rung from 8k to this model's own ceiling, the ceiling last."""
    cap = ctx_cap(model)
    out = [n for n in CTX_LADDER if n < cap] + [cap]
    base = int(model.get("ctx") or 0)
    if 0 < base < cap:
        out.append(base)
    return sorted(set(out))


def ctx_note(model: dict, ctx: int, kv: str) -> str:
    """The row's note: the ceiling, and what this window costs in the card."""
    cap, per_token = ctx_info(model)
    bits = [f"up to {cap}: this model's own ceiling"]
    scale = {"q8_0": 0.53, "q4_0": 0.28}.get(str(kv), 1.0)
    if per_token:
        bits.append(f"KV ~{me.human(int(per_token * ctx * scale))} here")
    return "  ·  ".join(bits)


def engine_models() -> list[dict]:
    """Every model this launcher offers, biggest first.

    The installed ones come from the engine's own `strata-*.json` configs, so
    the engine, tokenizer, expert profile and tuned flags are all the machine's
    own measurements. The rest are GGUFs found under `model_dirs()`, each given
    a config built from the first installed model's engine.
    """
    found = _installed_models()
    found.extend(_folder_models(found))
    found.sort(key=lambda m: -m["bytes"])
    return found


def _installed_models() -> list[dict]:
    """The engine's installed models, one row per `strata-*.json` config."""
    found: list[dict] = []
    for path in sorted(TERMINAL.glob("strata-*.json")):
        if path.name.endswith(".bak"):
            continue
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        args = [str(a) for a in cfg.get("args") or []]
        if "--model" not in args[:-1]:
            continue
        gguf = Path(args[args.index("--model") + 1])
        if not gguf.is_file():
            continue                    # an uninstalled model keeps its config until setup removes it
        size = 0
        for shard in gguf.parent.glob("*.gguf"):
            try:
                size += shard.stat().st_size
            except OSError:
                pass
        name = str(cfg.get("model_name") or gguf.stem)
        found.append({
            "name": name,
            "title": str(cfg.get("display_name") or name),
            "arch": str(cfg.get("arch") or ""),
            "config": cfg,
            "config_path": path,
            "slug": path.name,
            "source": None,
            "path": gguf,
            "bytes": size,
            "ctx": _flag_int(args, "--max-context", 65536),
            "threads": _flag_int(args, "--threads", max(1, (os.cpu_count() or 4) * 7 // 10)),
            "port": int(cfg.get("port") or 8080),
            # the tuning knobs, as the model's own config has them: the menu
            # opens on the numbers this machine was measured with
            "kv": _flag(args, "--kv") or "fp16",
            "kv_whole": "--kv-whole" in args,
            "window": _flag_int(args, "--window", 8),
            "lookup": _flag_int(args, "--lookup", 3),
            "swaps": _flag_int(args, "--expert-swaps", 64),
            "vram_reserve": _flag_int(args, "--vram-reserve-mib", 0),
            "ram_experts": _flag_int(args, "--ram-experts-mib", 0),
            "prompt_batch": _flag_int(args, "--prompt-batch", 1024),
            "prompt_cache": _flag_int(args, "--prompt-cache", 6),
            "gpu_experts": "--no-gpu-experts" not in args,
        })
    return found


def _tokenizer_for(gguf: Path, fallback: str) -> tuple[str, str]:
    """The tokenizer dir to serve this GGUF with, and a note when it is a loan.

    A tokenizer is a directory with `vocab.json` in it (what the server reads);
    the engine's own GGUF vocabulary is not enough for the chat template. Prefer
    one shipped beside the file, else the installed model's -- right for another
    quant of the same model, wrong for another family, which the note says.
    """
    for candidate in (gguf.parent / "tokenizer", gguf.parent):
        if (candidate / "vocab.json").is_file():
            return str(candidate), ""
    if fallback and (Path(fallback) / "vocab.json").is_file():
        return fallback, "the tokenizer of the installed model"
    return "", "no tokenizer found: answers will be garbled"


def _folder_models(installed: list[dict]) -> list[dict]:
    """GGUFs under `model_dirs()`, each with a config built here.

    Everything machine-wide (the engine executable, the ROCm library dirs, the
    backend) is copied from an installed model, and so are the flags that were
    measured on this card -- the KV format and the speculation window. The
    expert profile is deliberately not: it is a list of which experts that one
    quant used, and a different file has to build its own.
    """
    base = installed[0]["config"] if installed else {}
    base_args = [str(a) for a in (base.get("args") or [])]
    tokenizer_fallback = str(base.get("tokenizer") or "")
    threads = _flag_int(base_args, "--threads", max(1, (os.cpu_count() or 4) * 7 // 10))
    ctx = _flag_int(base_args, "--max-context", 65536)
    kv = _flag(base_args, "--kv")
    found: list[dict] = []
    known = {m["path"].resolve() for m in installed}
    for root in model_dirs():
        for path in sorted(root.rglob("*.gguf")):
            split = SPLIT.search(path.name)
            if split and split.group(1) != "00001":
                continue                    # a later part: its first part is the model
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in known:
                continue                    # already offered by an installed config
            known.add(resolved)
            size = 0
            for shard in path.parent.glob("*.gguf"):
                try:
                    size += shard.stat().st_size
                except OSError:
                    pass
            stem = SPLIT.sub("", path.name) if split else path.stem
            ident = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-") or "model"
            # no installed model means no engine tokenizer to lend; a
            # Vulkan start does not need one, llama.cpp reads the file's own
            tokenizer, note = (("", "") if not base
                               else _tokenizer_for(path, tokenizer_fallback))
            engine_args_list = ["--model", str(path), "--max-context", str(ctx),
                                "--threads", str(threads)]
            if kv:
                engine_args_list += ["--kv", kv]
            if "--kv-whole" in base_args:
                engine_args_list.append("--kv-whole")
            cfg = {key: base[key] for key in ("exe", "cwd", "lib_dirs", "backend")
                   if base.get(key)}
            cfg.update({
                "args": engine_args_list,
                "tokenizer": tokenizer,
                "model_name": ident,
                "display_name": stem,
                "arch": str(base.get("arch") or ""),
                "port": 8080,
            })
            found.append({
                "name": ident,
                "title": stem,
                "arch": str(base.get("arch") or ""),
                "config": cfg,
                "config_path": None,
                "slug": f"strata-{ident}.json",
                "source": str(root),
                "tokenizer_note": note,
                "path": path,
                "bytes": size,
                "ctx": ctx,
                "threads": threads,
                "port": 8080,
                "kv": kv or "fp16",
                "kv_whole": "--kv-whole" in base_args,
                "window": _flag_int(base_args, "--window", 8),
                "lookup": _flag_int(base_args, "--lookup", 3),
                "swaps": _flag_int(base_args, "--expert-swaps", 64),
                "vram_reserve": _flag_int(base_args, "--vram-reserve-mib", 0),
                "ram_experts": _flag_int(base_args, "--ram-experts-mib", 0),
                "prompt_batch": _flag_int(base_args, "--prompt-batch", 1024),
                "prompt_cache": _flag_int(base_args, "--prompt-cache", 6),
                "gpu_experts": "--no-gpu-experts" not in base_args,
            })
    return found


def _flag(args: list[str], name: str) -> str | None:
    """A flag's value, if the config has it and it takes one."""
    if name in args[:-1]:
        value = args[args.index(name) + 1]
        if not value.startswith("--"):
            return value
    return None


def _flag_int(args: list[str], flag: str, fallback: int) -> int:
    try:
        return int(args[args.index(flag) + 1])
    except (ValueError, IndexError):
        return fallback


def _set_flag(args: list[str], flag: str, value: str) -> list[str]:
    """Replace a flag's value in place, or append the pair."""
    out = list(args)
    if flag in out[:-1]:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def _drop_flag(args: list[str], flag: str) -> list[str]:
    """Take a flag (and its value) back out: the engine's own default returns."""
    out = list(args)
    if flag not in out:
        return out
    i = out.index(flag)
    if i + 1 < len(out) and not out[i + 1].startswith("--") and flag not in BARE_FLAGS:
        del out[i:i + 2]
    else:
        del out[i]
    return out


def _toggle_flag(args: list[str], flag: str, on: bool) -> list[str]:
    if not on:
        return _drop_flag(args, flag)
    return args if flag in args else list(args) + [flag]


def _set_optional(args: list[str], flag: str, value: int) -> list[str]:
    """0 means "the engine's own default": leave the flag out entirely."""
    return _set_flag(args, flag, str(value)) if value else _drop_flag(args, flag)


def engine_args(model: dict, settings: dict) -> list[str]:
    """The engine argv this start would use: the config's own, retuned.

    Everything that makes the engine fast here -- the expert profile above all,
    which is a measurement this menu has no opinion about -- is kept; the rows
    replace only the flags they show.
    """
    args = [str(a) for a in model["config"].get("args") or []]
    args = _set_flag(args, "--max-context", str(int(settings["ctx"])))
    args = _set_flag(args, "--threads", str(int(settings["threads"])))
    args = _set_flag(args, "--kv", str(settings["kv"]))
    args = _toggle_flag(args, "--kv-whole", bool(settings["kv_whole"]))
    args = _set_flag(args, "--window", str(int(settings["window"])))
    args = _set_flag(args, "--lookup", str(int(settings["lookup"])))
    args = _set_flag(args, "--expert-swaps", str(int(settings["swaps"])))
    args = _set_optional(args, "--vram-reserve-mib", int(settings["vram_reserve"]))
    args = _set_optional(args, "--ram-experts-mib", int(settings["ram_experts"]))
    args = _set_optional(args, "--prompt-batch", int(settings["prompt_batch"]))
    args = _set_optional(args, "--prompt-cache", int(settings["prompt_cache"]))
    args = _toggle_flag(args, "--no-gpu-experts", not bool(settings["gpu_experts"]))
    return args


def server_extra(settings: dict) -> list[str]:
    """The serve/server.py switches the settings screen turns on."""
    out: list[str] = []
    idle = int(settings.get("idle") or 0)
    if idle > 0:
        out += ["--idle-unload", str(idle)]
    if settings.get("lazy"):
        out.append("--lazy")
    if settings.get("monitor"):
        out.append("--api-monitor")
    if settings.get("strict"):
        out.append("--strict-model")
    if settings.get("offline"):
        out.append("--offline")
    return out


def derived_config(model: dict, settings: dict) -> Path:
    """This start's config: the engine's own, with our settings in the argv.

    Written to our state dir, never back into `terminal/`, so `./start-amd.sh`
    keeps working and an uninstall of the menu leaves nothing behind.
    """
    cfg = json.loads(json.dumps(model["config"]))       # deep copy, stdlib only
    cfg["args"] = engine_args(model, settings)
    cfg.pop("args_written", None)                       # setup's record does not describe our argv
    cfg["port"] = int(settings["port"])
    cfg["open_browser"] = False
    folder = STATE / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / model["slug"]
    cfg["log"] = str(log_path(model, settings))
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    return path


def log_path(model: dict, settings: dict) -> Path:
    folder = STATE / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{model['name']}-{int(settings['port'])}.log"


def server_argv(model: dict, settings: dict) -> list[str]:
    python = VENV_PY if VENV_PY.is_file() else Path(sys.executable)
    return [str(python), str(SERVER), "--engine", "strata",
            "--config", str(derived_config(model, settings)),
            "--host", "127.0.0.1", "--port", str(int(settings["port"]))] + server_extra(settings)


def with_card_env(cmd: list[str]) -> list[str]:
    """Run the server with the engine's environment (the gfx1012 opt-in and
    the ROCm wheels' library path), exactly as start-amd.sh does."""
    if not ENV_SH.is_file():
        return cmd
    return ["bash", "-c", 'source "$1" || exit 1; shift; exec "$@"',
            "stratamoe", str(ENV_SH), *cmd]


def _in_render_group() -> bool:
    try:
        out = subprocess.run(["getent", "group", "render"],
                             capture_output=True, text=True).stdout
    except OSError:
        return False
    parts = out.strip().split(":")
    return len(parts) >= 4 and os.environ.get("USER", "") in parts[3].split(",")


def ensure_card_access(argv: list[str]) -> None:
    """HIP opens /dev/kfd, which is root:render. A login shell that predates
    the usermod still carries its old groups; `sg render` fixes that for this
    process tree without asking for a password or a new login."""
    if os.name != "posix":
        return                      # no /dev/kfd, no `sg`: nothing to re-exec into
    if backend_name() not in ("auto", "hip"):
        return                      # CUDA, Level Zero and Vulkan need no /dev/kfd
    kfd = Path("/dev/kfd")
    if not kfd.exists() or os.access(kfd, os.R_OK | os.W_OK):
        return
    if os.environ.get("STRATAMOE_CARD_SHELL") == "1" or not _in_render_group():
        print("  note: /dev/kfd is not readable here. Log out and back in, or run"
              " `newgrp render` first: the engine needs the card.", file=sys.stderr)
        return
    if not shutil.which("sg"):
        return
    env = dict(os.environ, STRATAMOE_CARD_SHELL="1")
    os.execvpe("sg", ["sg", "render", "-c",
                      shlex.join([sys.executable, str(Path(__file__).resolve()), *argv])], env)


def probe(base: str, path: str = "/health", timeout: float = 2.0) -> dict | None:
    try:
        with urlrequest.urlopen(base.rstrip("/") + path, timeout=timeout) as r:
            body = json.loads(r.read() or b"{}")
        return body if isinstance(body, dict) else None
    except (urlerror.URLError, OSError, ValueError):
        return None


def tail(path: Path, lines: int = 12) -> list[str]:
    try:
        text = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return text[-lines:]


def llama_argv(model: dict, settings: dict) -> list[str]:
    """The Vulkan start: llama.cpp's server, placed by the bundled easymoe.

    Same menu, same models, same port; easymoe's planner picks `-ngl`, the
    experts that stay in RAM and DirectIO, and llama-server speaks the same
    OpenAI API, so every session and `--attach` below works unchanged.
    """
    return [sys.executable, str(EASYMOE), "serve", str(model["path"]),
            "--alias", str(model["name"]),
            "--ctx", str(int(settings["ctx"])),
            "--cache-mib", "-1",
            "--port", str(int(settings["port"]))]


def engine_argv(model: dict, settings: dict) -> list[str]:
    name = backend_name()
    if backend_engine(name) == "llama.cpp":
        return llama_argv(model, settings)
    if name in ("auto", "hip"):
        return with_card_env(server_argv(model, settings))
    return server_argv(model, settings)


def start_engine(model: dict, settings: dict) -> subprocess.Popen:
    if os.name != "posix" and backend_engine() != "llama.cpp":
        # the strata-poly start is written for a POSIX install: venv/bin/python,
        # env-amd.sh, the render group. Say that instead of half-starting it.
        # The -win64 packages pin engine "llama.cpp", so they never land here.
        raise SystemExit(me.c("31", "stratamoe: the strata engine starts from a "
                              "POSIX install.")
                         + "\n  Windows: run one of the -win64 packages, which start"
                           " llama-server.exe, or the engine under WSL")
    argv = engine_argv(model, settings)
    env = dict(os.environ, **{name: str(ROOT) for name in HOME_ENV},
               **BACKENDS[backend_name()]["env"])
    log = log_path(model, settings)
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = log.open("ab")
    fh.write(f"\n=== stratamoe started {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    fh.flush()
    # its own session: a Ctrl+C meant for the chat must not end the engine
    # half-way through a load, and our own stop sends SIGTERM, which the
    # server turns into a clean stop (QUIT to the engine) rather than a kill.
    proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    fh.close()
    return proc


def wait_ready(base: str, proc: subprocess.Popen, log: Path,
               timeout: float = 300.0, lazy: bool = False) -> None:
    """Wait for the API, with easymoe's star field instead of a blank minute."""
    began = time.monotonic()
    art = me.LoadingArt("loading the model into the card")
    shown = -1
    label = "waking the API" if lazy else "loading the model into the card"
    try:
        while time.monotonic() - began < timeout:
            if proc.poll() is not None:
                art.clear()
                for line in tail(log):
                    print("  " + me.c("2", line))
                raise SystemExit(me.c("31", "stratamoe: the engine exited while loading.")
                                 + f"\n  the whole log: {log}")
            body = probe(base)
            # --lazy answers /health before anything is loaded: the API is up,
            # and the model comes with the first request. llama-server answers
            # {"status": "ok"} where the engine answers {"loaded": ...}.
            if body and (body.get("loaded") or (lazy and "loaded" in body)
                         or body.get("status") == "ok"):
                art.clear()
                bits = [f"ready in {time.monotonic() - began:.0f} s"]
                window = int(body.get("max_context") or body.get("n_ctx") or 0)
                if window:
                    bits.append(f"{window} token window")
                if body.get("loaded") is False:
                    bits.append("loads on the first request")
                print("  " + me.c("32", bits[0])
                      + me.c("2", "  ·  " + "  ·  ".join(bits[1:]) if len(bits) > 1 else ""),
                      flush=True)
                return
            seconds = int(time.monotonic() - began)
            if art.on():
                art.step += 1
                art.draw(f"{label} · {seconds} s")
            elif seconds // 5 != shown:
                shown = seconds // 5
                print("  " + me.c("2", f"{label} … {seconds} s"), flush=True)
            time.sleep(0.4)
        raise SystemExit(me.c("31", "stratamoe: the engine did not become ready in "
                                   f"{int(timeout)} s.")
                         + f"\n  the log: {log}")
    finally:
        art.clear()


def stop_engine(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()                 # server.py: SIGTERM takes Ctrl+C's clean path
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


# ------------------------------------------------------------------ sessions

def pi_binary() -> str:
    found = shutil.which("pi")
    if found:
        return found
    fallback = HOME / ".pi" / "agent" / "bin" / "pi"
    return str(fallback) if fallback.is_file() else "pi"


def publish_pi(base: str, model: dict, settings: dict) -> None:
    """Write the model entry pi reads on start, with the ceiling picked here.

    pi defaults every model to `maxTokens: 16384` (`provider-composer.js`), and
    that is the 16k a big tool call hits: the request itself is capped, so the
    arguments are truncated. An explicit `maxTokens` replaces the default.
    """
    data: dict = {}
    if PI_CONFIG.is_file():
        try:
            data = json.loads(PI_CONFIG.read_text() or "{}")
        except ValueError as exc:
            raise SystemExit(me.c("31", f"stratamoe: {PI_CONFIG} is not valid JSON: {exc}"))
        if not isinstance(data, dict):
            raise SystemExit(me.c("31", f"stratamoe: {PI_CONFIG} is not an object"))
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise SystemExit(me.c("31", f"stratamoe: providers in {PI_CONFIG} is not an object"))
    ctx = int(settings["ctx"])
    ceiling = int(settings["max"]) or ctx
    providers["strata"] = {
        "api": "openai-completions",
        "apiKey": "none",
        "baseUrl": base.rstrip("/") + "/v1",
        "models": [{
            "id": model["name"],
            "contextWindow": ctx,
            "maxTokens": ceiling,
        }],
    }
    backup = PI_CONFIG.with_name(PI_CONFIG.name + ".stratamoe.bak")
    if PI_CONFIG.is_file() and not backup.exists():
        backup.write_bytes(PI_CONFIG.read_bytes())
    PI_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    PI_CONFIG.write_text(json.dumps(data, indent=2) + "\n")


def run_session(model: dict, settings: dict, attach_to: str | None = None,
                ask: str | None = None) -> int:
    """Start (or join) the engine, hand the terminal to the session, stop it."""
    base = (attach_to or f"http://127.0.0.1:{int(settings['port'])}").rstrip("/")
    proc: subprocess.Popen | None = None
    attached = False
    try:
        live = probe(base)
        if attach_to and not live:
            raise SystemExit(me.c("31", f"stratamoe: nothing answering at {base}."))
        if live and live.get("loaded"):
            attached = True                 # somebody's engine already owns this port
            shown = dict(settings)
            if int(live.get("max_context") or 0) > 0:
                shown["ctx"] = int(live["max_context"])
            shown["served"] = str(live.get("model") or "")
            _card(model, shown, base, engine=str(live.get("model") or "another engine"))
        else:
            shown = dict(settings)
            _card(model, shown, base)
            proc = start_engine(model, settings)
            wait_ready(base, proc, log_path(model, settings), lazy=bool(settings["lazy"]))
        return _session(model, shown, base, ask, proc, attached)
    finally:
        if attached:
            print("\n  " + me.c("2", "the engine was already up; left running"))
        elif proc is not None:
            print("\n  " + me.c("2", "stopping the engine"))
            stop_engine(proc)


def _card(model: dict, settings: dict, base: str, engine: str | None = None) -> None:
    """What this start is: the model here, or the engine already on the port.

    An attached engine is described by itself, not by the model the menu
    happened to have selected: nothing of ours starts, so the config path, the
    KV format and the tokenizer below are not what is answering.
    """
    print()
    for line in splash().splitlines():
        print("  " + me.c("36", line))
    print("  " + me.c("2", backend_label()))
    print()
    replies = "the window" if not settings["max"] else str(settings["max"]) + " tokens"
    if engine is not None:
        print("    engine   " + engine + me.c("2", "   ·   already running, left as it is"))
        print("    window   " + str(int(settings["ctx"])) + " tokens" + me.c("2",
              f"  ·  replies up to {replies}"))
    else:
        print("    model    " + model["title"] + me.c("2", f"  {me.human(model['bytes'])}"
                                                      + (f" · {model['arch']}" if model.get("arch") else "")))
        print("    window   " + f"{int(settings['ctx'])} tokens" + me.c("2",
              f"  ·  replies up to {replies}"))
        if backend_engine() == "llama.cpp":
            print("    engine   " + me.c("2", "llama.cpp · layers on the card,"
                                         " experts in RAM, the rest from disk"))
        else:
            print("    engine   " + f"kv {settings['kv']}" + me.c("2",
                  " · whole window" if settings["kv_whole"] else " · grows with the chat")
                  + me.c("2", f"  ·  window {settings['window']}  ·  threads {settings['threads']}"))
        if int(settings["idle"] or 0) > 0:
            print("    idle     " + me.c("2",
                  f"unloads the model after {idle_text(int(settings['idle']))} quiet"))
    print("    openai   " + base + "/v1" + me.c("2", "   ·   /v1/chat/completions, /v1/responses"))
    if (engine is None and model.get("config_path") is None
            and backend_engine() != "llama.cpp"):
        print("    config   " + me.c("2", "built here: the installed engine, this file, its own cache")
              + me.c("2", f"  ·  {menu.short_path(str(model['source']))}"))
    if engine is None and model.get("tokenizer_note"):
        print("    " + me.c("33", "tokenizer: " + model["tokenizer_note"]))
    print()
    # a piped run buffers: without this the progress lines below arrive first
    sys.stdout.flush()


def _harness_session(settings: dict, base: str, model: dict, model_id: str,
                     attached: bool) -> int:
    """Hand the terminal to an agent, pointed at the server that just came up.

    The endpoint is the only thing we own here: the agent's own tool loop,
    permissions and UI are untouched, which is the point. A harness that
    cannot take a base URL (a GUI, an editor) or is a library gets the address
    and the block that goes in its settings instead of a fake launch.
    """
    name = str(settings.get("harness") or DEFAULT_HARNESS)
    spec = me.harness_spec(name)
    if not spec:
        raise SystemExit(me.c("31", f"stratamoe: no harness named {name!r}.")
                         + "\n  stratamoe --harnesses lists them")
    url = base.rstrip("/") + "/v1"
    ctx = int(settings["ctx"])
    if spec.get("kind") in ("sdk", "manual"):
        print(me.harness_pointer(name, url, model_id, ctx), flush=True)
        if attached:
            return 0
        print("  " + me.c("2", "press enter to stop the engine"), flush=True)
        try:
            sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            pass
        return 0
    command = me.harness_command(name, str(settings.get("harness_cmd") or "") or None)
    binary = shutil.which(command[0]) if command else None
    if not binary:
        wanted = command[0] if command else name
        raise SystemExit(me.c("31", f"stratamoe: {wanted} is not on PATH.")
                         + "\n  h in the menu lists what is installed"
                         + "\n  session `chat` or `files` uses easymoe's own chat instead")
    try:
        env, extra, notes = me.prepare_harness(name, url, model_id, ctx)
    except me.HarnessNeedsConfig as exc:
        print("  " + me.c("33", str(exc)), flush=True)
        return 0
    argv = [binary] + command[1:] + extra
    print()
    print("  " + me.c("1", spec.get("label") or name) + "  →  " + base
          + me.c("2", f"   model {model_id}"))
    for note in notes:
        print("  " + me.c("2", note))
    print()
    print("  " + me.c("2", " ".join(shlex.quote(a) for a in argv)), flush=True)
    try:
        return subprocess.run(argv, env={**os.environ, **env}).returncode
    except KeyboardInterrupt:
        return 130


def _session(model: dict, settings: dict, base: str, ask: str | None,
             proc: subprocess.Popen | None, attached: bool) -> int:
    session = settings["session"]
    ceiling = int(settings["max"])
    sample = f"{float(settings['temp']):.2f}"
    model_id = str(settings.get("served") or model.get("name") or me.ALIAS)
    if session == "harness":
        return _harness_session(settings, base, model, model_id, attached)
    if session == "serve":
        if attached:
            return 0
        idle = int(settings["idle"] or 0)
        print("  " + me.c("1", "serving") + "  " + me.c("2",
              "Ctrl-C stops it" + (f"  ·  unloads after {idle_text(idle)} quiet" if idle else "")),
              flush=True)
        print(flush=True)
        try:
            while proc is not None and proc.poll() is None:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print()
        return 0
    if session == "pi":
        binary = pi_binary()
        if not (Path(binary).is_file() or shutil.which(binary)):
            raise SystemExit(me.c("31", "stratamoe: pi is not installed.")
                             + "\n  session `chat` or `files` uses easymoe's own chat instead")
        publish_pi(base, model, settings)
        cmd = [binary, "--provider", "strata", "--model", model["name"]]
        print("  " + me.c("2", " ".join(cmd)) + "\n", flush=True)
        return subprocess.run(cmd).returncode
    sub = "agent" if session == "files" else "run"
    cmd = [sys.executable, str(EASYMOE), sub, "--url", base,
           "--max", str(ceiling), "--temp", sample]
    if session == "files":
        work = str(settings["dir"] or "").strip()
        cmd += ["--dir", str(Path(work).expanduser() if work else Path.cwd()),
                "--max-steps", str(int(settings["max_steps"]))]
        if settings["yolo"]:
            cmd += ["--yolo"]
    if ask:
        cmd += ["--ask", ask]
    print("  " + me.c("2", " ".join(shlex.quote(c) for c in cmd[1:])) + "\n", flush=True)
    return subprocess.run(cmd).returncode


# ---------------------------------------------------------------------- menu

def load_saved() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def defaults(model: dict, saved: dict) -> dict:
    """The rows' starting values: the model's own tuning, then what was saved."""
    out = {
        "ctx": int(model.get("ctx") or 65536),
        "max": 32768,
        "temp": 0.7,
        "threads": int(model.get("threads") or max(1, (os.cpu_count() or 4) * 7 // 10)),
        "port": int(model.get("port") or 8080),
        "session": "pi",
        "harness": DEFAULT_HARNESS,
        "dir": "",
        "max_steps": 12,
        "yolo": False,
        "idle": 0,
        "lazy": False,
        "monitor": False,
        "strict": False,
        "offline": False,
        "kv": str(model.get("kv") or "fp16"),
        "kv_whole": bool(model.get("kv_whole")),
        "window": int(model.get("window") or 8),
        "lookup": int(model.get("lookup") or 3),
        "swaps": int(model.get("swaps") or 64),
        "vram_reserve": int(model.get("vram_reserve") or 0),
        "ram_experts": int(model.get("ram_experts") or 0),
        "prompt_batch": int(model.get("prompt_batch") or 1024),
        "prompt_cache": int(model.get("prompt_cache") or 6),
        "gpu_experts": bool(model.get("gpu_experts", True)),
    }
    for key, kind in (("ctx", int), ("max", int), ("threads", int), ("port", int),
                      ("temp", float), ("idle", int), ("max_steps", int),
                      ("window", int), ("lookup", int), ("swaps", int),
                      ("vram_reserve", int), ("ram_experts", int),
                      ("prompt_batch", int), ("prompt_cache", int)):
        value = saved.get(key)
        if isinstance(value, kind) and not isinstance(value, bool):
            out[key] = int(value) if kind is int else float(value)
    for key in ("yolo", "lazy", "monitor", "strict", "offline", "kv_whole", "gpu_experts"):
        if isinstance(saved.get(key), bool):
            out[key] = saved[key]
    if saved.get("session") in SESSION_CHOICES:
        out["session"] = saved["session"]
    if saved.get("harness") in me.HARNESSES:
        out["harness"] = saved["harness"]
    if saved.get("kv") in KV_CHOICES:
        out["kv"] = saved["kv"]
    if isinstance(saved.get("dir"), str):
        out["dir"] = saved["dir"]
    out["ctx"] = max(1024, min(out["ctx"], ctx_cap(model)))
    out["max"] = max(0, min(out["max"], 132096))
    out["threads"] = max(1, min(out["threads"], os.cpu_count() or 16))
    out["port"] = max(8000, min(out["port"], 9000))
    out["temp"] = max(0.0, min(out["temp"], 1.5))
    return out


class UI:
    def __init__(self, models: list[dict], saved: dict) -> None:
        self.models = models
        self.term = menu.Term()
        self.screen = "models"
        self.sel = 0
        self.set_sel = 0
        self._set_for = ""
        self.s = defaults(models[0], saved)
        for i, m in enumerate(models):
            if m["name"] == saved.get("model"):
                self.sel = i
        self.notice = ""

    @property
    def model(self) -> dict:
        return self.models[self.sel]

    def select_settings(self) -> None:
        if self._set_for != self.model["name"]:
            self.s = defaults(self.model, load_saved())
            self._set_for = self.model["name"]
        self.screen = "settings"
        self.set_sel = 0
        self.notice = ""

    # -- rows ----------------------------------------------------------
    def settings_rows(self) -> list[tuple[str, str, str, str]]:
        s = self.s
        ceiling = "unlimited" if not s["max"] else f"{s['max']} tokens"
        work = str(s["dir"] or "").strip()
        work_note = "the sandbox for the files session"
        if work and not Path(work).expanduser().is_dir():
            work_note = "no such directory"
        return [
            ("context", f"{s['ctx']} tokens", ctx_note(self.model, int(s["ctx"]), s["kv"]), "choice"),
            ("max tokens", ceiling,
             "as much as the window leaves" if not s["max"]
             else "reply ceiling · pi defaults to 16k", "choice"),
            ("temperature", f"{s['temp']:.2f}",
             "chat sampling; pi sends its own", "choice"),
            ("threads", str(s["threads"]),
             f"CPU threads for the experts · {os.cpu_count() or 16} cores", "number"),
            ("port", str(s["port"]), "127.0.0.1", "number"),
            ("session", s["session"], SESSION_HELP[s["session"]], "choice"),
            ("harness", harness_label(s.get("harness") or DEFAULT_HARNESS),
             harness_note(s.get("harness") or DEFAULT_HARNESS, s["session"]), "choice"),
            ("work dir", menu.short_path(work or str(Path.cwd())), work_note, "text"),
            ("max steps", str(s["max_steps"]), "tool calls per question", "number"),
            ("approvals", "auto (no prompts)" if s["yolo"] else "ask first",
             "write and run, in the files session", "bool"),
            ("idle unload", idle_text(s["idle"]),
             "unload after this quiet; frees the card", "choice"),
            ("lazy load", "on" if s["lazy"] else "off",
             "start unloaded; the first request loads", "bool"),
            ("api monitor", "on" if s["monitor"] else "off",
             "keep the last 100 requests at /api-monitor", "bool"),
            ("strict model", "on" if s["strict"] else "off",
             "reject a model id it is not serving", "bool"),
            ("offline", "on" if s["offline"] else "off",
             "no remote images, no MCP subprocesses", "bool"),
        ]

    def engine_rows(self) -> list[tuple[str, str, str, str]]:
        s = self.s
        return [
            ("kv cache", s["kv"], "the attention caches' format", "choice"),
            ("kv whole", "whole window" if s["kv_whole"] else "grows with the chat",
             "VRAM for the KV cache up front", "bool"),
            ("window", str(s["window"]), "tokens a step writes together", "choice"),
            ("lookup", str(s["lookup"]), "guess from an earlier repeat, 0 = never", "choice"),
            ("expert swaps", str(s["swaps"]), "experts moved into VRAM mid-answer", "choice"),
            ("vram reserve", "auto" if not s["vram_reserve"] else f"{s['vram_reserve']} MiB",
             "VRAM kept free beside the cache", "choice"),
            ("ram experts", ram_text(s["ram_experts"]),
             "RAM held for the experts outside VRAM", "choice"),
            ("prompt batch", str(s["prompt_batch"]), "prompt tokens read at a time", "choice"),
            ("prompt cache", str(s["prompt_cache"]), "checkpoints of the conversation", "choice"),
            ("gpu experts", "on" if s["gpu_experts"] else "off",
             "routed experts on the card", "bool"),
        ]

    def rows_for(self, screen: str) -> list[tuple[str, str, str, str]]:
        return self.engine_rows() if screen == "engine" else self.settings_rows()

    @staticmethod
    def _cycle(choices: list, current, delta: int):
        if current in choices:
            i = choices.index(current)
        else:
            i = min(range(len(choices)),
                    key=lambda k: abs(choices[k] - current) if isinstance(choices[k], (int, float)) else 0)
        return choices[(i + delta) % len(choices)]

    def adjust(self, screen: str, row: int, delta: int) -> None:
        """Driven by name, not index: adding a row must not rewire the others."""
        entries = self.rows_for(screen)
        if not 0 <= row < len(entries):
            return
        name = entries[row][0]
        s = self.s
        if name == "context":
            s["ctx"] = self._cycle(ctx_choices(self.model), s["ctx"], delta)
        elif name == "max tokens":
            s["max"] = self._cycle(MAX_CHOICES, s["max"], delta)
        elif name == "temperature":
            s["temp"] = max(0.0, min(1.5, round(s["temp"] + 0.05 * delta, 2)))
        elif name == "threads":
            s["threads"] = max(1, min(os.cpu_count() or 16, s["threads"] + delta))
        elif name == "port":
            s["port"] = max(8000, min(9000, s["port"] + delta))
        elif name == "session":
            i = SESSION_CHOICES.index(s["session"])
            s["session"] = SESSION_CHOICES[(i + delta) % len(SESSION_CHOICES)]
        elif name == "harness":
            keys = list(me.HARNESSES)
            s["harness"] = self._cycle(keys, s.get("harness") or DEFAULT_HARNESS, delta)
        elif name == "max steps":
            s["max_steps"] = max(1, min(64, s["max_steps"] + delta))
        elif name == "idle unload":
            s["idle"] = self._cycle(IDLE_CHOICES, s["idle"], delta)
        elif name in BOOL_FIELDS:
            field = BOOL_FIELDS[name]
            s[field] = not s[field]
        elif name == "kv cache":
            i = KV_CHOICES.index(s["kv"]) if s["kv"] in KV_CHOICES else 1
            s["kv"] = KV_CHOICES[(i + delta) % len(KV_CHOICES)]
        elif name == "window":
            s["window"] = self._cycle(WINDOW_CHOICES, s["window"], delta)
        elif name == "lookup":
            s["lookup"] = self._cycle(LOOKUP_CHOICES, s["lookup"], delta)
        elif name == "expert swaps":
            s["swaps"] = self._cycle(SWAP_CHOICES, s["swaps"], delta)
        elif name == "vram reserve":
            s["vram_reserve"] = self._cycle(VRAM_CHOICES, s["vram_reserve"], delta)
        elif name == "ram experts":
            s["ram_experts"] = self._cycle(RAM_CHOICES, s["ram_experts"], delta)
        elif name == "prompt batch":
            s["prompt_batch"] = self._cycle(PROMPT_BATCH_CHOICES, s["prompt_batch"], delta)
        elif name == "prompt cache":
            s["prompt_cache"] = self._cycle(PROMPT_CACHE_CHOICES, s["prompt_cache"], delta)

    def prompt(self, label: str, current: str = "") -> str | None:
        """Ask for a line in cooked mode: raw mode has no line editing.

        None when nothing was typed (leave the row as it is), "" for `-`.
        """
        self.term.leave()
        try:
            sys.stdout.write(f"\n  {label}\n  [{current}]  (empty keeps, - clears)\n  > ")
            sys.stdout.flush()
            line = sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            line = ""
        finally:
            self.term.enter()
        line = line.strip()
        if not line:
            return None
        return "" if line == "-" else line

    def edit(self, screen: str, row: int) -> None:
        entries = self.rows_for(screen)
        if not 0 <= row < len(entries):
            return
        name, _value, _note, kind = entries[row]
        s = self.s
        if kind == "text":
            text = self.prompt(f"{name} · the only directory the files session may touch", s["dir"])
            if text is None:
                return
            s["dir"] = text
            return
        if name == "harness":
            # 33 of them: typing the name beats scrolling to it
            text = self.prompt("harness · a name from --harnesses",
                               s.get("harness") or DEFAULT_HARNESS)
            if text is None:
                return
            if text not in me.HARNESSES:
                self.notice = f"no harness named {text!r}: h lists them"
                return
            s["harness"] = text
            return
        if name == "temperature":
            text = self.prompt("temperature · 0.00-1.50", f"{s['temp']:.2f}")
            if text is None:
                return
            try:
                s["temp"] = max(0.0, min(1.5, float(text)))
            except ValueError:
                self.notice = "temperature: a number, please"
            return
        limits = {
            "context": (1024, ctx_cap(self.model), "ctx"),
            "max tokens": (0, 132096, "max"),
            "threads": (1, os.cpu_count() or 16, "threads"),
            "port": (8000, 9000, "port"),
            "max steps": (1, 64, "max_steps"),
        }
        if name not in limits:
            return
        lo, hi, field = limits[name]
        text = self.prompt(f"{name} · {lo}-{hi}", str(s[field]))
        if text is None:
            return
        try:
            s[field] = max(lo, min(int(text), hi))
        except ValueError:
            self.notice = f"{name}: a whole number, please"

    # -- drawing -------------------------------------------------------
    def frame(self) -> list[str]:
        return {"models": self.frame_models, "settings": self.frame_settings,
                "engine": self.frame_engine, "doctor": self.frame_doctor,
                "harness": self.frame_harness}[self.screen]()

    def header(self, compact: bool = False) -> list[str]:
        cols, _ = shutil.get_terminal_size((80, 24))
        out = [""]
        art = splash()
        if not compact and cols >= len(art.splitlines()[0]) + 2:
            for line in art.splitlines():
                out.append("  " + me.c("36", line))
        else:
            out.append("  " + me.c("36", "STRATA MOE"))
        engine = backend_short()
        title = ""
        for candidate in (f"big MoE on {engine} · pick a model, set the ceiling",
                          f"{engine} · a model, then its settings",
                          "pick a model · settings · run"):
            title = candidate
            if cols >= len(candidate) + 2:
                break
        out.append("  " + me.c("2", menu.fit(title, max(20, cols - 2))))
        out.append("")
        return out

    def frame_models(self) -> list[str]:
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header()
        if cols >= 74:
            hint = f"   {len(self.models)} installed   ↑↓ ⏎   h harnesses   d doctor   q"
        elif cols >= 62:
            hint = f"   {len(self.models)} installed   ↑↓ ⏎   d doctor   q"
        else:
            hint = f"   {len(self.models)} installed   ↑↓ ⏎  q"
        out.append("  " + me.c("1", "models") + me.c("2", menu.fit(hint, max(12, cols - 10))))
        out.append("")
        borrowed = sum(1 for m in self.models if not m.get("config_path"))
        height = max(3, rows - (12 if borrowed else 11))
        start = max(0, min(self.sel - height // 2, len(self.models) - height))
        has_arch = cols >= 62
        name_w = max(14, min(44, cols - (30 if has_arch else 18)))
        for i in range(start, min(len(self.models), start + height)):
            m = self.models[i]
            row = f"{menu.fit(m['title'], name_w)} {me.human(m['bytes']):>9}"
            if has_arch:
                row += "  " + menu.fit(m.get("arch") or "", 10)
            out.append("  " + (me.c("36", "▸ " + row) if i == self.sel else "  " + row))
        if len(self.models) > height:
            out.append("  " + me.c("2", f"{self.sel + 1} of {len(self.models)}"))
        if borrowed:
            folders = ", ".join(menu.short_path(str(d)) for d in model_dirs())
            out.append("  " + me.c("2", menu.fit(
                f"{borrowed} from {folders} · their config is built here", max(20, cols - 4))))
        if self.notice:
            out.append("")
            out.append("  " + me.c("33", menu.fit(self.notice, max(20, cols - 4))))
        return out

    def flags(self) -> list[str]:
        return _flag_summary(self.model, self.s)

    def frame_rows(self, title: str, entries: list[tuple[str, str, str, str]],
                   sel: int, hint: str) -> list[str]:
        """The settings and the engine screen share their frame."""
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header(compact=True)
        out.append("  " + me.c("1", title)
                   + me.c("2", "   " + menu.fit(self.model["title"], max(16, cols - 16))))
        out.append("")
        tail = [
            "",
            "  " + me.c("2", "flags  ") + menu.fit(" ".join(self.flags()), max(16, cols - 10)),
            "",
            "  " + me.c("2", menu.fit(hint, max(20, cols - 4))),
        ]
        if self.notice:
            tail.insert(0, "  " + me.c("33", menu.fit(self.notice, max(20, cols - 4))))
        room = max(3, rows - 1 - len(out) - len(tail))
        gap = True
        if len(entries) + 1 <= room:
            body = len(entries)
        elif len(entries) <= room:
            body, gap = len(entries), False
        else:
            body, gap = max(3, room - 1), False
        start = max(0, min(sel - body // 2, len(entries) - body))
        # "  " + marker + name(12) + value(16) + separators = 34 columns
        note_w = cols - 34
        for i in range(start, min(len(entries), start + body)):
            name, value, note, _kind = entries[i]
            line = f"{'▸' if i == sel else ' '} {menu.fit(name, 12)} {menu.fit(value, 16)}"
            if note_w > 6:
                line += " " + menu.fit(note, note_w)
            out.append("  " + (me.c("36", line) if i == sel else line))
        if len(entries) > body:
            out.append("  " + me.c("2", f"{start + 1}-{min(len(entries), start + body)}"
                                    f" of {len(entries)}"))
        elif gap:
            out.append("")
        out.extend(tail)
        return out

    def frame_settings(self) -> list[str]:
        hint = "↑↓ move  ←→ value  e edit  ⏎ start  a ask  x engine  p plan  esc back"
        return self.frame_rows("settings", self.settings_rows(), self.set_sel, hint)

    def frame_engine(self) -> list[str]:
        hint = "↑↓ move  ←→ value  e edit  ⏎ start  p plan  esc back"
        return self.frame_rows("engine", self.engine_rows(), self.set_sel, hint)

    def harness_rows(self) -> list[tuple[str, str, str, str]]:
        """(key, label, state, how) for every harness the engine knows."""
        out: list[tuple[str, str, str, str]] = []
        for key, spec in me.HARNESSES.items():
            kind = spec.get("kind", "cli")
            if kind == "sdk":
                state = "snippet"
            elif kind == "manual":
                state = "set it up yourself"
            else:
                command = me.harness_command(key)
                found = bool(command) and bool(shutil.which(command[0]))
                state = "installed" if found else "not on PATH"
            out.append((key, spec.get("label") or key, state, spec.get("how") or ""))
        return out

    def frame_harness(self) -> list[str]:
        cols, rows = shutil.get_terminal_size((80, 24))
        entries = self.harness_rows()
        out = self.header(compact=True)
        out.append("  " + me.c("1", "harnesses")
                   + me.c("2", menu.fit(f"   {len(entries)} known · ⏎ start with one",
                                        max(20, cols - 14))))
        out.append("")
        height = max(4, rows - 9)
        start = max(0, min(self.set_sel - height // 2, len(entries) - height))
        for i in range(start, min(len(entries), start + height)):
            key, label, state, _how = entries[i]
            line = f"{menu.fit(key, 15)} {menu.fit(label, 26)} {state}"
            out.append("  " + (me.c("36", "▸ " + line) if i == self.set_sel
                              else "  " + line))
        if len(entries) > height:
            out.append("  " + me.c("2", f"{self.set_sel + 1} of {len(entries)}"))
        chosen = entries[self.set_sel] if entries else ("", "", "", "")
        out.append("")
        out.append("  " + me.c("2", menu.fit(chosen[3], max(20, cols - 4))))
        out.append("  " + me.c("2", menu.fit("⏎ start the engine and hand over   esc back",
                                            max(20, cols - 4))))
        return out

    def frame_doctor(self) -> list[str]:
        """What is installed, what a start would use, and what is answering now."""
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header(compact=True)
        out.append("  " + me.c("1", "doctor")
                   + me.c("2", "   what a start would do, and what is answering"))
        out.append("")
        s = self.s
        base = f"http://127.0.0.1:{int(s['port'])}"
        live = probe(base)
        if live is None:
            port = f"{s['port']} · nothing answering"
        else:
            bits = ["loaded" if live.get("loaded") else "no model loaded"]
            if live.get("model"):
                bits.append(str(live["model"]))
            if live.get("max_context"):
                bits.append(f"{int(live['max_context'])} token window")
            port = f"{s['port']} · " + " · ".join(bits)
        ceiling = int(s["max"]) or int(s["ctx"])
        lines = [
            ("install", str(ROOT) + ("" if SERVER.is_file() else "  ·  no serve/server.py")),
            ("backend", backend_label()
             + ("" if backend_name() == "auto" else f"  ·  {backend_name()}")
             + ("  ·  from the model's config" if backend_name() == "auto" else "")),
            ("model", f"{self.model['title']}  {me.human(self.model['bytes'])}"),
            ("file", str(self.model["path"])),
            ("config", str(STATE / "configs" / self.model["slug"])
             + ("" if self.model.get("config_path") else "  ·  built here")),
            ("tokenizer", str(self.model["config"].get("tokenizer") or "none")
             + (f"  ·  {self.model['tokenizer_note']}" if self.model.get("tokenizer_note") else "")),
            ("port", port),
            ("pi", f"{PI_CONFIG} · maxTokens {ceiling}"),
            ("log", str(log_path(self.model, s))),
        ]
        for label, value in lines:
            out.append("  " + me.c("2", menu.fit(label, 10))
                       + menu.fit(value, max(16, cols - 14)))
        log = log_path(self.model, s)
        recent = tail(log, 4)
        out.append("")
        out.append("  " + me.c("1", "log tail"))
        if not recent:
            out.append("  " + me.c("2", "nothing logged for this port yet"))
        for line in recent:
            out.append("  " + me.c("2", menu.clip(line, max(16, cols - 4))))
        tail_hint = ["", "  " + me.c("2", menu.fit("esc back   q quit", max(20, cols - 4)))]
        if len(out) + len(tail_hint) > rows - 1:
            out = out[: max(6, rows - 1 - len(tail_hint))]
        out.extend(tail_hint)
        return out

    def draw(self) -> None:
        cols, rows = shutil.get_terminal_size((80, 24))
        lines = self.frame()[: max(6, rows - 1)]
        out = ["\033[H"]
        for line in lines:
            out.append(menu.clip(line, cols) + "\033[K\r\n")
        out.append("\033[J")
        self.term.write("".join(out))

    # -- running -------------------------------------------------------
    def plan(self) -> None:
        """Print the whole argv a start would run, like `easymoe plan`."""
        self.term.leave()
        try:
            print()
            for line in splash().splitlines():
                print("  " + me.c("36", line))
            print()
            print("  " + me.c("2", "config  ") + str(derived_config(self.model, self.s)))
            print("  " + me.c("2", "engine  ") + " ".join(
                shlex.quote(a) for a in engine_args(self.model, self.s)))
            print("  " + me.c("2", "server  ") + " ".join(
                shlex.quote(a) for a in server_argv(self.model, self.s)))
            print()
            print("  " + me.c("2", "log     ") + str(log_path(self.model, self.s)))
            print()
            sys.stdout.write("  " + me.c("2", "press enter to go back"))
            sys.stdout.flush()
            sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            pass
        finally:
            self.term.enter()

    def ask_once(self) -> None:
        """One question, the answer, back to the menu: `--ask`, from a menu."""
        if self.s["session"] in ("serve", "harness"):
            self.notice = "ask needs a chat session: set session to chat or files"
            return
        question = self.prompt("ask once, then exit", "")
        if not question:
            return
        self.launch(ask=question)

    def save(self) -> None:
        data = {"model": self.model["name"], **self.s}
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
        except OSError:
            pass

    def launch(self, ask: str | None = None) -> None:
        self.save()
        # hand the real terminal, in cooked mode, to the session
        self.term.leave()
        code = 0
        try:
            code = run_session(self.model, dict(self.s), ask=ask)
        except KeyboardInterrupt:
            code = 130
        except SystemExit as exc:
            if exc.code:
                print(exc.code if isinstance(exc.code, str) else "", flush=True)
                code = 1
        if code:
            # the menu would be drawn straight over the error that made the
            # launch fail: keep it on screen until a key
            try:
                sys.stdout.write("\n  " + me.c("2", "press enter to go back"))
                sys.stdout.flush()
                sys.stdin.readline()
            except (KeyboardInterrupt, OSError):
                pass
        self.term.enter()

    def run(self) -> int:
        self.term.enter()
        try:
            while True:
                self.draw()
                key = self.term.key()
                if key == "quit":
                    return 0
                if self.screen == "models":
                    if key == "up":
                        self.sel = (self.sel - 1) % len(self.models)
                    elif key == "down":
                        self.sel = (self.sel + 1) % len(self.models)
                    elif key == "d":
                        self.notice = ""
                        self.screen = "doctor"
                    elif key == "h":
                        self.notice = ""
                        self.set_sel = 0
                        self.screen = "harness"
                    elif key == "enter":
                        self.select_settings()
                elif self.screen == "doctor":
                    if key in ("esc", "enter", "d"):
                        self.screen = "models"
                elif self.screen == "harness":
                    total = max(1, len(me.HARNESSES))
                    if key == "up":
                        self.set_sel = (self.set_sel - 1) % total
                    elif key == "down":
                        self.set_sel = (self.set_sel + 1) % total
                    elif key == "enter":
                        # picking one is the whole point: set the session and start
                        self.s["harness"] = list(me.HARNESSES)[self.set_sel]
                        self.s["session"] = "harness"
                        self.launch()
                    elif key == "esc":
                        self.screen = "models"
                elif self.screen == "engine":
                    if key == "up":
                        self.set_sel = (self.set_sel - 1) % len(self.engine_rows())
                    elif key == "down":
                        self.set_sel = (self.set_sel + 1) % len(self.engine_rows())
                    elif key == "left":
                        self.adjust("engine", self.set_sel, -1)
                    elif key == "right":
                        self.adjust("engine", self.set_sel, 1)
                    elif key == "e":
                        self.edit("engine", self.set_sel)
                    elif key == "p":
                        self.plan()
                    elif key == "esc":
                        self.screen = "settings"
                        self.set_sel = 0
                    elif key == "enter":
                        self.launch()
                else:
                    if key == "up":
                        self.set_sel = (self.set_sel - 1) % len(self.settings_rows())
                    elif key == "down":
                        self.set_sel = (self.set_sel + 1) % len(self.settings_rows())
                    elif key == "left":
                        self.adjust("settings", self.set_sel, -1)
                    elif key == "right":
                        self.adjust("settings", self.set_sel, 1)
                    elif key == "e":
                        self.edit("settings", self.set_sel)
                    elif key == "a":
                        self.ask_once()
                    elif key == "p":
                        self.plan()
                    elif key == "x":
                        self.screen = "engine"
                        self.set_sel = 0
                        self.notice = ""
                    elif key == "esc":
                        self.screen = "models"
                    elif key == "enter":
                        self.launch()
        finally:
            self.term.leave()


def _flag_summary(model: dict, settings: dict) -> list[str]:
    """The flags this start sets, as the screen under the rows prints them."""
    if backend_engine() == "llama.cpp":
        # the engine rows below are strata-poly's: on Vulkan the placement is
        # easymoe's, so the line shows what actually starts instead
        return ["--ctx", str(int(settings["ctx"])),
                "--port", str(int(settings["port"])), "--cache-mib -1"]
    args = engine_args(model, settings)
    keep = ("--kv", "--kv-whole", "--window", "--lookup",
            "--expert-swaps", "--vram-reserve-mib", "--ram-experts-mib",
            "--prompt-batch", "--prompt-cache", "--no-gpu-experts")
    out: list[str] = []
    for flag in keep:
        if flag not in args:
            continue
        if flag in BARE_FLAGS:
            out.append(flag)
            continue
        out.append(f"{flag} {args[args.index(flag) + 1]}")
    return out + server_extra(settings)


# ---------------------------------------------------------------------- main

def apply_set(settings: dict, pairs: list[str]) -> None:
    """`--set name=value`, typed against the row's own kind."""
    for pair in pairs:
        key, _, raw = pair.partition("=")
        key = key.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in settings:
            raise SystemExit(me.c("31", f"stratamoe: no setting named {key!r}.")
                             + "\n  the rows: " + ", ".join(sorted(settings)))
        current = settings[key]
        value = raw.strip()
        try:
            if isinstance(current, bool):
                settings[key] = value.lower() in ("1", "on", "yes", "true")
            elif isinstance(current, int):
                settings[key] = int(value)
            elif isinstance(current, float):
                settings[key] = float(value)
            else:
                settings[key] = value
        except ValueError:
            raise SystemExit(me.c("31", f"stratamoe: {key}={value!r} is not a number.")) from None


def direct(models: list[dict], saved: dict, args) -> int:
    model = None
    if args.model:
        needle = args.model.lower()
        match = [m for m in models
                 if needle in m["name"].lower() or needle in m["title"].lower()]
        if not match:
            raise SystemExit(me.c("31", f"stratamoe: no installed model matching {args.model!r}.")
                             + "\n  stratamoe --list")
        model = match[0]
    elif models:
        model = models[0]
    if model is None and not args.attach:
        raise SystemExit(me.c("31", "stratamoe: no model found.")
                         + "\n  install one with the engine's own installer"
                         + f"\n  or put a GGUF in {menu.short_path(str(models_dir()))}"
                         + " (or $STRATAMOE_MODELS)")
    settings = defaults(model or {}, saved)
    # an explicit flag wins over both the saved settings and the model's own
    for key, value in (("ctx", args.ctx), ("max", args.max), ("threads", args.threads),
                       ("port", args.port), ("temp", args.temp), ("session", args.session),
                       ("harness", args.harness)):
        if value is not None:
            settings[key] = value
    apply_set(settings, args.set or [])
    settings["threads"] = max(1, min(os.cpu_count() or 16, int(settings["threads"])))
    settings["port"] = max(8000, min(9000, int(settings["port"])))
    settings["ctx"] = max(1024, min(ctx_cap(model or {}), int(settings["ctx"])))
    settings["max"] = max(0, min(ctx_cap(model or {}), int(settings["max"])))
    if args.dry_run:
        if model is None:
            raise SystemExit("stratamoe: --dry-run needs an installed model")
        print(json.dumps({"model": model["name"], "backend": backend_name(),
                          "settings": settings,
                          "config": str(derived_config(model, settings)),
                          "argv": engine_argv(model, settings)}, indent=2))
        return 0
    return run_session(model, settings, attach_to=args.attach, ask=args.ask)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="stratamoe",
        description="a launcher and reply-ceiling menu in front of the strata engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--list", action="store_true", help="print the installed models, then exit")
    ap.add_argument("--model", help="part of an installed model's name")
    ap.add_argument("--session", choices=SESSION_CHOICES)
    ap.add_argument("--harness", metavar="NAME",
                    help="who --session harness hands the terminal to ("
                         + ", ".join(me.HARNESSES) + "); default " + DEFAULT_HARNESS)
    ap.add_argument("--harnesses", action="store_true",
                    help="print every harness it knows and how each one connects"
                         ", then exit")
    ap.add_argument("--ctx", type=int,
                    help="context tokens, up to the model's own ceiling")
    ap.add_argument("--max", type=int, help="reply ceiling in tokens (0: the window)")
    ap.add_argument("--temp", type=float, help="sampling temperature")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--port", type=int)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="any row of the menu by name, e.g. --set idle=900 --set kv=fp16")
    ap.add_argument("--attach", metavar="URL", help="use an engine that is already running")
    ap.add_argument("--ask", help="send one prompt, print the answer, exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the config and argv a start would use")
    ap.add_argument("--backend", choices=sorted(BACKENDS),
                    help="engine backend: hip (AMD ROCm), cuda (NVIDIA), "
                         "sycl (Intel Arc), vulkan (llama.cpp) or metal (Apple); "
                         "the package's own by default")
    ap.add_argument("--version", action="version", version=f"stratamoe {VERSION}")
    args = ap.parse_args(argv)
    set_backend(args.backend)
    if args.harnesses:
        # before the install check: the list is useful on a machine with no engine
        return me.cmd_harnesses(argparse.Namespace(port=int(args.port or 8080)))
    ensure_card_access(list(argv))

    where = models_dir()
    models = engine_models()
    if not TERMINAL.is_dir() and backend_engine() != "llama.cpp":
        raise SystemExit(me.c("31", f"stratamoe: no engine install at {ROOT}.")
                         + "\n  run the engine's own installer first"
                         + "\n  or run a llama.cpp build with no engine: --backend vulkan"
                           " (--backend metal on a Mac)")
    if args.list:
        if not models:
            print(f"no engine model installed under {TERMINAL}",
                  f"and no .gguf in {menu.short_path(str(where))}")
            return 1
        for m in models:
            where = (m["config_path"].name if m.get("config_path")
                     else menu.short_path(str(m["source"])) + "/")
            print(f"{me.human(m['bytes']):>9}  {m['name']:<36} ctx {m['ctx']:<6} {where}")
        return 0

    flags_given = any(getattr(args, k) not in (None, False) for k in
                      ("model", "session", "ctx", "max", "temp", "threads",
                       "port", "attach", "ask", "dry_run", "harness",
                       "harnesses")) or bool(args.set)
    saved = load_saved()
    if (not flags_given and sys.stdin.isatty() and sys.stdout.isatty()
            and menu.HAS_RAW_TTY):
        if not models:
            print("stratamoe: no model found yet. Install one with the engine's installer,"
                  f" or put a GGUF in {menu.short_path(str(where))}", file=sys.stderr)
            return 1
        return UI(models, saved).run()
    if not flags_given and not menu.HAS_RAW_TTY:
        print("  " + me.c("2", "no raw-mode terminal here, so no menu: using the first"
                              " model. --list, --harnesses, --set, --session NAME"),
              file=sys.stderr)
    return direct(models, saved, args)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print()
        sys.exit(130)
