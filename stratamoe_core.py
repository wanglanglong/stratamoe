#!/usr/bin/env python3
"""
stratamoe -- big MoE on the edge.

A placement planner and terminal chat for mixture-of-experts GGUF models on
machines that cannot hold them whole: the dense trunk and as many expert
layers as fit stay on the GPU, the rest lives in RAM or is paged in from the
NVMe through mmap.

This is not a new inference engine. Every tensor is computed by llama.cpp's
llama-server; stratamoe reads the GGUF tensor table, decides where each part
should live on *this* machine, and drives llama-server with the matching
--n-gpu-layers / --n-cpu-moe flags.

    ./stratamoe_ui.py art
    ./stratamoe_ui.py doctor
    ./stratamoe_ui.py plan MODEL.gguf
    ./stratamoe_ui.py run  MODEL.gguf
    ./stratamoe_ui.py run  MODEL.gguf --ask "hello"     # one turn, then exit

    ./stratamoe_ui.py run  MODEL.gguf --resume FILE    # carry on a kept conversation

    ./stratamoe_ui.py agent MODEL.gguf --dir ~/proj    # chat that can touch files
    ./stratamoe_ui.py run  --url http://127.0.0.1:8080 # chat with an engine already up
    ./stratamoe_ui.py serve MODEL.gguf                 # leave the server up
    ./stratamoe_ui.py harnesses                        # what can talk to it
    ./stratamoe_ui.py harness opencode MODEL.gguf      # ... and hand over
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import urlsplit

# ---------------------------------------------------------------- appearance

class Paint:
    def __init__(self, on: bool) -> None:
        self.on = on

    def __call__(self, code: str, text: str) -> str:
        if not self.on:
            return text
        return f"\033[{code}m{text}\033[0m"

    @property
    def bold(self) -> str: return "\033[1m"
    @property
    def dim(self) -> str: return "\033[2m"
    @property
    def reset(self) -> str: return "\033[0m"


P = Paint(sys.stdout.isatty() and not os.environ.get("NO_COLOR"))


def c(code: str, text: str) -> str:
    return P(code, text)


BANNER_FONT = {
    "E": ["█▀▀▀", "█▀▀▀", "▀▀▀▀"],
    "A": ["█▀▀█", "█▄▄█", "▀  ▀"],
    "S": ["█▀▀▀", "▀▀▀█", "▀▀▀▀"],
    "Y": ["█  █", "▀▄▄▀", " ▀▀ "],
    "M": ["█▀▄▀█", "█ ▀ █", "▀   ▀"],
    "O": ["█▀▀█", "█  █", "▀▀▀▀"],
    " ": ["   ", "   ", "   "],
}


def banner(word: str = "STRATAMOE") -> str:
    rows = [" ".join(BANNER_FONT[ch][r] for ch in word) for r in range(3)]
    return "\n".join(rows)


def human(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def bar(frac: float, width: int = 26) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def box(title: str, lines: list[str], width: int = 62) -> list[str]:
    out = ["  ┌─ " + title + " " + "─" * max(0, width - len(title) - 5) + "┐"]
    for ln in lines:
        pad = max(0, width - 2 - disp_len(ln))
        out.append("  │ " + ln + " " * pad + "│")
    out.append("  └" + "─" * (width - 2) + "┘")
    return out


ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def disp_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


# --------------------------------------------------------------- loading art
#
# A 20 GB model takes a minute or two to load, so the wait gets a scene rather
# than one turning character: a field of twinkling stars with the elapsed time
# underneath. The agent's own dead air (prefill, and a `run` tool) gets the
# same scene through TaskArt below. $STRATAMOE_ANIM picks it -- `stars` (the
# default), or `none` to stay quiet.

STAR_SEEDS = "·   .    ✧     ·  *    .   ⋆  "


def star_field(width: int, step: int, rows: int = 1) -> list[str]:
    """Sparse stars that drift a little and twinkle out of step with each other."""
    out = []
    for row in range(rows):
        seed = STAR_SEEDS * (width // len(STAR_SEEDS) + 2)
        shift = (step // 3 + row * 7) % len(STAR_SEEDS)
        line = seed[shift:shift + width]
        out.append("".join(
            "✧" if (i + step) % 13 == 0 else
            "⋆" if (i + step * 2) % 9 == 0 else ch
            for i, ch in enumerate(line)
        ))
    return out


class LoadingArt:
    """The animation under the banner while llama-server loads the weights.

    draw() repaints the same block in place: the lines are erased and rewritten
    after a cursor-up, so a scene taller than one line does not scroll the
    terminal away. clear() must be called before anything else prints.
    """

    STYLES = ("stars", "none")

    def __init__(self, label: str) -> None:
        style = (os.environ.get("STRATAMOE_ANIM") or "stars").strip().lower()
        self.style = style if style in self.STYLES else "stars"
        self.label = label
        self.step = 0
        self.drawn = 0
        self.tty = sys.stderr.isatty()
        self.color = self.tty and not os.environ.get("NO_COLOR")

    def on(self) -> bool:
        return self.tty and self.style != "none"

    def paint(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def scene(self, status: str) -> list[str]:
        """One frame, already no wider than the terminal and no taller than
        the space a redraw can safely move back up through."""
        cols, height = shutil.get_terminal_size((80, 24))
        width = max(20, min(cols - 2, 68))
        # a short window gets the status line alone rather than a scrolling scene
        rows = ["  " + self.paint("2", line)
                for line in star_field(width, self.step, 3)] if height >= 9 else []
        rows.append("  " + self.paint("2", status))
        return rows

    def draw(self, status: str) -> None:
        lines = self.scene(status)
        out = [f"\033[{self.drawn}A\r"] if self.drawn else ["\r"]
        # the \r matters: in raw mode a bare \n keeps the column, and \033[K
        # would then erase only the tail of the line above
        out += ["\r\033[K" + line + "\n" for line in lines]
        if len(lines) < self.drawn:
            out.append("\033[J")   # the block shrank: wipe what is left
        self.drawn = len(lines)
        sys.stderr.write("".join(out))
        sys.stderr.flush()

    def clear(self) -> None:
        if not self.drawn:
            return
        sys.stderr.write(f"\033[{self.drawn}A\r\033[J")
        sys.stderr.flush()
        self.drawn = 0


class TaskArt:
    """The same scene, for the dead air inside a turn.

    A long tool history can spend a minute prefilling before the first token
    appears, and a `run` tool can take as long, so both waits get the stars.
    Nothing is drawn until the wait has lasted START_AFTER seconds -- a quick
    reply should not flash a scene -- and stop() wipes the block without
    leaving a line behind. It is safe to call stop() twice and to start()
    again afterwards, which is how Tools steps aside for a question.
    """

    START_AFTER = 0.4

    def __init__(self, status: str) -> None:
        self.art = LoadingArt(status)
        self.status = status
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> "TaskArt":
        if not self.art.on() or self.thread is not None:
            return self
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        return self

    def _spin(self) -> None:
        if self.stop_event.wait(self.START_AFTER):
            return          # over before it was worth showing anything
        t0 = time.time()
        while not self.stop_event.is_set():
            self.art.draw(f"{self.status} · {time.time() - t0:.0f}s")
            self.art.step += 1
            self.stop_event.wait(0.12)

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None
        self.art.clear()


# -------------------------------------------------------------------- GGUF

GGUF_MAGIC = b"GGUF"

# ggml type id -> (elements per block, bytes per block)
TYPE_TABLE = {
    0: (1, 4),        # F32
    1: (1, 2),        # F16
    2: (32, 18),      # Q4_0
    3: (32, 20),      # Q4_1
    6: (32, 22),      # Q5_0
    7: (32, 24),      # Q5_1
    8: (32, 34),      # Q8_0
    9: (32, 36),      # Q8_1
    10: (256, 84),    # Q2_K
    11: (256, 110),   # Q3_K
    12: (256, 144),   # Q4_K
    13: (256, 176),   # Q5_K
    14: (256, 210),   # Q6_K
    15: (256, 292),   # Q8_K
    16: (256, 66),    # IQ2_XXS
    17: (256, 74),    # IQ2_XS
    18: (256, 98),    # IQ3_XXS
    19: (256, 50),    # IQ1_S
    20: (32, 18),     # IQ4_NL
    21: (256, 110),   # IQ3_S
    22: (256, 82),    # IQ2_S
    23: (256, 136),   # IQ4_XS
    24: (1, 1),       # I8
    25: (1, 2),       # I16
    26: (1, 4),       # I32
    27: (1, 8),       # I64
    28: (1, 8),       # F64
    29: (256, 56),    # IQ1_M
    30: (1, 2),       # BF16
    34: (256, 54),    # TQ1_0
    35: (256, 66),    # TQ2_0
    39: (32, 17),     # MXFP4
}

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}

SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


class GGUFError(Exception):
    pass


class GGUF:
    """Just enough GGUF reading to get the metadata scalars and tensor table."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.meta: dict[str, object] = {}
        self.tensors: list[dict] = []
        self.version = 0
        self._f = open(self.path, "rb")
        try:
            self._parse()
        finally:
            self._f.close()

    # -- primitives ----------------------------------------------------
    def _exact(self, n: int) -> bytes:
        b = self._f.read(n)
        if len(b) != n:
            raise GGUFError("unexpected end of file (truncated download?)")
        return b

    def _u32(self) -> int:
        return struct.unpack("<I", self._exact(4))[0]

    def _u64(self) -> int:
        return struct.unpack("<Q", self._exact(8))[0]

    def _str(self) -> str:
        n = self._u64()
        if n > 64_000_000:
            raise GGUFError(f"absurd string length {n}")
        return self._exact(n).decode("utf-8", "replace")

    def _value(self, vtype: int, keep: bool = True):
        if vtype == 8:
            s = self._str()
            return s if keep else None
        if vtype == 9:
            atype = self._u32()
            count = self._u64()
            if keep and count <= 16:
                return [self._value(atype, True) for _ in range(count)]
            for _ in range(count):
                self._value(atype, False)
            return None
        fmt = SCALAR.get(vtype)
        if fmt is None:
            raise GGUFError(f"unknown metadata value type {vtype}")
        return struct.unpack(fmt, self._exact(struct.calcsize(fmt)))[0]

    def _parse(self) -> None:
        if self._exact(4) != GGUF_MAGIC:
            raise GGUFError("not a GGUF file (bad magic)")
        self.version = self._u32()
        n_tensors = self._u64()
        n_kv = self._u64()
        if n_kv > 1_000_000 or n_tensors > 1_000_000:
            raise GGUFError("implausible header counts")
        for _ in range(n_kv):
            key = self._str()
            vtype = self._u32()
            self.meta[key] = self._value(vtype, True)
        for _ in range(n_tensors):
            name = self._str()
            n_dims = self._u32()
            if n_dims > 8:
                raise GGUFError(f"tensor {name}: implausible ndim {n_dims}")
            dims = list(struct.unpack(f"<{n_dims}Q", self._exact(8 * n_dims)))
            ttype = self._u32()
            offset = self._u64()
            self.tensors.append(
                {"name": name, "dims": dims, "type": ttype, "offset": offset}
            )

    # -- derived -------------------------------------------------------
    def meta_get(self, *suffixes: str, default=None):
        for suffix in suffixes:
            if suffix in self.meta:
                return self.meta[suffix]
            for key, val in self.meta.items():
                if key.endswith("." + suffix):
                    return val
        return default

    def tensor_bytes(self, t: dict) -> int:
        numel = 1
        for d in t["dims"]:
            numel *= int(d)
        blk, size = TYPE_TABLE.get(t["type"], (None, None))
        if blk is None:
            # unknown quant: assume ~4.5 bits/element and say so
            return int(numel * 0.5625)
        return (numel // blk) * size

    @property
    def declared_bytes(self) -> int:
        return sum(self.tensor_bytes(t) for t in self.tensors)


EXPERT_RE = re.compile(r"exps", re.IGNORECASE)
PLE_RE = re.compile(r"per_layer_token_embd|per_layer_model_proj", re.IGNORECASE)
LAYER_RE = re.compile(r"blk\.(\d+)\.")


SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_parts(path: Path) -> list[Path]:
    """Every file of a split GGUF, in order (a single-file model returns itself)."""
    m = SPLIT_RE.search(path.name)
    if not m:
        return [path]
    total = int(m.group(2))
    stem = path.name[: m.start()]
    parts = [path.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf")
             for i in range(1, total + 1)]
    missing = [p.name for p in parts if not p.is_file()]
    if missing:
        raise GGUFError("missing part(s): " + ", ".join(missing))
    return parts


class ModelInfo:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.part_paths = split_parts(self.path)
        first = GGUF(self.part_paths[0])
        self.arch = str(first.meta_get("general.architecture", default="?"))
        self.name = str(first.meta_get("general.name", default=self.path.stem))
        self.block_count = int(first.meta_get("block_count", default=0) or 0)
        self.expert_count = int(first.meta_get("expert_count", default=0) or 0)
        self.expert_used = int(first.meta_get("expert_used_count", default=0) or 0)
        self.quant = "?"
        self.dense_bytes = 0
        self.expert_bytes = 0
        self.ple_bytes = 0          # per-layer token embeddings: a lookup table
        self.expert_layers: set[int] = set()
        self.layer_keys: set[int] = set()
        self.unknown_types: set[int] = set()
        self.tensor_count = 0
        counts: dict[int, int] = {}

        # a split GGUF keeps its tensors spread over the parts: read them all
        for part in self.part_paths:
            g = GGUF(part)
            self.tensor_count += len(g.tensors)
            for t in g.tensors:
                nbytes = g.tensor_bytes(t)
                counts[t["type"]] = counts.get(t["type"], 0) + nbytes
                if t["type"] not in TYPE_TABLE:
                    self.unknown_types.add(t["type"])
                m = LAYER_RE.search(t["name"])
                if m:
                    self.layer_keys.add(int(m.group(1)))
                if EXPERT_RE.search(t["name"]):
                    self.expert_bytes += nbytes
                    if m:
                        self.expert_layers.add(int(m.group(1)))
                elif PLE_RE.search(t["name"]):
                    # a token-indexed table, read a few rows at a time: it looks
                    # dense by size but must stay off the card and out of the
                    # "trunk fits in VRAM" decision
                    self.ple_bytes += nbytes
                else:
                    self.dense_bytes += nbytes

        self.declared_bytes = self.dense_bytes + self.expert_bytes + self.ple_bytes
        self.file_bytes = sum(p.stat().st_size for p in self.part_paths)

        if counts:
            ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            top = TYPE_NAMES.get(ranked[0][0], f"type{ranked[0][0]}")
            others = [TYPE_NAMES.get(k, f"type{k}") for k, v in ranked[1:]
                      if v > self.declared_bytes * 0.05]
            self.quant = top if not others else f"mixed {top}/{'/'.join(others)}"

        if not self.expert_layers and self.expert_count:
            self.expert_layers = set(self.layer_keys)

    @property
    def layers(self) -> int:
        return self.block_count or (max(self.layer_keys) + 1 if self.layer_keys else 0)

    @property
    def expert_layer_count(self) -> int:
        return len(self.expert_layers)

    @property
    def is_moe(self) -> bool:
        return self.expert_bytes > 0

    @property
    def experts_per_layer(self) -> int:
        if self.expert_count:
            return self.expert_count
        return 0

    def bytes_to_tokens(self) -> float:
        """Rough bits per weight, for showing how squeezed the model is."""
        return self.declared_bytes

    def kv_per_ctx(self) -> float:
        """Estimated KV cache bytes per token of context, f16 cache."""
        g = GGUF(self.part_paths[0])
        n_layer = int(g.meta_get("block_count", default=self.layers) or self.layers)
        embed = int(g.meta_get("embedding_length", default=0) or 0)
        heads = int(g.meta_get("attention.head_count", default=0) or 0)
        kv_heads = g.meta_get("attention.head_count_kv", default=None)
        if isinstance(kv_heads, list) and kv_heads:
            kv_heads = max(int(x) for x in kv_heads)
        kv_heads = int(kv_heads or heads or 0)
        if not embed or not heads or not kv_heads:
            return 512 * 1024 / 4096  # 0.5 MB/token fallback
        head_dim = embed // heads
        return 2 * n_layer * kv_heads * head_dim * 2


# ---------------------------------------------------------------- hardware

def meminfo() -> tuple[float, float]:
    total = avail = 0.0
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    return total, avail


def vram_sysfs() -> list[tuple[str, float, float]]:
    out: list[tuple[str, float, float]] = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total")):
        try:
            total = float(card.read_text().strip())
        except (OSError, ValueError):
            continue
        if total <= 0:
            continue
        # used is not always readable: then the card is taken as empty, but
        # when it is there the free figure must be the free one, or a plan
        # piles onto a model that is already resident
        used = 0.0
        try:
            used = float((card.parent / "mem_info_vram_used").read_text().strip())
        except (OSError, ValueError):
            pass
        out.append((card.parts[-3], total, max(0.0, total - used)))
    return out


DEVICE_RE = re.compile(r"^\s*(\S+):\s+(.+?)\s+\((\d+) MiB,\s*(\d+) MiB free\)")


def gpu_devices(binary: str) -> list[dict]:
    """Ask llama.cpp what it can actually use (Vulkan/CUDA aware)."""
    try:
        proc = subprocess.run(
            [binary, "--list-devices"], capture_output=True, text=True, timeout=25
        )
        text = proc.stdout + proc.stderr
    except (OSError, subprocess.SubprocessError):
        text = ""
    found = []
    for line in text.splitlines():
        m = DEVICE_RE.match(line)
        if m:
            found.append(
                {
                    "id": m.group(1),
                    "name": m.group(2),
                    "total": int(m.group(3)) * 1024 * 1024,
                    "free": int(m.group(4)) * 1024 * 1024,
                }
            )
    if found:
        return found
    return [
        {"id": uid, "name": uid, "total": total, "free": free}
        for uid, total, free in vram_sysfs()
    ]


def llama_binary(explicit: str | None = None) -> str:
    cand = explicit or os.environ.get("STRATAMOE_SERVER") or "llama-server"
    path = shutil.which(cand)
    if not path:
        raise SystemExit(
            c("31", f"stratamoe: cannot find {cand}.")
            + "\n  Install llama.cpp, or pass --server /path/to/llama-server"
        )
    return path


# -------------------------------------------------------------------- plan

RESERVE_VRAM = 768 * 1024 * 1024   # desktop/compositor headroom
RESERVE_RAM = 1536 * 1024 * 1024   # OS + the rest of the session

# An MoE whose experts do not fit in RAM reads them from the NVMe on every
# token, and routing is skewed: a few experts take most of the calls. llama.cpp
# can keep a VRAM cache of the CPU-resident experts (--moe-cache-mib), and on
# this box that is worth more than another static layer: measured 8.9 tok/s
# without it, 20-22 tok/s with 768-1536 MiB. Past ~2 GiB the card starts
# spilling into host memory and decode falls off a cliff, so it is capped.
CACHE_MIN = 256 * 1024 * 1024      # below this the cache is not worth a flag
CACHE_MAX = 1536 * 1024 * 1024     # past ~2 GiB measured decode falls off a cliff
CACHE_RESERVE = 768 * 1024 * 1024  # held back while placing static expert layers


class Plan:
    def __init__(self, info: ModelInfo, ram_total: float, ram_free: float,
                 vram_total: float, vram_free: float, ctx: int,
                 cache_override: int = -1) -> None:
        self.info = info
        self.ram_total = ram_total
        self.ram_free = ram_free
        self.vram_total = vram_total
        self.vram_free = vram_free
        self.ctx = ctx

        self.kv = info.kv_per_ctx() * ctx
        self.per_layer_expert = (
            info.expert_bytes / info.expert_layer_count
            if info.expert_layer_count else 0.0
        )

        gpu_space = max(0.0, vram_free - self.kv - RESERVE_VRAM)
        self.ngl = 0
        self.gpu_expert_layers = 0
        self.moe_cache = 0
        dense_fits = info.dense_bytes <= gpu_space

        static_space = gpu_space
        if info.is_moe and dense_fits:
            # hold part of the card back for the hot-expert cache before
            # deciding which layers get to live there permanently: a static
            # layer is only warm if routing happens to pick it
            static_space = max(0.0, gpu_space - CACHE_RESERVE)

        if dense_fits:
            self.ngl = info.layers
            leftover = static_space - info.dense_bytes
            if self.per_layer_expert > 0:
                self.gpu_expert_layers = int(
                    min(info.expert_layer_count, math.floor(leftover / self.per_layer_expert))
                )
        elif gpu_space > 0 and info.dense_bytes > 0:
            self.ngl = int(max(0, math.floor(info.layers * gpu_space / info.dense_bytes * 0.9)))

        self.n_cpu_moe = max(0, info.expert_layer_count - self.gpu_expert_layers)

        if dense_fits:
            self.static_vram = (info.dense_bytes
                                + self.gpu_expert_layers * self.per_layer_expert)
        else:
            self.static_vram = gpu_space

        want_cache = 0
        if info.is_moe and dense_fits:
            headroom = min(CACHE_MAX, max(0.0, gpu_space - self.static_vram))
            want_cache = headroom if headroom >= CACHE_MIN else 0
        if cache_override >= 0 and info.is_moe:
            # a dense model has no CPU-resident experts to cache; llama.cpp
            # rejects the flag outright, so never let an override add it
            want_cache = cache_override * 1024 * 1024
        self.moe_cache = int(want_cache)
        self.vram_used = self.static_vram + self.kv + self.moe_cache
        cpu_experts = self.n_cpu_moe * self.per_layer_expert
        # per_layer_token_embd is a token-indexed lookup table: llama.cpp reads
        # the rows for the tokens in the batch -- a few kilobytes -- however
        # large the table is. Counting its file size as residency (10.7 GB on
        # Qwen4-35B-A3B) made a model that fits in RAM look like it streamed,
        # which turned on DirectIO and cost the whole GPU placement.
        self.ram_used = cpu_experts + \
            (0 if dense_fits else max(0.0, info.dense_bytes - gpu_space))
        self.streaming = self.ram_used > max(0.0, ram_free - RESERVE_RAM)
        # DirectIO keeps a streaming model out of the page cache so the mmap'd
        # tail cannot evict the resident expert layers. It reads the CPU-side
        # weights into anonymous memory, the per-layer lookup table included,
        # so it only pays off -- and only fits -- when the file is bigger than
        # RAM and that whole set is smaller than it. A Qwen4 model whose 10.7 GB
        # table and 9.4 GB of experts together exceed RAM dies on the load with
        # vk::Queue::submit: ErrorDeviceLost, measured on RADV/Navi14. The
        # advanced flags can still force it either way.
        eager = self.ram_used + info.ple_bytes
        self.dio = info.file_bytes > ram_free and eager <= ram_free

    def flags(self) -> list[str]:
        f = ["-ngl", str(self.ngl)]
        if self.info.is_moe:
            f += ["--n-cpu-moe", str(self.n_cpu_moe)]
        if self.moe_cache > 0:
            f += ["--moe-cache-mib", str(self.moe_cache // (1024 * 1024))]
        if self.info.ple_bytes:
            # never worth a VRAM slot: it is bigger than the card
            f += ["-ot", "per_layer_token_embd=CPU"]
        if self.dio:
            # Reading experts past RAM through the page cache evicts the ones
            # that are resident, so every token re-reads both. DirectIO takes
            # the model out of the page cache entirely: measured prefill
            # 21.6 -> 39.2 tok/s on the 19.8 GiB model that does not fit.
            f += ["-lm", "dio"]
        f += ["-c", str(self.ctx)]
        f += ["--no-warmup"]
        return f

    def command(self, binary: str, port: int, alias: str | None = None) -> list[str]:
        cmd = [
            binary, "-m", str(self.info.path),
            "--host", "127.0.0.1", "--port", str(port),
        ]
        if alias:
            # a stable id for /v1/models: harness configs are written once, not
            # per model file
            cmd += ["--alias", alias]
        return cmd + self.flags() + [
            # llama.cpp stops dead at the window by default, which cuts a long
            # reply off mid-sentence. Shifting the window instead keeps the
            # answer going: the oldest tokens slide out, the reply does not
            # end. `-c` is still the KV cache in VRAM, not a length limit.
            "--context-shift",
        ]


def make_plan(info: ModelInfo, ctx: int, gpus: list[dict],
              cache_mib: int = -1, ngl: int | None = None,
              cpu_moe: int | None = None, dio: str = "auto") -> Plan:
    ram_total, ram_free = meminfo()
    if gpus:
        vram_total = sum(g["total"] for g in gpus)
        vram_free = sum(g["free"] for g in gpus)
    else:
        vram_total = vram_free = 0.0
    plan = Plan(info, ram_total, ram_free, vram_total, vram_free, ctx, cache_mib)
    return override_placement(plan, ngl, cpu_moe, dio)


def override_placement(plan: Plan, ngl: int | None = None,
                       cpu_moe: int | None = None, dio: str = "auto") -> Plan:
    """Apply the advanced flags to a plan; None or "auto" keeps the planner."""
    info = plan.info
    if ngl is not None:
        plan.ngl = max(0, min(ngl, info.layers))
    if cpu_moe is not None and info.is_moe:
        plan.n_cpu_moe = max(0, min(cpu_moe, info.expert_layer_count))
        plan.gpu_expert_layers = max(0, info.expert_layer_count - plan.n_cpu_moe)
    if dio in ("on", "off"):
        plan.dio = dio == "on"
    return plan


def render_plan(plan: Plan | Remote) -> str:
    if isinstance(plan, Remote):
        # no local weights and no flags of ours: the engine that is already up
        # decided the placement when it started, and owns the card
        return "\n".join([
            "",
            "  " + c("1", "attached") + "  " + plan.base
            + c("2", f"   {plan.model}"),
            "  " + c("2", f"window      {plan.ctx} tokens, as that engine reports it"),
            "  " + c("2", "stratamoe starts nothing here: Chat, /plan and the history"
                          " are the same, the placement is the engine's"),
            "",
        ])
    info = plan.info
    lines: list[str] = []
    lines.append("")
    lines.append("  " + c("2", f"{info.name}  ·  {info.arch}  ·  {info.quant}"))
    parts = (f"  ({len(info.part_paths)} parts)" if len(info.part_paths) > 1 else "")
    facts = [
        f"file        {human(info.file_bytes)}{parts}",
        f"dense trunk {human(info.dense_bytes)}",
        f"experts     {human(info.expert_bytes)}"
        + (f"  ({info.expert_layer_count} layers"
           + (f", {info.experts_per_layer} experts, {info.expert_used} per token"
              if info.experts_per_layer else "") + ")"
           if info.is_moe else "  (none: dense model)"),
        f"PLE table   {human(info.ple_bytes)}  (per-layer token embeddings, read per token)"
        if info.ple_bytes else None,
        f"context     {plan.ctx} tokens  (KV cache ~{human(plan.kv)})",
        f"hot cache   {human(plan.moe_cache)} of CPU experts kept in VRAM"
        if plan.moe_cache else None,
    ]
    for f in facts:
        if f:
            lines.append("  " + c("2", f))
    if info.unknown_types:
        lines.append("  " + c("33", f"warning: unknown quant type ids {sorted(info.unknown_types)}, sizes estimated"))
    lines.append("")

    if plan.vram_total > 0:
        frac = plan.vram_used / plan.vram_total
        if info.is_moe:
            vram_note = (f"trunk + {plan.gpu_expert_layers}/{info.expert_layer_count} "
                         f"expert layers + KV")
            if plan.moe_cache:
                vram_note += f" + {human(plan.moe_cache)} cache"
        elif plan.ngl >= info.layers:
            vram_note = "whole model on the GPU"
        else:
            vram_note = f"{plan.ngl}/{info.layers} layers on the GPU, the rest in RAM"
        lines += box(
            f"VRAM {human(plan.vram_total)}",
            [c("36", bar(frac)) + f" {human(plan.vram_used)}", vram_note],
        )
    else:
        lines += box("GPU", [c("33", "none detected, everything runs on the CPU")])

    ram_frac = min(1.0, plan.ram_used / plan.ram_total) if plan.ram_total else 0
    if info.is_moe:
        ram_note = f"{plan.n_cpu_moe} expert layers on the CPU"
    elif plan.ngl >= info.layers:
        ram_note = "nothing to stage"
    else:
        ram_note = f"{info.layers - plan.ngl} layers in RAM"
    lines += box(
        f"RAM {human(plan.ram_total)}",
        [
            c("32" if not plan.streaming else "33", bar(ram_frac))
            + f" {human(plan.ram_used)} resident",
            ram_note,
        ],
    )

    stream_note = (
        c("33", "experts beyond RAM are paged in from the NVMe (mmap)")
        if plan.streaming
        else c("2", "weights fit in RAM + VRAM; only the lookup table is paged")
    )
    lines += box(
        "NVMe",
        [f"{human(info.file_bytes)} GGUF, mmap'd", stream_note],
    )
    lines.append("")
    lines.append("  " + c("2", "flags") + "  " + " ".join(plan.flags()))
    return "\n".join(lines)


# ------------------------------------------------------------------ server

class Server:
    def __init__(self, cmd: list[str], port: int, log_path: Path,
                 model_path: Path | str | None = None,
                 base: str | None = None) -> None:
        self.cmd = cmd
        self.port = port
        self.log_path = log_path
        self.model_path = model_path
        # set when this Server did not start anything: an attached engine can
        # be on another host, so its root is carried rather than assumed
        self._base = base
        self.proc: subprocess.Popen | None = None
        self.last_timings: dict = {}

    @property
    def base(self) -> str:
        return self._base or f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab", buffering=0)
        self._log.write(
            f"\n=== {time.strftime('%F %T')} {' '.join(self.cmd)}\n".encode()
        )
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )

    def wait_ready(self, timeout: float = 1800.0) -> None:
        stop = threading.Event()
        size = 0
        try:
            size = os.path.getsize(self.model_path) if self.model_path else 0
        except OSError:
            size = 0
        where = f"on {human(self._vram())} GPU"
        art = LoadingArt(f"loading {human(size)} {where}" if size else f"loading {where}")
        spin = threading.Thread(target=self._spinner, args=(stop, art), daemon=True)
        spin.start()
        started = time.time()

        def halt() -> None:
            """Stop the animation and leave the cursor where it started."""
            stop.set()
            spin.join(timeout=1.0)
            art.clear()

        try:
            while True:
                if self.proc is not None and self.proc.poll() is not None:
                    halt()
                    raise SystemExit(
                        c("31", "llama-server exited during load.") +
                        f"\n  log: {self.log_path}\n" + tail(self.log_path, 15)
                    )
                try:
                    with urlrequest.urlopen(self.base + "/health", timeout=2) as r:
                        body = json.loads(r.read() or b"{}")
                        if body.get("status") == "ok":
                            halt()
                            sys.stderr.write(
                                c("2", f"  ready in {time.time() - started:.0f}s") + "\n"
                            )
                            return
                except (urlerror.URLError, OSError, json.JSONDecodeError, ValueError):
                    pass
                if time.time() - started > timeout:
                    halt()
                    raise SystemExit(c("31", "timed out waiting for llama-server"))
                time.sleep(1.0)
        finally:
            stop.set()

    def _spinner(self, stop: threading.Event, art: LoadingArt) -> None:
        if not art.on():
            return          # piped or redirected: no animation to draw on
        t0 = time.time()
        while not stop.is_set():
            art.draw(f"{art.label} · {time.time() - t0:.0f}s")
            art.step += 1
            stop.wait(0.12)
        art.clear()

    def _vram(self) -> float:
        return sum(g["total"] for g in CURRENT_GPUS) if CURRENT_GPUS else 0.0

    def model_id(self) -> str:
        try:
            with urlrequest.urlopen(self.base + "/v1/models", timeout=10) as r:
                data = json.loads(r.read())
            if data.get("data"):
                return data["data"][0]["id"]
        except Exception:
            pass
        return "local"

    def stream(self, messages: list[dict], temp: float = 0.7, top_p: float = 0.95,
               max_tokens: int = 0):
        body = {
            "model": self.model_id(),
            "messages": messages,
            "stream": True,
            "temperature": temp,
            "top_p": top_p,
        }
        # no cap unless one was asked for: 0 (and any negative value) leaves
        # max_tokens out, and llama-server writes until the model stops
        if max_tokens > 0:
            body["max_tokens"] = max_tokens
        self.last_timings = {}
        payload = json.dumps(body).encode()
        req = urlrequest.Request(
            self.base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urlrequest.urlopen(req, timeout=3600)
        except urlerror.HTTPError as exc:
            # llama-server explains a refusal in the body; the chat shows the
            # sentence instead of a traceback
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
            except OSError:
                pass
            try:
                raise RuntimeError(json.loads(detail)["error"]["message"]) from None
            except (ValueError, KeyError, TypeError):
                raise RuntimeError(detail.strip() or str(exc)) from None
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if "error" in obj:
                    raise RuntimeError(obj["error"].get("message", str(obj["error"])))
                if obj.get("timings"):
                    # llama.cpp's own measurement, far better than guessing
                    self.last_timings = obj["timings"]
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    # thinking models put their scratchpad in reasoning_content
                    piece = delta.get("content") or delta.get("reasoning_content")
                    if piece:
                        yield piece

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


CURRENT_GPUS: list[dict] = []


def tail(path: Path, n: int = 20) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    out = []
    for ln in lines[-n:]:
        out.append("    " + c("2", ln))
    return "\n".join(out)


# ----------------------------------------------------------------- history
#
# Every chat keeps its turns under $XDG_DATA_HOME/stratamoe/history, one JSON
# file per conversation, rewritten after each turn -- `/exit` is not the only
# way a conversation ends, and the one you interrupted yesterday is exactly the
# one you want to find again. stratamoe's left-arrow panel reads these files, and
# `--resume` feeds one back into a new chat.

def history_dir() -> Path:
    override = os.environ.get("STRATAMOE_HISTORY", "").strip()
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_DATA_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".local" / "share"
    return root / "stratamoe" / "history"


HISTORY_KEEP = 200          # files: the oldest go first
HISTORY_TURN_CHARS = 20000  # one message is clipped to this when recorded


class Transcript:
    """The turns of one conversation, on disk while it is still going."""

    def __init__(self, info: ModelInfo, kind: str, root: str = "",
                 resume: str = "") -> None:
        self.info = info
        self.kind = kind
        self.root = root
        self.resume = resume
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.turns: list[dict] = []
        if resume:
            # a resumed chat's file holds the whole conversation, not just the
            # turns added since -- so resuming twice does not lose the start
            for turn in load_transcript(resume).get("turns") or []:
                role, text = turn.get("role"), turn.get("content")
                if role in ("user", "assistant") and isinstance(text, str) and text.strip():
                    self.turns.append({"role": role,
                                       "content": text[:HISTORY_TURN_CHARS],
                                       "at": str(turn.get("at") or "")})
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", info.path.stem).strip("-")[:60]
        # the milliseconds keep two chats started in the same second apart, and
        # still sort as the time they began
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        # the serial is always there and always before the name, so two files
        # of the same millisecond still sort the way they were written
        serial = 0
        while True:
            self.path = history_dir() / f"{stamp}-{serial:02d}-{safe or 'chat'}.json"
            if not self.path.exists():
                break
            serial += 1
        self.flush()
        self._prune()

    def add(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if role not in ("user", "assistant") or not text:
            return
        self.turns.append({"role": role, "content": text[:HISTORY_TURN_CHARS],
                           "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.flush()

    def flush(self) -> None:
        body = {"model": self.info.name, "path": str(self.info.path),
                "quant": self.info.quant, "kind": self.kind, "root": self.root,
                "resumed_from": self.resume, "started": self.started,
                "turns": self.turns}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # write-then-rename: an interrupted run leaves the last good file
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(body, indent=1))
            tmp.replace(self.path)
        except OSError:
            pass        # a read-only home must not stop the conversation

    def _prune(self) -> None:
        try:
            files = sorted(history_dir().glob("*.json"))
        except OSError:
            return
        for old in files[:-HISTORY_KEEP]:
            if old != self.path:
                try:
                    old.unlink()
                except OSError:
                    pass


def load_transcript(path: Path | str) -> dict:
    """One kept conversation, or {} when it has gone or been broken."""
    try:
        data = json.loads(Path(str(path)).expanduser().read_text())
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if not isinstance(data.get("turns"), list):
        data["turns"] = []
    return data


def recent_history(limit: int = 80) -> list[dict]:
    """The newest conversations first, each with the file it came from."""
    try:
        paths = sorted(history_dir().glob("*.json"), reverse=True)[:limit]
    except OSError:
        return []
    out: list[dict] = []
    for path in paths:
        data = load_transcript(path)
        if data:
            data["file"] = str(path)
            out.append(data)
    return out


def history_turns(path: Path | str) -> list[dict]:
    """Just role/content, the shape llama-server's messages take."""
    turns: list[dict] = []
    for turn in load_transcript(path).get("turns") or []:
        role, text = turn.get("role"), turn.get("content")
        if role in ("user", "assistant") and isinstance(text, str) and text.strip():
            turns.append({"role": role, "content": text})
    return turns


# -------------------------------------------------------------------- chat

HELP = """  /help    this list
  /plan    reprint the placement diagram
  /reset   forget the conversation
  /exit    quit (also Ctrl-D)
"""

# ------------------------------------------------------------- the window
#
# `-c` is the KV cache in VRAM, not a length limit: the server is started with
# --context-shift, so a reply that reaches the end of the window slides it and
# keeps going instead of stopping mid-sentence. What the window does still
# bound is the prompt, and a conversation that has grown past it would be
# refused outright. So the oldest turns are dropped from the prompt (the kept
# chat on disk is untouched), leaving room for the answer to the newest one.

CHARS_PER_TOKEN = 4         # a rough window is enough; errs on the small side


def est_tokens(text: str | None) -> int:
    """Roughly how much of the window a message takes."""
    return max(1, len(str(text or "")) // CHARS_PER_TOKEN)


def fit_history(history: list[dict], ctx: int, share: int = 2) -> int:
    """Drop the oldest turns until the prompt fits 1/share of the window.

    The other share is left for the answer, so a question asked after a long
    conversation still has room to be answered. The system prompt stays (the
    agent's tools live there) and so does the newest turn. Returns how many
    turns went, for the caller to mention.
    """
    room = max(512, ctx // share)
    first = 1 if history and history[0].get("role") == "system" else 0
    total = sum(est_tokens(m.get("content")) for m in history)
    dropped = 0
    while total > room and len(history) - first > 1:
        total -= est_tokens(history.pop(first).get("content"))
        dropped += 1
    # a chat template that wants user/assistant pairs will not take a stray
    # assistant turn at the front
    while len(history) - first > 1 and history[first].get("role") != "user":
        history.pop(first)
        dropped += 1
    return dropped


def chat(server: Server, plan: Plan, prompt: str | None, temp: float,
         max_tokens: int = 0, resume: str = "") -> None:
    history: list[dict] = history_turns(resume) if resume else []
    track = Transcript(plan.info, "chat", resume=resume)
    print(render_plan(plan))
    print()
    if history:
        print("  " + c("2", f"resumed {len(history)} turns from "
                          f"{Path(resume).name}"))
        print()
    print("  " + c("2", "type /help for commands, /exit to quit"))
    print()

    def turn(user: str) -> None:
        history.append({"role": "user", "content": user})
        track.add("user", user)
        gone = fit_history(history, plan.ctx)
        if gone:
            # the kept transcript still has them: only the prompt forgets
            print("  " + c("2", f"forgot {gone} old turns to fit the window"))
        t0 = None
        chars = 0
        answer = []
        thinking = TaskArt("thinking")
        try:
            thinking.start()
            for piece in server.stream(history, temp, max_tokens=max_tokens):
                if t0 is None:
                    # the scene stood in for the marker; the reply takes over
                    thinking.stop()
                    sys.stdout.write(c("36", "  ◆ "))
                    t0 = time.time()
                sys.stdout.write(piece)
                sys.stdout.flush()
                chars += len(piece)
                answer.append(piece)
        except KeyboardInterrupt:
            thinking.stop()
            print(c("33", "  [interrupted]"))
        except RuntimeError as exc:
            thinking.stop()
            print("\n" + c("31", f"  server error: {exc}"))
            history.pop()
            return
        finally:
            thinking.stop()
        print()
        tm = server.last_timings
        if answer and tm.get("predicted_per_second"):
            line = (f"{tm.get('predicted_n', 0)} tok · "
                    f"{tm['predicted_per_second']:.2f} tok/s")
            if tm.get("prompt_per_second"):
                line += (f" · prefill {tm.get('prompt_n', 0)} tok at "
                         f"{tm['prompt_per_second']:.2f} tok/s")
            print("  " + c("2", line))
        elif t0 is not None and answer:
            dt = max(1e-6, time.time() - t0)
            toks = max(1, chars // 4)
            print("  " + c("2", f"~{toks} tok · {toks / dt:.1f} tok/s · {dt:.1f}s"))
        history.append({"role": "assistant", "content": "".join(answer)})
        track.add("assistant", "".join(answer))
        print()

    if prompt is not None:
        turn(prompt)
        return

    while True:
        try:
            user = input(c("32", "  › "))
        except (EOFError, KeyboardInterrupt):
            print()
            return
        user = user.strip()
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return
        if user == "/help":
            print(HELP)
            continue
        if user == "/plan":
            print(render_plan(plan))
            continue
        if user == "/reset":
            history.clear()
            print("  " + c("2", "conversation cleared"))
            continue
        turn(user)


# ------------------------------------------------------------------- tools
#
# `stratamoe agent` gives the model five tools and a room of its own. Every path
# goes through Sandbox, which refuses anything outside the directory the tool
# was started in; writes and commands are confirmed first, because a 1.7-bit
# quant at the wheel of a shell is not a thing to take on trust.

READ_BYTES = 48 * 1024
READ_LINES = 160
READ_LINES_MAX = 500
GREP_HITS = 60
RUN_BYTES = 6000
LS_ENTRIES = 200
RUN_TIMEOUT = 180
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
             "build", ".mypy_cache", ".pytest_cache", ".idea", ".next"}
BINARY_SUFFIX = {".gguf", ".bin", ".png", ".jpg", ".jpeg", ".gif", ".webp",
                 ".mp3", ".mp4", ".zip", ".gz", ".xz", ".so", ".o", ".a",
                 ".pyc", ".whl", ".safetensors"}


class ToolError(Exception):
    pass


class Sandbox:
    """The one directory a model may touch, and nothing outside it."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ToolError(f"not a directory: {self.root}")

    def path(self, raw: str) -> Path:
        raw = (raw or ".").strip().strip('"\'')
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = self.root / p
        try:
            p = p.resolve()
        except OSError as exc:
            raise ToolError(str(exc))
        # resolve() follows symlinks, so a link out of the tree is refused too
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"{raw!r} is outside {self.root}")
        return p

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.root)) or "."
        except ValueError:
            return str(p)


class Tools:
    def __init__(self, box: Sandbox, auto: bool = False) -> None:
        self.box = box
        self.auto = auto
        # the animation agent_chat runs while this tool is working, if any
        self.busy: TaskArt | None = None

    # -- dispatch ------------------------------------------------------
    def summary(self, call: dict) -> str:
        name, a = call["name"], call["args"]
        if name == "read":
            span = f" {a.get('start', '1')}-{a.get('end', '')}".rstrip("-")
            return f"read {a.get('path', '.')}{span}"
        if name == "grep":
            return f"grep {a.get('pattern', '')!r} in {a.get('path', '.')}"
        if name == "write":
            return f"write {a.get('path', '?')}"
        if name == "run":
            return f"run {a.get('cmd', a.get('command', ''))}"
        return f"{name or '?'} {a.get('path', '')}".strip()

    def run(self, call: dict) -> str:
        name, args, body = call["name"], call["args"], call["body"]
        handlers = {"ls": self._ls, "read": self._read, "grep": self._grep,
                    "write": self._write, "run": self._run}
        handler = handlers.get(name)
        if handler is None:
            return f"error: unknown tool {name!r}; the tools are ls, read, grep, write, run"
        try:
            return handler(args, body)
        except ToolError as exc:
            return f"error: {exc}"
        except OSError as exc:
            return f"error: {exc}"

    def ask(self, question: str) -> bool:
        if self.auto:
            return True
        if not sys.stdin.isatty():
            return False
        if self.busy is not None:
            self.busy.stop()    # the scene must not draw over the question
        sys.stdout.write("  " + c("33", f"{question} [y/N] "))
        sys.stdout.flush()
        try:
            return sys.stdin.readline().strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            return False
        finally:
            if self.busy is not None:
                self.busy.start()   # and it comes back for the rest of the work

    # -- the tools -----------------------------------------------------
    def _ls(self, a: dict, _body: str) -> str:
        p = self.box.path(a.get("path", "."))
        if p.is_file():
            return f"{self.box.rel(p)} is a file; use read"
        if not p.is_dir():
            raise ToolError(f"no such directory: {a.get('path', '.')}")
        rows: list[str] = []
        for q in sorted(p.iterdir(), key=lambda q: (q.is_file(), q.name.lower())):
            if q.is_dir():
                rows.append(f"  {q.name}/")
            else:
                try:
                    size = q.stat().st_size
                except OSError:
                    size = 0
                rows.append(f"  {human(size):>10}  {q.name}")
        total = len(rows)
        more = ""
        if total > LS_ENTRIES:
            more = f"\n  … {total - LS_ENTRIES} more"
            rows = rows[:LS_ENTRIES]
        return f"{self.box.rel(p)}: {total} entries\n" + "\n".join(rows) + more

    def _read(self, a: dict, _body: str) -> str:
        p = self.box.path(a.get("path", ""))
        if not p.is_file():
            raise ToolError(f"no such file: {a.get('path', '')}")
        if p.stat().st_size > 8 * 1024 * 1024:
            raise ToolError("file is over 8 MB; use grep, or read a line range")
        data = p.read_bytes()
        if b"\0" in data[:4096]:
            raise ToolError("binary file")
        lines = data.decode("utf-8", "replace").splitlines()
        if not lines:
            return f"{self.box.rel(p)}: empty file"
        try:
            lo = max(1, int(a.get("start") or 1))
            hi = int(a.get("end") or 0) or lo + READ_LINES - 1
        except ValueError:
            raise ToolError("start and end must be line numbers")
        hi = min(len(lines), max(lo, hi), lo + READ_LINES_MAX - 1)
        body = "\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(lo, hi + 1))
        if len(body) > READ_BYTES:
            body = body[:READ_BYTES] + "\n… truncated"
        return f"{self.box.rel(p)}: lines {lo}-{hi} of {len(lines)}\n{body}"

    def _files(self, base: Path):
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if not p.is_file() or p.suffix.lower() in BINARY_SUFFIX:
                continue
            try:
                if p.stat().st_size > 2 * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield p

    def _grep(self, a: dict, _body: str) -> str:
        pattern = a.get("pattern") or a.get("text") or ""
        if not pattern:
            raise ToolError("grep needs pattern=")
        base = self.box.path(a.get("path", "."))
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits: list[str] = []
        for path in ([base] if base.is_file() else self._files(base)):
            try:
                text = path.read_text(errors="replace")
            except OSError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self.box.rel(path)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= GREP_HITS:
                        return (f"grep {pattern!r}: stopped at {GREP_HITS} matches\n"
                                + "\n".join(hits))
        if not hits:
            return f"grep {pattern!r}: no matches"
        return f"grep {pattern!r}: {len(hits)} matches\n" + "\n".join(hits)

    def _write(self, a: dict, body: str) -> str:
        raw = a.get("path") or ""
        if not raw:
            raise ToolError("write needs path=")
        p = self.box.path(raw)
        if p.is_dir():
            raise ToolError(f"{raw} is a directory")
        data = body
        lines = data.count("\n") + (1 if data and not data.endswith("\n") else 0)
        print("  " + c("36", f"✎ write {self.box.rel(p)}")
              + c("2", f"  {lines} lines, {len(data)} bytes"))
        for ln in data.splitlines()[:12]:
            print("    " + c("2", ln[:200]))
        if lines > 12:
            print("    " + c("2", f"… +{lines - 12} more lines"))
        if not self.ask("write this file?"):
            return "refused by the user: the file was not written"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        return f"wrote {len(data)} bytes ({lines} lines) to {self.box.rel(p)}"

    def _run(self, a: dict, _body: str) -> str:
        cmd = a.get("cmd") or a.get("command") or ""
        if not cmd:
            raise ToolError("run needs cmd=")
        print("  " + c("36", f"$ {cmd}") + c("2", f"   in {self.box.root}"))
        if not self.ask("run this command?"):
            return "refused by the user: the command was not run"
        try:
            proc = subprocess.run(cmd, shell=True, cwd=self.box.root,
                                  capture_output=True, text=True, timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            return f"error: timed out after {RUN_TIMEOUT}s"
        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > RUN_BYTES:
            out = out[:RUN_BYTES] + f"\n… truncated ({len(out)} bytes)"
        return f"exit {proc.returncode}\n{out.strip() or '(no output)'}"


# The model is told to answer with either one tool tag or plain prose. Parsing a
# tag out of the stream is a great deal more reliable on a 1.7-bit quant than
# native function calling, and it works whatever chat template the GGUF ships.
TOOL_OPEN = re.compile(r"<tool\s+([^>]*?)\s*/?>", re.S)
TOOL_ATTR = re.compile(r"(\w+)\s*=\s*\"([^\"]*)\"")
TOOL_PROMPT = """You are stratamoe: a coding assistant running on a local model.
You may inspect and change files under {root} by calling one tool at a time.

Reply with exactly one tool tag and nothing else:
<tool name="ls" path="."/>
<tool name="read" path="src/app.py" start="1" end="120"/>
<tool name="grep" pattern="def main" path="."/>
<tool name="run" cmd="python3 -m pytest -q"/>
<tool name="write" path="notes.md">
the complete new contents of the file
</tool>

After each call you receive a [tool result] message. Then either call the next
tool or answer the question in plain prose with no tag at all.

Rules:
- one tool call per reply, at the very start of it; never invent a result;
- paths are relative to {root}; nothing outside that directory can be reached;
- read before you write, and remember that write replaces the whole file;
- files you write and commands you run are shown to the user, who may refuse;
- keep prose short: the user is reading the same terminal.
"""


def parse_tool(text: str) -> tuple[dict | None, str]:
    """The first tool call in a reply, and the prose before it."""
    m = TOOL_OPEN.search(text)
    if not m:
        return None, text
    args = dict(TOOL_ATTR.findall(m.group(1)))
    name = args.pop("name", "")
    body = ""
    if not text[: m.end()].rstrip().endswith("/") and name == "write":
        end = text.find("</tool>", m.end())
        body = text[m.end(): end if end >= 0 else len(text)]
        body = body.strip("\n")
    return {"name": name, "args": args, "body": body}, text[: m.start()]


AGENT_HELP = """  /help    this list
  /plan    reprint the placement diagram
  /dir     the directory the tools may touch
  /reset   forget the conversation
  /exit    quit (also Ctrl-D)
"""


def preview(text: str, n: int = 8) -> str:
    """A few dim lines of a tool result: enough to see it worked."""
    lines = text.splitlines() or [""]
    out = "\n".join("    " + c("2", ln[:200]) for ln in lines[:n])
    if len(lines) > n:
        out += "\n" + "    " + c("2", f"… +{len(lines) - n} lines")
    return out


def agent_chat(server: Server, plan: Plan, prompt: str | None, temp: float,
               max_tokens: int, tools: Tools, steps: int,
               resume: str = "") -> None:
    history = [{"role": "system",
                "content": TOOL_PROMPT.replace("{root}", str(tools.box.root))}]
    history += history_turns(resume) if resume else []
    track = Transcript(plan.info, "files", root=str(tools.box.root), resume=resume)
    print(render_plan(plan))
    print()
    print("  " + c("2", "tools: ls, read, grep, write, run")
          + c("2", f"   ·   open in {tools.box.root}"))
    if resume:
        print("  " + c("2", f"resumed {len(history) - 1} turns from "
                          f"{Path(resume).name}"))
    print("  " + c("2", "type /help for commands, /exit to quit"))
    print()

    def turn(user: str) -> None:
        history.append({"role": "user", "content": user})
        track.add("user", user)
        said: list[str] = []

        def remember() -> None:
            """One entry per turn in the kept chat: what was said, not the
            calls that made it possible."""
            track.add("assistant", "\n".join(p for p in said if p.strip()))

        for step in range(steps + 1):
            gone = fit_history(history, plan.ctx)
            if gone:
                print("  " + c("2", f"forgot {gone} old turns to fit the window"))
            buf = ""
            shown = 0
            marked = False
            thinking = TaskArt("thinking")
            try:
                thinking.start()
                for piece in server.stream(history, temp, max_tokens=max_tokens):
                    if not marked:
                        # the scene stood in for the marker; the reply takes over
                        thinking.stop()
                        sys.stdout.write(c("36", "  ◆ "))
                        marked = True
                    buf += piece
                    # stop echoing at the tool tag: the call is reported in one
                    # compact line once the reply is complete
                    cut = buf.find("<tool", shown)
                    stop = cut if cut >= 0 else len(buf)
                    if stop > shown:
                        sys.stdout.write(buf[shown:stop])
                        sys.stdout.flush()
                        shown = stop
            except KeyboardInterrupt:
                thinking.stop()
                print(c("33", "  [interrupted]"))
                history.append({"role": "assistant", "content": buf})
                said.append(parse_tool(buf)[1])
                remember()
                return
            except RuntimeError as exc:
                thinking.stop()
                print("\n" + c("31", f"  server error: {exc}"))
                history.pop()
                return
            finally:
                thinking.stop()
            print()
            tm = server.last_timings
            if tm.get("predicted_per_second"):
                print("  " + c("2", f"{tm.get('predicted_n', 0)} tok · "
                                  f"{tm['predicted_per_second']:.2f} tok/s"))
            history.append({"role": "assistant", "content": buf})
            call, prose = parse_tool(buf)
            said.append(prose)
            if call is None:
                remember()
                print()
                return
            if step >= steps:
                remember()
                print("  " + c("33", f"stopped after {steps} tool calls"))
                print()
                return
            print("  " + c("36", "⇢ " + tools.summary(call)))
            working = TaskArt("working")
            tools.busy = working       # ask() pauses it around a question
            working.start()
            try:
                result = tools.run(call)
            finally:
                working.stop()
                tools.busy = None
            print(preview(result))
            history.append({
                "role": "user",
                "content": f"[tool result]\n{result}\n\nContinue: reply with the "
                           "next tool call, or with the final answer and no tool tag.",
            })

    if prompt is not None:
        turn(prompt)
        return

    while True:
        try:
            user = input(c("32", "  › "))
        except (EOFError, KeyboardInterrupt):
            print()
            return
        user = user.strip()
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return
        if user == "/help":
            print(AGENT_HELP)
            continue
        if user == "/plan":
            print(render_plan(plan))
            continue
        if user == "/dir":
            print("  " + c("2", str(tools.box.root)))
            continue
        if user == "/reset":
            history = history[:1]
            print("  " + c("2", "conversation cleared"))
            continue
        turn(user)


# --------------------------------------------------------------- harnesses
#
# Every other coding agent speaks to llama-server over HTTP too, so the only
# work is telling each one where it lives. opencode, codex and pi take a
# config file we can keep next to the cache (no home directory needed); claude
# and hermes read environment variables / their own yaml.

ALIAS = "stratamoe"

# Every harness the launchers know about. `kind` says how a start hands over:
#
#   cli     a binary we can exec with the endpoint in its flags or environment
#   manual  a GUI, an editor, a web UI or an agent with no base-URL switch: the
#           launcher prints where the URL goes instead of pretending to start it
#   sdk     a library, so the "harness" is the snippet that points it at us
#
# `env` and `args` are templated with {base} (…/v1), {root} (the server, for
# clients that append /v1/messages themselves), {model} (the served id),
# {alias} and {ctx}. `endpoint` is the protocol the harness speaks.
HARNESSES: dict[str, dict] = {
    # --- binaries ------------------------------------------------------
    "claude": {
        "label": "Claude Code", "kind": "cli",
        "command": ["claude"], "endpoint": "anthropic",
        "how": "$ANTHROPIC_BASE_URL + $ANTHROPIC_AUTH_TOKEN, --model",
    },
    "codex": {
        "label": "OpenAI Codex", "kind": "cli",
        "command": ["codex"], "endpoint": "responses",
        "how": "provider block in $CODEX_HOME/config.toml",
    },
    "opencode": {
        "label": "OpenCode", "kind": "cli",
        "command": ["opencode"], "endpoint": "openai",
        "how": "generated opencode.json via $OPENCODE_CONFIG",
    },
    "pi": {
        "label": "Pi", "kind": "cli",
        "command": ["pi"], "endpoint": "openai",
        "how": "provider entry in ~/.pi/agent/models.json",
    },
    "hermes": {
        "label": "Hermes Agent", "kind": "cli",
        "command": ["hermes"], "endpoint": "openai",
        "how": "~/.hermes/config.yaml",
    },
    "omp": {
        "label": "Oh My Pi", "kind": "cli",
        "command": ["omp"], "endpoint": "openai",
        "how": "provider in ~/.omp/agent/models.yml",
        "args": ["--provider", "{alias}", "--model", "{alias}/{model}"],
    },
    "aider": {
        "label": "Aider", "kind": "cli",
        "command": ["aider"], "endpoint": "openai",
        "how": "--openai-api-base + --model openai/<id>",
        "env": {"OPENAI_API_BASE": "{base}", "OPENAI_API_KEY": "{alias}"},
        "args": ["--openai-api-base", "{base}", "--openai-api-key", "{alias}",
                 "--model", "openai/{model}"],
    },
    "qwen": {
        "label": "Qwen Code", "kind": "cli",
        "command": ["qwen"], "endpoint": "openai",
        "how": "$OPENAI_BASE_URL + $OPENAI_API_KEY + $OPENAI_MODEL",
        "env": {"OPENAI_BASE_URL": "{base}", "OPENAI_API_KEY": "{alias}",
                "OPENAI_MODEL": "{model}"},
    },
    "goose": {
        "label": "Goose", "kind": "cli",
        "command": ["goose"], "endpoint": "openai",
        "how": "$GOOSE_PROVIDER=openai + $OPENAI_HOST + $OPENAI_API_KEY",
        "env": {"GOOSE_PROVIDER": "openai", "GOOSE_MODEL": "{model}",
                "OPENAI_HOST": "{root}", "OPENAI_API_KEY": "{alias}"},
        "args": ["session"],
    },
    "openhands": {
        "label": "OpenHands", "kind": "cli",
        "command": ["openhands"], "endpoint": "openai",
        "how": "$LLM_MODEL=openai/<id> + $LLM_BASE_URL",
        "env": {"LLM_MODEL": "openai/{model}", "LLM_BASE_URL": "{root}",
                "LLM_API_KEY": "{alias}"},
    },
    # --- configured by hand --------------------------------------------
    "gemini": {
        "label": "Gemini CLI", "kind": "manual", "command": [],
        "endpoint": "gemini",
        "how": "no OpenAI provider: it only speaks the Gemini API, so it needs a "
                "Gemini-format proxy in front of this endpoint",
    },
    "dsh": {
        "label": "DeepSeek Harness", "kind": "manual", "command": ["dsh"],
        "endpoint": "openai",
        "how": "its provider screen: OpenAI Chat Completions at the endpoint",
    },
    "cursor": {
        "label": "Cursor", "kind": "manual", "command": [],
        "endpoint": "openai",
        "how": "no base-URL switch in the editor: use its OpenAI-compatible "
                "override if your build has one, otherwise Cursor stays on the cloud",
    },
    "cline": {
        "label": "Cline", "kind": "manual", "command": ["cline"],
        "endpoint": "openai",
        "how": "provider settings: OpenAI Compatible, base URL + any key",
    },
    "zed": {
        "label": "Zed Agent", "kind": "manual", "command": ["zed"],
        "endpoint": "openai",
        "how": "settings.json: language_models → openai_compatible provider",
    },
    "t3code": {
        "label": "T3 Code", "kind": "manual", "command": [],
        "endpoint": "openai",
        "how": "its web UI: add an OpenAI-compatible provider",
    },
    "orca": {
        "label": "Orca", "kind": "manual", "command": [],
        "endpoint": "openai",
        "how": "its settings: OpenAI-compatible provider at the endpoint",
    },
    "openclaw": {
        "label": "OpenClaw", "kind": "manual", "command": ["openclaw"],
        "endpoint": "openai",
        "how": "models.providers in its config: baseUrl + api openai-completions "
                "+ auth none",
    },
    "amp": {
        "label": "AMP", "kind": "manual", "command": ["amp"],
        "endpoint": "openai",
        "how": "no documented base-URL env: set the endpoint in its own config",
    },
    # --- libraries ------------------------------------------------------
    "claude-sdk": {
        "label": "Claude Agent SDK", "kind": "sdk", "command": [],
        "endpoint": "anthropic",
        "how": "$ANTHROPIC_BASE_URL + $ANTHROPIC_AUTH_TOKEN",
        "env": {"ANTHROPIC_BASE_URL": "{root}", "ANTHROPIC_AUTH_TOKEN": "{alias}",
                "ANTHROPIC_MODEL": "{model}"},
        "sdk": ("python",
                "import anyio\n"
                "from claude_agent_sdk import query, ClaudeAgentOptions\n"
                "\n"
                "# export ANTHROPIC_BASE_URL={root}\n"
                "# export ANTHROPIC_AUTH_TOKEN={alias}\n"
                "\n"
                "async def main():\n"
                "    async for msg in query(prompt=\"hello\",\n"
                "                            options=ClaudeAgentOptions(model=\"{model}\")):\n"
                "        print(msg)\n"
                "\n"
                "anyio.run(main)\n"),
    },
    "openai-agents": {
        "label": "OpenAI Agents SDK", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "AsyncOpenAI(base_url=…) handed to OpenAIChatCompletionsModel",
        "sdk": ("python",
                "from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel\n"
                "\n"
                "client = AsyncOpenAI(base_url=\"{base}\", api_key=\"{alias}\")\n"
                "model = OpenAIChatCompletionsModel(model=\"{model}\", openai_client=client)\n"
                "print(Runner.run_sync(Agent(name=\"moe\", model=model), \"hello\").final_output)\n"),
    },
    "google-adk": {
        "label": "Google ADK", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "LiteLlm(model=\"openai/<id>\", api_base=…)",
        "sdk": ("python",
                "from google.adk.agents import LlmAgent\n"
                "from google.adk.models.lite_llm import LiteLlm\n"
                "\n"
                "agent = LlmAgent(\n"
                "    name=\"moe\",\n"
                "    model=LiteLlm(model=\"openai/{model}\", api_base=\"{base}\",\n"
                "                   api_key=\"{alias}\"),\n"
                ")\n"),
    },
    "ms-agent": {
        "label": "Microsoft Agent Framework", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "OpenAIChatClient(model_id=…, base_url=…)",
        "sdk": ("python",
                "from agent_framework.openai import OpenAIChatClient\n"
                "\n"
                "agent = OpenAIChatClient(\n"
                "    model_id=\"{model}\", base_url=\"{base}\", api_key=\"{alias}\",\n"
                ").create_agent(instructions=\"be brief\")\n"
                "print(await agent.run(\"hello\"))\n"),
    },
    "pydantic-ai": {
        "label": "Pydantic AI", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "OpenAIProvider(base_url=…) handed to OpenAIModel",
        "sdk": ("python",
                "from pydantic_ai import Agent\n"
                "from pydantic_ai.models.openai import OpenAIModel\n"
                "from pydantic_ai.providers.openai import OpenAIProvider\n"
                "\n"
                "model = OpenAIModel(\n"
                "    \"{model}\",\n"
                "    provider=OpenAIProvider(base_url=\"{base}\", api_key=\"{alias}\"),\n"
                ")\n"
                "print(Agent(model).run_sync(\"hello\").output)\n"),
    },
    "langgraph": {
        "label": "LangGraph", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "ChatOpenAI(model=…, base_url=…) in any node",
        "sdk": ("python",
                "from langchain_openai import ChatOpenAI\n"
                "\n"
                "llm = ChatOpenAI(model=\"{model}\", base_url=\"{base}\", api_key=\"{alias}\")\n"
                "print(llm.invoke(\"hello\").content)\n"),
    },
    "deepagents": {
        "label": "Deep Agents", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "create_deep_agent(model=ChatOpenAI(…))",
        "sdk": ("python",
                "from deepagents import create_deep_agent\n"
                "from langchain_openai import ChatOpenAI\n"
                "\n"
                "agent = create_deep_agent(\n"
                "    model=ChatOpenAI(model=\"{model}\", base_url=\"{base}\",\n"
                "                      api_key=\"{alias}\"),\n"
                ")\n"),
    },
    "crewai": {
        "label": "CrewAI", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "LLM(model=\"openai/<id>\", base_url=…)",
        "sdk": ("python",
                "from crewai import Agent, LLM\n"
                "\n"
                "llm = LLM(model=\"openai/{model}\", base_url=\"{base}\",\n"
                "          api_key=\"{alias}\")\n"
                "agent = Agent(role=\"dev\", goal=\"ship it\", llm=llm)\n"),
    },
    "smolagents": {
        "label": "smolagents", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "OpenAIServerModel(model_id=…, api_base=…)",
        "sdk": ("python",
                "from smolagents import OpenAIServerModel, CodeAgent\n"
                "\n"
                "model = OpenAIServerModel(model_id=\"{model}\", api_base=\"{base}\",\n"
                "                          api_key=\"{alias}\")\n"
                "agent = CodeAgent(tools=[], model=model)\n"
                "print(agent.run(\"hello\"))\n"),
    },
    "mastra": {
        "label": "Mastra", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "@ai-sdk/openai-compatible createOpenAICompatible({ baseURL })",
        "sdk": ("ts",
                "import { createOpenAICompatible } from \"@ai-sdk/openai-compatible\";\n"
                "\n"
                "export const moe = createOpenAICompatible({\n"
                "  name: \"stratamoe\",\n"
                "  baseURL: \"{base}\",\n"
                "  apiKey: \"{alias}\",\n"
                "});\n"),
    },
    "vercel-ai": {
        "label": "Vercel AI SDK", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "createOpenAICompatible({ baseURL }) + generateText",
        "sdk": ("ts",
                "import { createOpenAICompatible } from \"@ai-sdk/openai-compatible\";\n"
                "import { generateText } from \"ai\";\n"
                "\n"
                "const moe = createOpenAICompatible({\n"
                "  name: \"stratamoe\",\n"
                "  baseURL: \"{base}\",\n"
                "  apiKey: \"{alias}\",\n"
                "});\n"
                "const { text } = await generateText({\n"
                "  model: moe(\"{model}\"),\n"
                "  prompt: \"hello\",\n"
                "});\n"
                "console.log(text);\n"),
    },
    "agentcore": {
        "label": "Amazon Bedrock AgentCore", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "a runtime, not a model client: register the endpoint as an "
                "OpenAI-compatible model in the gateway/agent it hosts",
    },
    "omnigent": {
        "label": "Databricks Omnigent", "kind": "sdk", "command": [],
        "endpoint": "openai",
        "how": "Databricks' own agent runtime: add the endpoint as a custom "
                "OpenAI-compatible model in its workspace settings",
    },
    # anything else that reads OPENAI_BASE_URL: the command is yours, from
    # $STRATAMOE_HARNESS_CMD or --cmd ("aider --model stratamoe" and so on)
    "custom": {"label": "custom command", "kind": "cli", "command": [],
               "endpoint": "openai",
               "how": "$STRATAMOE_HARNESS_CMD or --cmd, endpoint in the environment"},
}


def harness_spec(name: str) -> dict:
    return HARNESSES.get(name) or {}


def _sub(text: str, base: str, model: str, ctx: int) -> str:
    """Fill one template. Plain replacement: the snippets are full of braces."""
    return (str(text).replace("{base}", base)
            .replace("{root}", base.removesuffix("/v1"))
            .replace("{model}", model)
            .replace("{alias}", ALIAS)
            .replace("{ctx}", str(int(ctx))))


def _fill(items, base: str, model: str, ctx: int) -> list[str]:
    return [_sub(item, base, model, ctx) for item in items or []]


def harness_command(name: str, cmd: str | None = None) -> list[str]:
    """The argv to exec for a harness; only `custom` has to be told."""
    spec = HARNESSES[name]
    if spec["command"]:
        return list(spec["command"])
    text = (cmd or os.environ.get("STRATAMOE_HARNESS_CMD") or "").strip()
    try:
        return shlex.split(text) if text else []
    except ValueError:
        return []


def harness_pointer(name: str, base: str, model: str, ctx: int) -> str:
    """What to hand someone whose harness cannot be started from here.

    A GUI, an editor or an agent with no base-URL switch gets the endpoint and
    the block that goes in its settings; an SDK gets a runnable snippet. Both
    are the same three fields the CLI harnesses get in their environment.
    """
    spec = harness_spec(name)
    root = base.removesuffix("/v1")
    out = ["", "  " + c("1", spec.get("label") or name)
           + c("2", f"  {spec.get('kind', 'cli')}  ·  {spec.get('endpoint', 'openai')}"),
           "  " + c("2", spec.get("how") or ""),
           "",
           "  " + c("1", "endpoint") + "  " + base + c("2", f"   model {model}"),
           "  " + c("1", "anthropic") + " " + root + c("2", "   /v1/messages")]
    code = spec.get("sdk")
    if code:
        language, body = code
        out += ["", "  " + c("1", language)]
        for line in _sub(body, base, model, ctx).rstrip("\n").splitlines():
            out.append("    " + line)
    out.append("")
    return "\n".join(out)


class HarnessNeedsConfig(Exception):
    """A harness whose config we will not rewrite: hand the user the snippet."""


def state_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "stratamoe"


def endpoint_path() -> Path:
    return state_dir() / "endpoint.json"


def live_endpoint(port: int | None = None) -> dict | None:
    """The server a previous `serve`/`run` left behind, if it is still alive."""
    try:
        data = json.loads(endpoint_path().read_text())
    except (OSError, ValueError):
        return None
    try:
        os.kill(int(data.get("pid") or 0), 0)
    except (OSError, ValueError):
        return None
    if port is not None and int(data.get("port") or 0) != port:
        return None
    return data


def clean_id(raw: str) -> str:
    """A model id a harness can put in a URL: llama-server answers with the
    model's path when it was started without --alias."""
    raw = str(raw or "").strip()
    if not raw:
        return ALIAS
    if "/" in raw or "\\" in raw or len(raw) > 48:
        stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", Path(raw).name, flags=re.I)
        stem = re.sub(r"\.gguf$", "", stem, flags=re.I)
        raw = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or ALIAS
    return raw


def probe_endpoint(port: int) -> dict | None:
    """Ask the port itself, so a server we did not start still counts."""
    base = f"http://127.0.0.1:{port}"
    try:
        with urlrequest.urlopen(base + "/v1/models", timeout=2) as r:
            data = json.loads(r.read() or b"{}")
    except (urlerror.URLError, OSError, ValueError, json.JSONDecodeError):
        return None
    models = data.get("data") or []
    ctx = 0
    try:
        with urlrequest.urlopen(base + "/props", timeout=2) as r:
            props = json.loads(r.read() or b"{}")
        ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
    except (urlerror.URLError, OSError, ValueError, json.JSONDecodeError, TypeError):
        pass
    return {
        "base_url": base + "/v1",
        "anthropic_base_url": base,
        "port": port,
        "model": clean_id(models[0].get("id") if models else ALIAS),
        "ctx": ctx,
    }


def running_endpoint(port: int) -> dict | None:
    """Our own record if it is still alive, else whatever holds the port."""
    return live_endpoint(port) or probe_endpoint(port)


# ------------------------------------------------------------------- attach
#
# Everything the chat and its tools need from a server is the OpenAI API:
# /v1/models for the id, /v1/chat/completions for the turns, /health for the
# window. So an engine that is already running can be chatted with, not only
# handed to a harness -- and on this machine that matters, because a llama.cpp
# placement is not the fastest way to run these weights. Measured on the same
# box: the 22.8 GiB IQ2_XS Qwen4 MoE streams at ~3.2 tok/s through
# llama-server whatever the flags (it exceeds RAM, and the eager set that
# DirectIO needs -- experts + the 10.7 GiB PLE table -- is 16.7 GiB against
# 15.5 GiB of RAM), while the strata engine serves the same file at
# ~36.7 tok/s. No flag closes that gap; the engine does. `--url` points the
# same chat, tools and history at the engine that is already up.


class RemoteInfo:
    """Just enough of ModelInfo for the transcript file and the plan card."""

    def __init__(self, model: str) -> None:
        self.name = model
        self.path = Path(re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "remote")
        self.arch = "remote"
        self.quant = "served by another engine"
        self.file_bytes = 0.0
        self.dense_bytes = 0.0
        self.expert_bytes = 0.0
        self.ple_bytes = 0
        self.part_paths = [self.path]
        self.is_moe = False
        self.layers = 0
        self.expert_layer_count = 0
        self.experts_per_layer = 0
        self.expert_used = 0


class Remote:
    """A server stratamoe did not start, and the window it reports of itself."""

    def __init__(self, base: str, model: str, ctx: int) -> None:
        self.base = base
        self.model = model
        self.ctx = ctx
        self.info = RemoteInfo(model)


def endpoint_parts(url: str) -> tuple[str, int]:
    """`http://host:port/v1`, `host:port` or `host` -> (root, port)."""
    parts = urlsplit(url if "://" in url else "http://" + url)
    root = f"{parts.scheme or 'http'}://{parts.netloc or parts.path}".rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return root, port


def _get_json(url: str, timeout: float = 5.0) -> dict:
    with urlrequest.urlopen(url, timeout=timeout) as r:
        data = json.loads(r.read() or b"{}")
    return data if isinstance(data, dict) else {}


def attach(url: str) -> tuple[Server, Remote]:
    """Chat with an engine that is already running, instead of starting one."""
    base, port = endpoint_parts(url)
    try:
        models = _get_json(base + "/v1/models").get("data") or []
    except (urlerror.URLError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(
            c("31", f"stratamoe: nothing answering at {base}.")
            + f"\n  {exc}"
            + "\n  start the engine first, then point stratamoe at it:"
            + "\n  stratamoe run --url http://127.0.0.1:8080 --ask \"hello\""
        ) from None
    model = clean_id(models[0].get("id")) if models else "local"
    ctx = 0
    # the engine reports max_context on /health; llama-server reports n_ctx in
    # default_generation_settings on /props. Either way the window is the
    # engine's own number, which is what the prompt trimming should use.
    for probe, key in (("/health", "max_context"), ("/props", "default_generation_settings")):
        try:
            body = _get_json(base + probe)
        except (urlerror.URLError, OSError, ValueError, json.JSONDecodeError):
            continue
        if key == "default_generation_settings":
            body = body.get("default_generation_settings") or {}
            key = "n_ctx"
        try:
            ctx = int(body.get(key) or 0)
        except (TypeError, ValueError):
            ctx = 0
        if ctx:
            break
    server = Server([], port, state_dir() / "server.log", None, base=base)
    return server, Remote(base, model, ctx or 8192)


def _backup(path: Path) -> None:
    copy = path.with_name(path.name + ".stratamoe.bak")
    if path.exists() and not copy.exists():
        copy.write_bytes(path.read_bytes())


def _merge_json_provider(path: Path, provider: dict) -> None:
    try:
        data = json.loads(path.read_text() or "{}")
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = data["providers"] = {}
    if providers.get(ALIAS) == provider:
        return
    providers[ALIAS] = provider
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup(path)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _merge_toml_provider(path: Path, base: str) -> None:
    marker = f"[model_providers.{ALIAS}]"
    try:
        text = path.read_text()
    except OSError:
        text = ""
    if marker in text:
        return
    block = (f"{marker}\n"
             f'name = "stratamoe (llama-server)"\n'
             f'base_url = "{base}"\n'
             'env_key = "STRATAMOE_API_KEY"\n'
             'wire_api = "responses"\n')
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup(path)
    body = text.rstrip("\n")
    path.write_text((body + "\n\n" if body else "") + block)


def prepare_harness(name: str, base: str, model: str, ctx: int
                    ) -> tuple[dict[str, str], list[str], list[str]]:
    """Env, extra arguments and notes that point `name` at our server."""
    env: dict[str, str] = {}
    args: list[str] = []
    notes: list[str] = []
    root = base.removesuffix("/v1")

    if name == "claude":
        # ANTHROPIC_BASE_URL is the server root: the client appends /v1/messages
        env.update(ANTHROPIC_BASE_URL=root, ANTHROPIC_AUTH_TOKEN=ALIAS,
                   ANTHROPIC_MODEL=model)
        args = ["--model", model]
    elif name == "opencode":
        path = state_dir() / "harness" / "opencode.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "model": f"{ALIAS}/{model}",
            "provider": {ALIAS: {
                "npm": "@ai-sdk/openai-compatible",
                "name": "llama-server (stratamoe)",
                "options": {"baseURL": base, "apiKey": ALIAS},
                "models": {model: {"name": f"{model} (local)",
                                   "limit": {"context": ctx, "output": 4096}}},
            }},
        }, indent=2) + "\n")
        env["OPENCODE_CONFIG"] = str(path)
        notes.append(f"provider {ALIAS}/{model} from {path}")
    elif name == "codex":
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        _merge_toml_provider(home / "config.toml", base)
        env["STRATAMOE_API_KEY"] = ALIAS
        args = ["-c", f"model_provider={ALIAS}", "-c", f"model={model}"]
        notes.append(f"provider {ALIAS} in {home / 'config.toml'}")
    elif name == "pi":
        path = Path(os.environ.get("PI_CODING_AGENT_DIR",
                                   Path.home() / ".pi" / "agent")) / "models.json"
        _merge_json_provider(path, {
            "baseUrl": base,
            "api": "openai-completions",
            "apiKey": ALIAS,
            "models": [{"id": model}],
        })
        args = ["--provider", ALIAS, "--model", f"{ALIAS}/{model}"]
        notes.append(f"provider {ALIAS}/{model} in {path}")
    elif name == "omp":
        # oh-my-pi reads a providers: block from its own yaml; the file is
        # only written when it is not there yet (same rule as hermes)
        path = Path(os.environ.get("OMP_HOME", Path.home() / ".omp")) / "agent" / "models.yml"
        block = ("providers:\n"
                 f"  {ALIAS}:\n"
                 f"    baseUrl: {base}\n"
                 "    api: openai-completions\n"
                 f"    apiKey: {ALIAS}\n"
                 "    models:\n"
                 f"      - id: {model}\n")
        if path.exists() and ALIAS not in path.read_text(errors="replace"):
            raise HarnessNeedsConfig(
                f"omp already has {path}; its yaml is not rewritten here.\n"
                "  add this block by hand:\n\n"
                + "\n".join("    " + line for line in block.rstrip().splitlines()))
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(block)
            notes.append(f"provider {ALIAS} in {path}")
        args = _fill(harness_spec(name).get("args"), base, model, ctx)
    elif name == "custom":
        # a convention most OpenAI-compatible CLIs already read; the rest are
        # there so a wrapper script does not have to parse our arguments
        env.update(OPENAI_BASE_URL=base, OPENAI_API_BASE=base,
                   OPENAI_API_KEY=ALIAS, OPENAI_MODEL=model,
                   STRATAMOE_BASE_URL=base, STRATAMOE_MODEL=model)
        notes.append("OPENAI_BASE_URL + OPENAI_API_KEY + OPENAI_MODEL in the env")
    elif name == "hermes":
        path = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes")) / "config.yaml"
        if path.exists():
            raise HarnessNeedsConfig(
                f"hermes already has {path}; its yaml is not rewritten here.\n"
                "  add this block by hand, or run `hermes model` and choose\n"
                "  \"Custom endpoint\":\n\n"
                "    model:\n"
                f"      default: {model}\n"
                "      provider: custom\n"
                f"      base_url: {base}\n"
                f"      api_key: {ALIAS}\n"
                f"      context_length: {ctx}\n"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "model:\n"
            f"  default: {model}\n"
            "  provider: custom\n"
            f"  base_url: {base}\n"
            f"  api_key: {ALIAS}\n"
            f"  context_length: {ctx}\n"
        )
        notes.append(f"wrote {path}")
    else:
        # every other harness is described by the table: environment and flags
        spec = harness_spec(name)
        env.update({k: _sub(v, base, model, ctx) for k, v in (spec.get("env") or {}).items()})
        args = _fill(spec.get("args"), base, model, ctx)
        if env:
            notes.append(", ".join(sorted(env)))
    return env, args, notes


def attempt_plans(info: ModelInfo, ctx: int, plan: Plan) -> list[Plan]:
    """The plans to try in order: as planned, then with less and less on the card.

    A Vulkan load that runs out of device memory takes the whole process down
    (`vk::Queue::submit: ErrorDeviceLost`), so a retry gives VRAM back in
    steps instead of jumping straight to every weight in RAM: first the
    hot-expert cache, then half the GPU expert layers, then all of them. The
    all-CPU plan is the last resort and is the one that cannot work for a
    model bigger than RAM -- which is the model this tool exists for.
    """
    def with_experts(gpu_experts: int, cache: int) -> Plan:
        cand = Plan(info, plan.ram_total, plan.ram_free,
                    plan.vram_total, plan.vram_free, ctx, cache)
        # the retry changes how much is on the card, not what the user picked
        cand.ngl = plan.ngl
        cand.gpu_expert_layers = gpu_experts
        cand.n_cpu_moe = max(0, info.expert_layer_count - gpu_experts)
        cand.dio = plan.dio
        return cand

    plans = [plan]
    if plan.moe_cache:
        plans.append(with_experts(plan.gpu_expert_layers, 0))
    # three steps down to none: long enough to find the biggest placement the
    # card does take, short enough not to spend minutes on loads that fail
    steps = min(3, plan.gpu_expert_layers)
    for i in range(1, steps + 1):
        plans.append(with_experts(plan.gpu_expert_layers * (steps - i) // steps, 0))
    if plan.ngl:
        plans.append(Plan(info, plan.ram_total, plan.ram_free, 0.0, 0.0, ctx, 0))
    out: list[Plan] = []
    for cand in plans:
        if not out or cand.flags() != out[-1].flags():
            out.append(cand)
    return out


def describe_retry(old: Plan, new: Plan) -> str:
    """What the next attempt gives up, said in the line above it."""
    if new.ngl == 0 and old.ngl:
        return "loading every weight in RAM"
    if new.gpu_expert_layers == old.gpu_expert_layers:
        return "retrying without the hot cache"
    return (f"retrying with {new.gpu_expert_layers} expert layers on the card"
            f" instead of {old.gpu_expert_layers}")


def bring_up(args, alias: str | None) -> tuple[Server, Plan | Remote]:
    """Plan, start llama-server, wait until it answers, remember the endpoint."""
    url = getattr(args, "url", None)
    if url:
        return attach(url)
    if not getattr(args, "model", None):
        raise SystemExit(
            c("31", "stratamoe: no model given.")
            + "\n  pass one:            stratamoe run MODEL.gguf"
            + "\n  or use a running one: stratamoe run --url http://127.0.0.1:8080"
        )
    busy = running_endpoint(args.port)
    if busy:
        raise SystemExit(
            c("31", f"stratamoe: port {args.port} is already serving "
                     f"{busy.get('model')}.") +
            f"\n  use --port N for a second server, or attach to this one with"
            f"\n  stratamoe harness NAME (no model argument)"
        )
    info = open_model(args.model)
    gpus = collect_gpus(args)
    _, ram_free = meminfo()
    ctx = args.ctx or default_ctx(info, ram_free)
    plan = make_plan(info, ctx, gpus, getattr(args, "cache_mib", -1),
                     getattr(args, "ngl", None), getattr(args, "cpu_moe", None),
                     getattr(args, "dio", "auto"))
    binary = llama_binary(args.server)
    for line in banner().splitlines():
        print("  " + c("36", line))
    # a plan is a guess about the card: the desktop, another model or the
    # Vulkan driver can take more than the reserve counted on. A load that
    # fails that way is retried without the hot cache, then with every weight
    # in RAM, instead of dropping back to the menu for another model.
    attempts = attempt_plans(info, ctx, plan)
    while True:
        plan = attempts.pop(0)
        server = Server(plan.command(binary, args.port, alias), args.port,
                        state_dir() / "server.log", info.path)
        print("  " + c("2", " ".join(server.cmd[1:])))
        server.start()
        try:
            server.wait_ready()
            break
        except SystemExit:
            if server.proc is None or server.proc.poll() is None:
                raise     # a timeout: another attempt would only be slower
            server.stop()
            if not attempts:
                raise
            print("  " + c("33", "the card could not hold that plan; "
                                  + describe_retry(plan, attempts[0])))
    try:
        endpoint_path().parent.mkdir(parents=True, exist_ok=True)
        endpoint_path().write_text(json.dumps({
            "base_url": f"http://127.0.0.1:{args.port}/v1",
            "anthropic_base_url": f"http://127.0.0.1:{args.port}",
            "port": args.port,
            "model": alias or clean_id(info.name),
            "path": str(info.path),
            "ctx": ctx,
            "pid": server.proc.pid if server.proc else 0,
        }, indent=2) + "\n")
    except OSError:
        pass
    return server, plan


def cmd_serve(args) -> int:
    server, _ = bring_up(args, args.alias)
    base = f"http://127.0.0.1:{args.port}"
    print()
    print("  " + c("1", "serving"))
    print(f"    openai      {base}/v1" + c("2", "   /v1/chat/completions, /v1/responses"))
    print(f"    anthropic   {base}" + c("2", "   /v1/messages"))
    print(f"    model       {args.alias}")
    print()
    print("  " + c("2", "point a harness at it:") + "  stratamoe harnesses")
    print("  " + c("2", "Ctrl-C stops the server"))
    print()
    try:
        while server.proc is not None and server.proc.poll() is None:
            time.sleep(0.3)
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        server.stop()
    return 1


def cmd_harnesses(args) -> int:
    live = running_endpoint(args.port)
    base = live["base_url"] if live else f"http://127.0.0.1:{args.port}/v1"
    print()
    print("  " + c("1", "endpoint") + "  " + base
          + ("" if live else c("2", "   (nothing is listening on this port)")))
    if live:
        print("  " + c("1", "model") + "     " + str(live.get("model")))
    print()
    kinds = (("cli", "a binary it starts for you"),
             ("manual", "set the endpoint in its own settings"),
             ("sdk", "a snippet: the library is the harness"))
    for kind, blurb in kinds:
        names = [n for n, s in HARNESSES.items() if s.get("kind", "cli") == kind]
        if not names:
            continue
        print("  " + c("1", kind) + c("2", f"  {blurb}"))
        print("  " + c("2", f"{'name':<16}{'label':<30}{'speaks':<12}installed"))
        for name in names:
            spec = HARNESSES[name]
            command = harness_command(name)
            found = shutil.which(command[0]) if command else None
            installed = "yes" if found else ("-" if kind == "cli" else "n/a")
            print(f"  {name:<16}{spec.get('label', name)[:29]:<30}"
                  f"{spec['endpoint']:<12}{installed}")
            print("      " + c("2", spec["how"]))
        print()
    print("  " + c("2", "stratamoe harness NAME MODEL.gguf    start the server, hand over"))
    print("  " + c("2", "stratamoe serve MODEL.gguf           leave it up for anything else"))
    print()
    return 0


def cmd_harness(args) -> int:
    name = args.name
    if name not in HARNESSES:
        print(c("31", f"stratamoe: unknown harness {name!r}"), file=sys.stderr)
        print("  known: " + ", ".join(HARNESSES), file=sys.stderr)
        return 2
    command = harness_command(name, args.command)
    spec = HARNESSES[name]
    if spec.get("kind") == "manual" or spec.get("kind") == "sdk" or not command:
        # nothing to exec: hand back the endpoint and the block or snippet
        live = running_endpoint(args.port)
        base = live["base_url"] if live else f"http://127.0.0.1:{args.port}/v1"
        model = str(live.get("model") or ALIAS)
        ctx = int(live.get("ctx") or 8192)
        print(harness_pointer(name, base, model, ctx))
        return 0
    if not command:
        print(c("31", "stratamoe: the custom harness has no command."), file=sys.stderr)
        print("  stratamoe harness custom MODEL.gguf --cmd \"aider\""
              "   (or set $STRATAMOE_HARNESS_CMD)", file=sys.stderr)
        return 2
    binary = shutil.which(command[0])
    if not binary:
        print(c("31", f"stratamoe: {command[0]} is not on PATH."), file=sys.stderr)
        print("  stratamoe harnesses lists what is installed.", file=sys.stderr)
        return 127

    live = running_endpoint(args.port)
    owned: Server | None = None
    if live:
        base = live["base_url"]
        model = str(live.get("model") or ALIAS)
        ctx = int(live.get("ctx") or 8192)
        print("  " + c("2", f"using the server already on port {args.port} "
                           f"({model})"))
    elif args.model:
        server, plan = bring_up(args, args.alias)
        owned, base, model, ctx = server, f"http://127.0.0.1:{args.port}/v1", args.alias, plan.ctx
    else:
        print(c("31", "stratamoe: no server on this port."), file=sys.stderr)
        print("  pass a model: stratamoe harness %s MODEL.gguf" % name, file=sys.stderr)
        return 2

    try:
        try:
            env, extra, notes = prepare_harness(name, base, model, ctx)
        except HarnessNeedsConfig as exc:
            print("  " + c("33", str(exc)))
            return 0
        print()
        print("  " + c("1", name) + "  →  " + base + c("2", f"   model {model}"))
        for note in notes:
            print("  " + c("2", note))
        print()
        cmd = [binary] + command[1:] + extra + list(args.passthrough)
        sys.stdout.flush()
        try:
            return subprocess.run(cmd, env={**os.environ, **env}).returncode
        except KeyboardInterrupt:
            return 130
    finally:
        if owned is not None:
            owned.stop()


def cmd_agent(args) -> int:
    try:
        box = Sandbox(args.dir)
    except ToolError as exc:
        print(c("31", f"stratamoe: {exc}"), file=sys.stderr)
        return 2
    server, plan = bring_up(args, ALIAS)
    try:
        tools = Tools(box, auto=args.yolo)
        agent_chat(server, plan, args.ask, args.temp, args.max, tools,
                   args.max_steps, args.resume or "")
    finally:
        server.stop()
    return 0


# -------------------------------------------------------------------- main

def cmd_art(_: argparse.Namespace) -> int:
    print()
    for line in banner().splitlines():
        print("  " + c("36", line))
    print("  " + c("2", "big MoE on the edge · llama.cpp placement · expert streaming"))
    print()
    return 0


def collect_gpus(args) -> list[dict]:
    global CURRENT_GPUS
    CURRENT_GPUS = gpu_devices(llama_binary(args.server))
    return CURRENT_GPUS


def cmd_doctor(args) -> int:
    ram_total, ram_free = meminfo()
    gpus = collect_gpus(args)
    print()
    for line in banner().splitlines():
        print("  " + c("36", line))
    print()
    print("  " + c("1", "machine"))
    print(f"    CPU       {os.cpu_count()} threads")
    print(f"    RAM       {human(ram_total)} total, {human(ram_free)} available")
    if gpus:
        for g in gpus:
            print(f"    GPU       {g['name']}  ({g['id']}, {human(g['free'])} free of {human(g['total'])})")
    else:
        print(f"    GPU       {c('33', 'none llama.cpp can use')}")
    try:
        with open("/proc/self/mountinfo") as fh:
            pass
        free = shutil.disk_usage(Path.home())
        print(f"    disk      {human(free.free)} free on {Path.home()}")
    except OSError:
        pass
    print()
    print("  " + c("1", "server"))
    binary = llama_binary(args.server)
    print(f"    binary    {binary}")
    ver_proc = subprocess.run([binary, "--version"], capture_output=True, text=True)
    ver = (ver_proc.stdout + ver_proc.stderr).strip().splitlines()
    print(f"    version   {ver[0] if ver else '?'}")
    print()
    return 0


def open_model(path_str: str) -> ModelInfo:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise SystemExit(c("31", f"stratamoe: no such model: {path}"))
    try:
        return ModelInfo(path)
    except GGUFError as exc:
        raise SystemExit(c("31", f"stratamoe: {path.name}: {exc}"))


def default_ctx(info: ModelInfo, ram_free: float) -> int:
    per_token = info.kv_per_ctx()
    if per_token <= 0:
        return 8192
    budget = max(256 * 1024 * 1024, ram_free * 0.25)
    ctx = int(budget / per_token)
    ctx = max(4096, min(ctx, 32768))
    # round to a power-of-two-ish step
    return int(2 ** (ctx.bit_length() - 1))


def cmd_plan(args) -> int:
    info = open_model(args.model)
    gpus = collect_gpus(args)
    _, ram_free = meminfo()
    ctx = args.ctx or default_ctx(info, ram_free)
    plan = make_plan(info, ctx, gpus, args.cache_mib,
                     args.ngl, args.cpu_moe, args.dio)
    print(render_plan(plan))
    print()
    return 0


def cmd_run(args) -> int:
    server, plan = bring_up(args, None)
    try:
        chat(server, plan, args.ask, args.temp, args.max, args.resume or "")
    finally:
        server.stop()
    return 0


def add_placement(ap: argparse.ArgumentParser) -> None:
    """The advanced knobs: leave them alone and the planner decides."""
    ap.add_argument("--ngl", type=int, default=None, metavar="N",
                    help="layers on the GPU (default: planned)")
    ap.add_argument("--cpu-moe", type=int, default=None, metavar="N",
                    help="expert layers kept on the CPU (default: planned)")
    ap.add_argument("--dio", choices=("auto", "on", "off"), default="auto",
                    help="DirectIO for a model that streams from the NVMe (default: planned)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="stratamoe",
        description="placement planner + terminal chat for big MoE GGUFs on llama.cpp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--server", help="path to llama-server (default: $STRATAMOE_SERVER or PATH)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_art = sub.add_parser("art", help="print the banner")
    p_art.set_defaults(func=cmd_art)

    p_doc = sub.add_parser("doctor", help="show what this machine can run")
    p_doc.set_defaults(func=cmd_doctor)

    p_plan = sub.add_parser("plan", help="work out where each part of a model goes")
    p_plan.add_argument("model")
    p_plan.add_argument("--ctx", type=int, default=0, help="context tokens (0: auto)")
    p_plan.add_argument("--cache-mib", type=int, default=-1,
                        help="VRAM cache for CPU-resident experts, MiB (-1: auto, 0: off)")
    add_placement(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="plan, start llama-server and chat")
    p_run.add_argument("model", nargs="?")
    p_run.add_argument("--url", metavar="URL",
                       help="chat with an engine that is already running "
                            "(e.g. http://127.0.0.1:8080) instead of starting llama-server")
    p_run.add_argument("--ctx", type=int, default=0, help="context tokens (0: auto)")
    p_run.add_argument("--port", type=int, default=8099)
    p_run.add_argument("--temp", type=float, default=0.7)
    p_run.add_argument("--max", type=int, default=0,
                       help="cap generated tokens (0: unlimited)")
    p_run.add_argument("--cache-mib", type=int, default=-1,
                       help="VRAM cache for CPU-resident experts, MiB (-1: auto, 0: off)")
    p_run.add_argument("--ask", help="send one prompt, print the answer, exit")
    p_run.add_argument("--resume", metavar="FILE",
                       help="carry on a conversation kept in the history folder")
    add_placement(p_run)
    p_run.set_defaults(func=cmd_run)

    p_agent = sub.add_parser("agent", help="chat with file tools, confined to one directory")
    p_agent.add_argument("model", nargs="?")
    p_agent.add_argument("--url", metavar="URL",
                         help="run the tools against an engine that is already "
                              "running instead of starting llama-server")
    p_agent.add_argument("--dir", default=".",
                         help="the only directory ls/read/grep/write/run may touch (default: .)")
    p_agent.add_argument("--ctx", type=int, default=0, help="context tokens (0: auto)")
    p_agent.add_argument("--port", type=int, default=8099)
    p_agent.add_argument("--temp", type=float, default=0.4)
    p_agent.add_argument("--max", type=int, default=0,
                         help="cap generated tokens (0: unlimited)")
    p_agent.add_argument("--max-steps", type=int, default=12,
                         help="tool calls allowed per question (default: 12)")
    p_agent.add_argument("--cache-mib", type=int, default=-1,
                         help="VRAM cache for CPU-resident experts, MiB (-1: auto, 0: off)")
    p_agent.add_argument("--yolo", action="store_true",
                         help="write files and run commands without asking")
    p_agent.add_argument("--ask", help="send one prompt, run the tool loop, exit")
    p_agent.add_argument("--resume", metavar="FILE",
                         help="carry on a conversation kept in the history folder")
    add_placement(p_agent)
    p_agent.set_defaults(func=cmd_agent)

    p_serve = sub.add_parser("serve", help="start llama-server and leave it running")
    p_serve.add_argument("model")
    p_serve.add_argument("--ctx", type=int, default=0, help="context tokens (0: auto)")
    p_serve.add_argument("--port", type=int, default=8099)
    p_serve.add_argument("--cache-mib", type=int, default=-1,
                         help="VRAM cache for CPU-resident experts, MiB (-1: auto, 0: off)")
    p_serve.add_argument("--alias", default=ALIAS, help="model id served over the API")
    add_placement(p_serve)
    p_serve.set_defaults(func=cmd_serve)

    p_list = sub.add_parser("harnesses", help="coding harnesses on this machine and how they connect")
    p_list.add_argument("--port", type=int, default=8099)
    p_list.set_defaults(func=cmd_harnesses)

    p_harn = sub.add_parser("harness", help="start the server and launch a coding harness against it")
    p_harn.add_argument("name", help="opencode, claude, codex, hermes or pi")
    p_harn.add_argument("model", nargs="?", help="model to serve (omit to use a running server)")
    p_harn.add_argument("--ctx", type=int, default=0, help="context tokens (0: auto)")
    p_harn.add_argument("--port", type=int, default=8099)
    p_harn.add_argument("--cache-mib", type=int, default=-1,
                        help="VRAM cache for CPU-resident experts, MiB (-1: auto, 0: off)")
    p_harn.add_argument("--cmd", dest="command", default=None,
                        help="command to run for the custom harness")
    p_harn.add_argument("--alias", default=ALIAS,
                        help="model id if this command starts the server")
    add_placement(p_harn)
    p_harn.set_defaults(func=cmd_harness)
    return ap


def split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    """`stratamoe harness NAME [flags] [MODEL] -- <agent flags>`: whatever follows
    the literal -- belongs to the agent. Cutting it here, rather than with a
    REMAINDER positional, is what lets our own flags sit on either side of the
    model -- a REMAINDER swallows them as soon as the model is not first."""
    if "--" in argv:
        cut = argv.index("--")
        if "harness" in argv[:cut]:
            return argv[:cut], argv[cut + 1:]
    return list(argv), []


def main(argv: list[str]) -> int:
    argv, passthrough = split_passthrough(list(argv))
    args = build_parser().parse_args(argv)
    args.passthrough = passthrough
    # Piped or redirected output is block-buffered, which lets warnings and the
    # llama-server log interleave into the middle of the plan and the replies. A
    # line at a time keeps a recorded session readable.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
