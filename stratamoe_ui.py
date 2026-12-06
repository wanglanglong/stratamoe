#!/usr/bin/env python3
"""
stratamoe -- a menu in front of the engine.

Type `stratamoe`, pick a model, poke the settings, press enter. The placement
summary under the settings updates as you change context and cache, and the
launch is an ordinary `stratamoe run` with the matching flags -- so everything
the planner does (split GGUFs, the hot-expert cache, DirectIO) still applies.
Every flag `stratamoe` takes has a row here, so the menu is the whole tool, not a
shortcut into part of it. The `session` row picks what starts: `chat`, `files`
(`stratamoe agent`, with ls/read/grep/write/run confined to `work dir`), `serve`
(the API left up on the chosen port for anything that speaks OpenAI or
Anthropic) or `harness` (`stratamoe harness`, which starts the server and hands
the terminal over). `harness` cycles through `none` (serve and stop there),
every agent stratamoe knows -- opencode, claude, codex, hermes, pi -- whether or
not it is installed yet, and `custom`, which runs whatever is in `harness cmd`
here or in `$STRATAMOE_HARNESS_CMD`. `max steps` and `approvals` are the agent's
`--max-steps` and `--yolo`, `work dir` its `--dir`, `model id` the served
`--alias`, and `server` a `--server` override for llama-server.

Press `e` on a text row to type a new value, `x` for the placement overrides
(`-ngl`, `--n-cpu-moe`, DirectIO: their own screen, with `auto` as the
default so the planner decides), `a` to ask one question and quit,
`p` to print the plan, `d` for `stratamoe doctor` and `h` for `stratamoe harnesses`.
Left arrow on the model list opens the chat history: every conversation
`stratamoe run` or `stratamoe agent` has had is kept under
`~/.local/share/stratamoe/history`, newest first, with who said what and `r` to
carry one on (`stratamoe run --resume`).

    stratamoe            interactive menu
    stratamoe --list     print the models it would offer, then exit
    stratamoe run MODEL.gguf    everything else is the engine, passed through
"""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

# Windows has neither module, and the menu is raw mode: rather than fail on the
# import, the launchers say so and fall back to their one-shot flags.
try:
    import termios
    import tty
except ImportError:                     # not a POSIX box
    termios = None                      # type: ignore[assignment]
    tty = None                          # type: ignore[assignment]
    HAS_RAW_TTY = False
else:
    HAS_RAW_TTY = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stratamoe_core as me  # noqa: E402  (same directory, single-file tool)

CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "stratamoe" / "config.json"

FONT = {
    "E": ["█▀▀▀", "█▀▀▀", "▀▀▀▀"],
    "A": ["█▀▀█", "█▄▄█", "▀  ▀"],
    "S": ["█▀▀▀", "▀▀▀█", "▀▀▀▀"],
    "Y": ["█  █", "▀▄▄▀", " ▀▀ "],
    "M": ["█▀▄▀█", "█ ▀ █", "▀   ▀"],
    "O": ["█▀▀█", "█  █", "▀▀▀▀"],
    " ": ["   ", "   ", "   "],
}

CTX_CHOICES = [0, 4096, 8192, 16384, 32768]
CACHE_CHOICES = [-1, 0, 512, 1024, 1536, 2048]
DIO_CHOICES = ["auto", "on", "off"]
MAX_CHOICES = [0, 64, 128, 256, 512]
STEP_CHOICES = [4, 8, 12, 24, 48]
SESSION_CHOICES = ["chat", "files", "serve", "harness"]
NONE_HARNESS = "none"
SESSION_HELP = {
    "chat": "plain conversation",
    "files": "chat + ls/read/grep/write/run",
    "serve": "leave the API up for a harness",
    "harness": "start the API, hand over",
}

SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PART_TAIL = re.compile(r"-\d{5}-of-\d{5}$")


def build_command(cfg: dict, model_path: Path, ask: str | None = None,
                  resume: str | None = None) -> list[str]:
    """The `stratamoe` argv a settings dict describes: one row, one flag.

    Shared by the menu and the no-terminal fallback, so both launch exactly
    what the screen says. `work dir` and `model id` fall back to the values
    stratamoe itself would have used when the row is blank. `resume` is a kept
    conversation's file, for when the history picked the chat.
    """
    session = str(cfg.get("session") or "chat")
    if session not in SESSION_CHOICES:
        session = "chat"
    harness = str(cfg.get("harness") or NONE_HARNESS)
    ctx = int(cfg.get("ctx", 8192))
    cache = int(cfg.get("cache_mib", -1))
    port = int(cfg.get("port", 8099))
    temp = float(cfg.get("temp", 0.7))
    max_tok = int(cfg.get("max", 0))
    max_steps = int(cfg.get("max_steps", 12))
    work_dir = str(cfg.get("dir") or "").strip() or str(Path.cwd())
    alias = str(cfg.get("alias") or "").strip() or me.ALIAS
    harness_cmd = str(cfg.get("harness_cmd") or "").strip()
    server = str(cfg.get("server") or "").strip()
    ngl = int(cfg.get("ngl", -1))
    cpu_moe = int(cfg.get("cpu_moe", -1))
    dio = str(cfg.get("dio") or "auto")
    tool = str(Path(__file__).resolve())
    # --server belongs to stratamoe itself, ahead of the subcommand
    head = [sys.executable, tool] + (["--server", server] if server else [])
    common = ["--ctx", str(ctx), "--cache-mib", str(cache), "--port", str(port)]
    # the placement overrides, only when the placement screen set them
    if ngl >= 0:
        common += ["--ngl", str(ngl)]
    if cpu_moe >= 0:
        common += ["--cpu-moe", str(cpu_moe)]
    if dio in ("on", "off"):
        common += ["--dio", dio]
    if session == "harness":
        if harness == NONE_HARNESS:
            return head + ["serve", str(model_path), "--alias", alias] + common
        # the chat's --max/--temp have no meaning for an agent, and only things
        # after a literal -- reach it
        cmd = (["--cmd", harness_cmd]
               if harness == "custom" and harness_cmd else [])
        return (head + ["harness", harness] + cmd + ["--alias", alias]
                + common + [str(model_path)])
    sub = {"chat": "run", "files": "agent", "serve": "serve"}[session]
    tail = [str(model_path)]
    if session == "files":
        tail += ["--dir", work_dir, "--max-steps", str(max_steps)]
        if bool(cfg.get("yolo")):
            tail += ["--yolo"]
    if session == "serve":
        tail += ["--alias", alias]
    elif ask:
        tail += ["--ask", ask]
    if resume and session in ("chat", "files"):
        tail += ["--resume", str(resume)]
    if session != "serve":
        tail += ["--max", str(max_tok), "--temp", f"{temp:.2f}"]
    return head + [sub] + tail + common


def short_path(text: str) -> str:
    """~/proj instead of /home/you/proj: a row is 16 columns wide."""
    home = str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def chat_title(chat: dict) -> str:
    """The first thing that was asked, on one line: a name for the chat."""
    for turn in chat.get("turns") or []:
        if turn.get("role") == "user":
            text = " ".join(str(turn.get("content") or "").split())
            if text:
                return text
    return "(nothing asked yet)"


def chat_name(chat: dict) -> str:
    """The model the chat was had with, split suffix dropped."""
    path = str(chat.get("path") or "").strip()
    if not path:
        return str(chat.get("model") or "model")
    return PART_TAIL.sub("", Path(path).stem) or Path(path).stem


def display_name(entry: dict) -> str:
    """The file stem, minus a split suffix: the GGUF's internal name is shared
    by every quant of a model, which makes the list unreadable."""
    stem = entry["path"].stem
    return PART_TAIL.sub("", stem) or stem


def splash() -> str:
    word = "STRATA MOE"
    return "\n".join(" ".join(FONT[ch][row] for ch in word) for row in range(3))


def clip(text: str, width: int) -> str:
    """Cut to a visible width without splitting an escape sequence."""
    out: list[str] = []
    visible = 0
    i = 0
    while i < len(text):
        m = me.ANSI_RE.match(text, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        if visible >= width:
            break
        out.append(text[i])
        visible += 1
        i += 1
    return "".join(out)


def fit(text: str, width: int) -> str:
    text = str(text)
    if len(text) <= width:
        return text.ljust(width)
    return text[: max(1, width - 1)] + "…"


def model_dirs() -> list[Path]:
    dirs = [Path.home() / "models"]
    extra = os.environ.get("STRATAMOE_MODELS", "")
    for piece in extra.split(os.pathsep):
        if piece.strip():
            dirs.append(Path(piece.strip()).expanduser())
    return [d for d in dirs if d.is_dir()]


def scan_models() -> list[dict]:
    """Every GGUF under the model dirs, one row per split set, biggest first."""
    found: list[dict] = []
    seen: set[Path] = set()
    for root in model_dirs():
        for path in sorted(root.rglob("*.gguf")):
            m = SPLIT.search(path.name)
            if m and m.group(1) != "00001":
                continue
            if path in seen:
                continue
            seen.add(path)
            try:
                info = me.ModelInfo(path)
            except (me.GGUFError, OSError):
                continue
            found.append({"path": path, "info": info})
    found.sort(key=lambda d: -d["info"].file_bytes)
    return found


# ---------------------------------------------------------------- terminal

# the bytes after ESC; `[A` is the common arrow, `OA` what application mode
# sends, and the `~` ones are the keys an arrow terminal also has
SEQUENCES = {
    "[A": "up", "[B": "down", "[C": "right", "[D": "left",
    "OA": "up", "OB": "down", "OC": "right", "OD": "left",
    "[H": "home", "[F": "end", "[1~": "home", "[4~": "end",
    "[5~": "pageup", "[6~": "pgdn",
}


class Term:
    """Raw keyboard in, alternate screen out. Always restores what it took."""

    def __init__(self) -> None:
        self.fd = sys.stdin.fileno()
        self.saved = None
        # a resize arrives as a signal, and a signal does not wake a blocked
        # read: the handler drops a byte in a pipe that key() also waits on
        self._rfd, self._wfd = os.pipe()
        os.set_blocking(self._rfd, False)
        os.set_blocking(self._wfd, False)
        self._old_winch = None

    def enter(self) -> None:
        if not HAS_RAW_TTY:
            raise SystemExit(
                "  the menu needs a POSIX terminal (termios). On Windows use the\n"
                "  flags instead: stratamoe --list, --harnesses, --dry-run,\n"
                "  --session serve --model NAME")
        self.saved = termios.tcgetattr(self.fd)
        tty.setraw(self.fd)
        try:
            self._old_winch = signal.signal(signal.SIGWINCH, self._on_winch)
        except (ValueError, OSError):
            self._old_winch = None
        self.write("\033[?1049h\033[?25l")

    def _on_winch(self, *_: object) -> None:
        try:
            os.write(self._wfd, b"r")
        except OSError:
            pass

    def leave(self) -> None:
        self.write("\033[?25h\033[?1049l")
        if self._old_winch is not None:
            try:
                signal.signal(signal.SIGWINCH, self._old_winch)
            except (ValueError, OSError):
                pass
            self._old_winch = None
        if HAS_RAW_TTY and self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None

    @staticmethod
    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def key(self) -> str:
        while True:
            ready, _, _ = select.select([self.fd, self._rfd], [], [], None)
            if self._rfd in ready:
                try:
                    os.read(self._rfd, 64)
                except OSError:
                    pass
                return "resize"
            b = os.read(self.fd, 1)
            if not b:
                return "quit"
            if b == b"\x1b":
                # a lone Esc arrives alone; an arrow key keeps going: [ A / [ B
                seq = b""
                while True:
                    ready, _, _ = select.select([self.fd], [], [], 0.05)
                    if not ready:
                        break
                    seq += os.read(self.fd, 1)
                    last = seq[-1:]
                    if last.isalpha() or last == b"~":
                        break
                if not seq:
                    return "esc"
                return SEQUENCES.get(seq.decode("latin-1"), "other")
            ch = b.decode("latin-1")
            if ch in ("\r", "\n"):
                return "enter"
            if ch == "\x03":
                return "quit"
            if ch.lower() == "q":
                return "quit"
            return ch.lower() if ch.isalpha() else "other"


# ---------------------------------------------------------------------- ui

class UI:
    def __init__(self, models: list[dict], cfg: dict) -> None:
        self.models = models
        self.term = Term()
        self.screen = "models"
        self.sel = 0
        self.set_sel = 0
        self.ctx = int(cfg.get("ctx", 8192))
        self.cache = int(cfg.get("cache_mib", -1))
        self.max_tok = int(cfg.get("max", 0))
        self.temp = float(cfg.get("temp", 0.7))
        self.port = int(cfg.get("port", 8099))
        self.max_steps = int(cfg.get("max_steps", 12))
        if self.max_steps not in STEP_CHOICES:
            self.max_steps = min(STEP_CHOICES, key=lambda n: abs(n - self.max_steps))
        self.yolo = bool(cfg.get("yolo", False))
        self.work_dir = str(cfg.get("dir") or "")
        self.alias = str(cfg.get("alias") or "")
        self.server = str(cfg.get("server") or "")
        # the placement screen: -1/auto means the planner decides, so the
        # settings a new user sees stay the planner's own numbers
        self.ngl = int(cfg.get("ngl", -1))
        self.cpu_moe = int(cfg.get("cpu_moe", -1))
        self.dio = str(cfg.get("dio") or "auto")
        if self.dio not in DIO_CHOICES:
            self.dio = "auto"
        self.adv_sel = 0
        self.session = str(cfg.get("session", "chat"))
        if self.session not in SESSION_CHOICES:
            self.session = "chat"
        # every harness stratamoe knows is offered, installed or not (the note
        # says which), bookended by "none" and the custom command
        self.harnesses = [NONE_HARNESS] + list(me.HARNESSES)
        self.harness = str(cfg.get("harness") or NONE_HARNESS)
        if self.harness not in self.harnesses:
            self.harness = NONE_HARNESS
        self.harness_cmd = str(cfg.get("harness_cmd") or "")
        # the left-arrow panel: kept conversations, the one on screen, its top
        self.chats: list[dict] = []
        self.chat_sel = 0
        self.view: dict = {}
        self.view_top = 0
        self.notice = ""
        for i, m in enumerate(models):
            if str(m["path"]) == cfg.get("model"):
                self.sel = i
        self.gpus: list[dict] = []
        try:
            self.gpus = me.gpu_devices(me.llama_binary(self.server.strip() or None))
        except SystemExit:
            pass

    # -- drawing -------------------------------------------------------
    @property
    def model(self) -> dict:
        return self.models[self.sel]

    def header(self, compact: bool = False) -> list[str]:
        cols, _ = shutil.get_terminal_size((80, 24))
        out = [""]
        long_title = "big MoE on the edge · pick a model, tweak the settings, run"
        short_title = "pick a model · settings · run"
        title = long_title if cols >= len(long_title) + 2 else short_title
        # the settings screen has more rows than the list: it keeps the name
        # and gives the banner's four lines back to them
        if not compact and cols >= len(splash().splitlines()[0]) + 2:
            for line in splash().splitlines():
                out.append("  " + me.c("36", line))
        else:
            out.append("  " + me.c("36", fit("STRATA MOE", min(30, cols - 2))))
        out.append("  " + me.c("2", fit(title, max(20, cols - 2))))
        out.append("")
        return out

    def frame(self) -> list[str]:
        return {"models": self.frame_models, "settings": self.frame_settings,
                "advanced": self.frame_advanced, "history": self.frame_history,
                "view": self.frame_view}[self.screen]()

    def frame_models(self) -> list[str]:
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header()
        if cols >= 68:
            hint = (f"   {len(self.models)} found   ↑↓ ⏎   ← history"
                    "   d doctor   h harnesses   q")
        elif cols >= 52:
            hint = f"   {len(self.models)} found   ↑↓ ⏎  ← history  q"
        else:
            hint = f"   {len(self.models)} found   ↑↓  ⏎  q"
        out.append("  " + me.c("1", "models") + me.c("2", fit(hint, max(12, cols - 10))))
        out.append("")
        height = max(3, rows - 11)
        start = max(0, min(self.sel - height // 2, len(self.models) - height))
        # name, 9-wide size, quant, 10-wide arch; drop the last two columns
        # rather than wrap when the window is too narrow for them
        # name, 9-wide size, quant, 10-wide arch; the arch is the first column
        # to go when the window is too narrow for it
        prefix = 4
        budget = max(20, cols - prefix)
        has_arch = cols >= 62
        fixed = 23 if has_arch else 12
        name_w = max(12, min(48, int((budget - fixed) * 0.58)))
        quant_w = max(8, budget - fixed - name_w) if budget - fixed > name_w + 7 else 0
        for i in range(start, min(len(self.models), start + height)):
            info = self.models[i]["info"]
            row = f"{fit(display_name(self.models[i]), name_w)} {me.human(info.file_bytes):>9}"
            if quant_w:
                row += f"  {fit(info.quant, quant_w)}"
            if has_arch:
                row += f" {fit(info.arch, 10)}"
            if i == self.sel:
                out.append("  " + me.c("36", "▸ " + row))
            else:
                out.append("    " + row)
        out.append("")
        if len(self.models) > height:
            out.append("  " + me.c("2", f"{self.sel + 1} of {len(self.models)}"))
        return out

    def rows(self) -> list[tuple[str, str, str, str]]:
        """(name, value, note, kind) for every knob stratamoe has.

        `kind` says how the row is driven: choice/number cycle with ←→, bool
        toggles, text is typed with `e`.
        """
        info = self.model["info"]
        if not info.is_moe:
            cache = "n/a (dense)"
        else:
            cache = "auto" if self.cache < 0 else ("off" if self.cache == 0 else f"{self.cache} MiB")
        biggest = "unlimited" if self.max_tok <= 0 else f"{self.max_tok} tokens"
        # 0 is `auto`: the window the machine pays for, said in tokens here so
        # the row still answers "how big is it"
        ctx_tokens = self.ctx if self.ctx > 0 else self.auto_ctx(info)
        ctx_value = (f"auto · {ctx_tokens} tok" if self.ctx <= 0
                     else f"{ctx_tokens} tokens")
        ctx_note = ("sized to this box · window slides" if self.ctx <= 0
                    else f"KV cache ~{me.human(info.kv_per_ctx() * ctx_tokens)}")
        work = short_path(self.work_dir or str(Path.cwd()))
        work_note = "the sandbox for files"
        if self.work_dir and not Path(work).expanduser().is_dir():
            work_note = "no such directory"
        server_note = "llama-server binary"
        if self.server.strip() and not (shutil.which(self.server)
                                        or Path(self.server).expanduser().is_file()):
            server_note = "not found"
        return [
            ("context", ctx_value, ctx_note, "choice"),
            ("hot cache", cache, "VRAM cache for CPU experts", "choice"),
            ("max tokens", biggest, "no ceiling; Ctrl-C stops it", "choice"),
            ("temperature", f"{self.temp:.2f}", "0 = greedy", "choice"),
            ("max steps", str(self.max_steps), "tool calls per question", "choice"),
            ("approvals", "auto (no prompts)" if self.yolo else "ask first",
             "write and run, when session is files", "bool"),
            ("work dir", work, work_note, "text"),
            ("session", self.session, SESSION_HELP[self.session], "choice"),
            ("harness", self.harness, self.harness_note(), "choice"),
            ("harness cmd", self.harness_cmd or "not set",
             "from $STRATAMOE_HARNESS_CMD", "text"),
            ("port", str(self.port), "127.0.0.1", "number"),
            ("model id", self.alias or me.ALIAS, "id served over the API", "text"),
            ("server", self.server or "from PATH", server_note, "text"),
        ]

    def row_index(self, name: str) -> int:
        for i, row in enumerate(self.rows()):
            if row[0] == name:
                return i
        raise KeyError(name)

    def harness_note(self) -> str:
        """What picking this harness would do, said in the row itself."""
        if self.harness == NONE_HARNESS:
            return "just leave the API up"
        if self.harness == "custom":
            text = (self.harness_cmd or os.environ.get("STRATAMOE_HARNESS_CMD") or "").strip()
            return f"runs {text}" if text else "needs harness_cmd"
        command = (me.HARNESSES.get(self.harness) or {}).get("command") or []
        if command and not shutil.which(command[0]):
            return f"{command[0]} is not on PATH"
        return ("takes over this terminal" if self.session == "harness"
                else "used when session is harness")

    def advanced_rows(self) -> list[tuple[str, str, str, str]]:
        """(name, value, note, kind) for the placement overrides.

        `auto` is the planner's own number of layers and expert layers, so a
        new user never has to know what -ngl or --n-cpu-moe are. They live on
        this screen rather than in the settings for the same reason.
        """
        info = self.model["info"]
        gpu = "auto" if self.ngl < 0 else f"{self.ngl} of {info.layers}"
        if not info.is_moe:
            experts = "n/a (dense)"
        else:
            experts = ("auto" if self.cpu_moe < 0
                       else f"{self.cpu_moe} of {info.expert_layer_count}")
        return [
            ("gpu layers", gpu, "override -ngl", "number"),
            ("cpu experts", experts,
             "override --n-cpu-moe" if info.is_moe else "no expert layers", "number"),
            ("direct io", self.dio, "-lm dio, for the NVMe", "choice"),
        ]

    def adjust_advanced(self, row: int, delta: int) -> None:
        entries = self.advanced_rows()
        if not 0 <= row < len(entries):
            return
        name = entries[row][0]
        info = self.model["info"]
        if name == "gpu layers":
            self.ngl = self._cycle(list(range(-1, info.layers + 1)),
                                   -1 if self.ngl < 0 else self.ngl, delta)
        elif name == "cpu experts" and info.is_moe:
            self.cpu_moe = self._cycle(list(range(-1, info.expert_layer_count + 1)),
                                       -1 if self.cpu_moe < 0 else self.cpu_moe, delta)
        elif name == "direct io":
            i = DIO_CHOICES.index(self.dio) if self.dio in DIO_CHOICES else 0
            self.dio = DIO_CHOICES[(i + delta) % len(DIO_CHOICES)]

    def edit_advanced(self, row: int) -> None:
        """Typing the exact number, or `-` to hand the row back to the planner."""
        entries = self.advanced_rows()
        if not 0 <= row < len(entries):
            return
        name = entries[row][0]
        info = self.model["info"]
        if name == "gpu layers":
            limit = info.layers
            current = "" if self.ngl < 0 else str(self.ngl)
        elif name == "cpu experts" and info.is_moe:
            limit = info.expert_layer_count
            current = "" if self.cpu_moe < 0 else str(self.cpu_moe)
        else:
            return
        text = self.prompt(f"{name} · 0-{limit}, `-` for auto", current)
        if text is None:
            return
        if not text:
            value = -1
        else:
            try:
                value = max(0, min(int(text), limit))
            except ValueError:
                return
        if name == "gpu layers":
            self.ngl = value
        else:
            self.cpu_moe = value

    def summary(self, plan) -> str:
        info = plan.info
        bits = []
        if info.is_moe:
            bits.append(f"trunk + {plan.gpu_expert_layers}/{info.expert_layer_count} expert layers")
            if plan.moe_cache:
                bits.append(f"{me.human(plan.moe_cache)} cache")
        else:
            bits.append(f"{plan.ngl}/{info.layers} layers on GPU")
        if info.is_moe or plan.ngl < info.layers:
            bits.append(f"{me.human(plan.ram_used)} in RAM")
        if plan.streaming:
            bits.append("streams from NVMe")
        return " + ".join(bits)

    def auto_ctx(self, info=None) -> int:
        """`auto`: the window free RAM pays for, instead of a fixed count.

        The window is the KV cache, so "unlimited" can only mean "as much as
        this box can hold"; `--context-shift` is what keeps a reply from
        stopping at the end of it.
        """
        return me.default_ctx(info or self.model["info"], me.meminfo()[1])

    def planned(self, info):
        """The plan the settings describe, placement overrides included."""
        ctx = self.ctx if self.ctx > 0 else self.auto_ctx(info)
        return me.make_plan(info, ctx, self.gpus, self.cache,
                            self.ngl if self.ngl >= 0 else None,
                            self.cpu_moe if self.cpu_moe >= 0 else None,
                            self.dio)

    def frame_rows(self, title: str, entries: list[tuple[str, str, str, str]],
                   sel: int, hint: str) -> list[str]:
        """The settings and the placement screen share their frame."""
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header(compact=True)
        out.append("  " + me.c("1", title)
                   + me.c("2", "   " + fit(display_name(self.model), max(20, cols - 16))))
        out.append("")
        tail: list[str] = []
        try:
            plan = self.planned(self.model["info"])
            tail.append("  " + me.c("2", "placement  ") + fit(self.summary(plan), cols - 16))
            tail.append("  " + me.c("2", "flags      ")
                        + fit(" ".join(plan.flags()), cols - 16))
        except Exception as exc:  # never let a bad plan hide the menu
            tail.append("  " + me.c("31", fit(f"cannot plan: {exc}", max(20, cols - 2))))
        tail.append("")
        tail.append("  " + me.c("2", fit(hint, max(20, cols - 2))))
        # draw() keeps the frame inside rows-1 lines: fit the rows to what is
        # left, dropping the blank gap and then scrolling before the hint goes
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
            line = f"{'▸' if i == sel else ' '} {fit(name, 12)} {fit(value, 16)}"
            if note_w > 6:
                line += " " + fit(note, note_w)
            out.append("  " + (me.c("36", line) if i == sel else line))
        if len(entries) > body:
            out.append("  " + me.c("2", f"{start + 1}-{min(len(entries), start + body)}"
                                    f" of {len(entries)}"))
        elif gap:
            out.append("")
        out.extend(tail)
        return out

    def frame_settings(self) -> list[str]:
        hint = "↑↓ move  ←→ value  e edit  ⏎ start  a ask  p plan  x placement  esc back"
        return self.frame_rows("settings", self.rows(), self.set_sel, hint)

    def frame_advanced(self) -> list[str]:
        hint = "↑↓ move  ←→ value  e type a number  p plan  esc back"
        return self.frame_rows("placement", self.advanced_rows(), self.adv_sel, hint)

    # -- history -------------------------------------------------------
    def open_history(self) -> None:
        """Left arrow: the kept conversations, newest first."""
        self.chats = me.recent_history()
        self.chat_sel = min(self.chat_sel, max(0, len(self.chats) - 1))
        self.notice = ""
        self.screen = "history"

    def open_chat(self, index: int) -> None:
        if not 0 <= index < len(self.chats):
            return
        self.view = self.chats[index]
        self.view_top = 0
        self.screen = "view"

    def resume(self, chat: dict) -> None:
        """Carry the conversation on: same model, same session kind."""
        path = Path(str(chat.get("path") or "")).expanduser()
        if not chat.get("file") or not path.is_file():
            self.notice = f"cannot resume: {path.name or 'the model'} is not there"
            self.screen = "history"     # where the notice is drawn
            return
        settings = self.cfg()
        settings["session"] = "files" if chat.get("kind") == "files" else "chat"
        self.launch(build_command(settings, path, resume=str(chat["file"])))

    def frame_history(self) -> list[str]:
        cols, rows = shutil.get_terminal_size((80, 24))
        out = self.header(compact=True)
        where = short_path(str(me.history_dir()))
        out.append("  " + me.c("1", "history")
                   + me.c("2", "   " + fit(f"{len(self.chats)} chats kept in {where}",
                                            max(20, cols - 12))))
        out.append("")
        tail: list[str] = []
        if self.notice:
            tail.append("  " + me.c("33", fit(self.notice, max(20, cols - 2))))
        tail.append("")
        tail.append("  " + me.c("2", fit("↑↓ move  ⏎ open  r resume  esc back",
                                          max(20, cols - 2))))
        if not self.chats:
            body: list[str] = []
            out.append("  " + me.c("2", fit("nothing kept yet: every chat stratamoe starts",
                                            max(20, cols - 2))))
            out.append("  " + me.c("2", fit("is listed here afterwards", max(20, cols - 2))))
        else:
            body = self.chats
        room = max(3, rows - 1 - len(out) - len(tail))
        start = max(0, min(self.chat_sel - room // 2, len(body) - room))
        for i in range(start, min(len(body), start + room)):
            chat = body[i]
            when = str(chat.get("started") or "")[5:16]
            kind = "files" if chat.get("kind") == "files" else "chat"
            turns = len(chat.get("turns") or [])
            line = f"{when}  {kind:<5} {turns:>2}  "
            if cols >= 52:
                line += chat_name(chat) + "  ·  "
            line = fit(line + chat_title(chat), max(12, cols - (4 if cols >= 52 else 7)))
            if i == self.chat_sel and body:
                out.append("  " + me.c("36", "▸ " + line))
            else:
                out.append("    " + line)
        if len(body) > room:
            out.append("  " + me.c("2", f"{start + 1}-{min(len(body), start + room)}"
                                    f" of {len(body)}"))
        out.extend(tail)
        return out

    def view_lines(self, width: int) -> list[str]:
        """The conversation, wrapped to the window, one turn at a time."""
        out: list[str] = []
        for turn in self.view.get("turns") or []:
            text = str(turn.get("content") or "").strip()
            if not text:
                continue
            if turn.get("role") == "user":
                out.append(me.c("32", "you") + me.c("2", " ›"))
            else:
                out.append(me.c("36", "moe") + me.c("2", " ◆"))
            for para in text.splitlines():
                for chunk in textwrap.wrap(para, width) or [""]:
                    out.append("  " + chunk)
            out.append("")
        return out or [me.c("2", "(nothing said yet)")]

    def frame_view(self) -> list[str]:
        cols, rows = shutil.get_terminal_size((80, 24))
        chat = self.view
        out = self.header(compact=True)
        kind = "files" if chat.get("kind") == "files" else "chat"
        head = f"{chat_name(chat)}  ·  {kind}  ·  {chat.get('started') or ''}"
        out.append("  " + me.c("1", "chat")
                   + me.c("2", "   " + fit(head, max(12, cols - 12))))
        out.append("")
        lines = self.view_lines(max(20, cols - 8))
        room = max(3, rows - 1 - len(out) - 2)
        top = max(0, min(self.view_top, len(lines) - room))
        self.view_top = top
        for line in lines[top:top + room]:
            out.append("  " + line)
        out.append("")
        foot = "↑↓ scroll  r resume  esc back"
        if len(lines) > room:
            foot = f"{top + 1}-{min(len(lines), top + room)} of {len(lines)}   " + foot
        out.append("  " + me.c("2", fit(foot, max(20, cols - 2))))
        return out

    def draw(self) -> None:
        cols, rows = shutil.get_terminal_size((80, 24))
        # a frame taller than the window scrolls the top away; drop the tail
        lines = self.frame()[: max(6, rows - 1)]
        out = ["\033[H"]
        for line in lines:
            # raw mode has OPOST off, so "\n" alone moves down and keeps the
            # column: every line needs an explicit CR, and the erase hides the
            # tail of a longer previous frame
            out.append(clip(line, cols) + "\033[K\r\n")
        out.append("\033[J")
        self.term.write("".join(out))

    # -- settings ------------------------------------------------------
    @staticmethod
    def _cycle(choices: list[int], current: int, delta: int) -> int:
        if current in choices:
            i = choices.index(current)
        else:
            i = min(range(len(choices)), key=lambda k: abs(choices[k] - current))
        return choices[(i + delta) % len(choices)]

    def adjust(self, row: int, delta: int) -> None:
        """Driven by name, not index: adding a row must not rewire the others."""
        if not 0 <= row < len(self.rows()):
            return
        name = self.rows()[row][0]
        if name == "context":
            self.ctx = self._cycle(CTX_CHOICES, self.ctx, delta)
        elif name == "hot cache":
            self.cache = self._cycle(CACHE_CHOICES, self.cache, delta)
        elif name == "max tokens":
            self.max_tok = self._cycle(MAX_CHOICES, self.max_tok, delta)
        elif name == "temperature":
            self.temp = max(0.0, min(1.5, round(self.temp + 0.05 * delta, 2)))
        elif name == "max steps":
            self.max_steps = self._cycle(STEP_CHOICES, self.max_steps, delta)
        elif name == "approvals":
            self.yolo = not self.yolo
        elif name == "session":
            i = SESSION_CHOICES.index(self.session)
            self.session = SESSION_CHOICES[(i + delta) % len(SESSION_CHOICES)]
        elif name == "harness":
            i = (self.harnesses.index(self.harness)
                 if self.harness in self.harnesses else 0)
            self.harness = self.harnesses[(i + delta) % len(self.harnesses)]
        elif name == "port":
            self.port = max(8000, min(9000, self.port + delta))

    def prompt(self, label: str, current: str = "") -> str | None:
        """Ask for a line in cooked mode: raw mode has no line editing.

        Returns None when the line is empty or the user backs out, so callers
        can treat "nothing typed" as "leave it as it was".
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

    def edit(self, row: int) -> None:
        """Typing into the text rows: work dir, harness cmd, model id, server."""
        if not 0 <= row < len(self.rows()):
            return
        name, _value, _note, kind = self.rows()[row]
        if kind != "text":
            return
        current = {"work dir": self.work_dir, "harness cmd": self.harness_cmd,
                   "model id": self.alias, "server": self.server}[name]
        hint = {"work dir": "the only directory ls/read/grep/write/run may touch",
                "harness cmd": "what the custom harness runs",
                "model id": "blank serves as stratamoe",
                "server": "blank looks on PATH"}[name]
        text = self.prompt(f"{name} · {hint}", current)
        if text is None:
            return
        if name == "work dir":
            self.work_dir = text
        elif name == "harness cmd":
            self.harness_cmd = text
        elif name == "model id":
            self.alias = text
        else:
            self.server = text

    # -- running -------------------------------------------------------
    def cfg(self) -> dict:
        return {"ctx": self.ctx, "cache_mib": self.cache, "max": self.max_tok,
                "temp": self.temp, "max_steps": self.max_steps,
                "yolo": self.yolo, "dir": self.work_dir, "port": self.port,
                "session": self.session, "harness": self.harness,
                "harness_cmd": self.harness_cmd, "alias": self.alias,
                "server": self.server, "ngl": self.ngl,
                "cpu_moe": self.cpu_moe, "dio": self.dio}

    def command(self, ask: str | None = None,
                resume: str | None = None) -> list[str]:
        return build_command(self.cfg(), self.model["path"], ask, resume)

    def tool_argv(self, *rest: str) -> list[str]:
        argv = [sys.executable, str(Path(__file__).resolve())]
        if self.server.strip():
            argv += ["--server", self.server.strip()]
        return argv + list(rest)

    def launch(self, cmd: list[str] | None = None) -> None:
        self.save()
        # hand the real terminal, in cooked mode, to the chat
        self.term.leave()
        try:
            code = subprocess.run(cmd or self.command()).returncode
        except KeyboardInterrupt:
            code = 0
        if code:
            # the model list would be drawn straight over the error that made
            # the launch fail: keep it on screen until a key
            try:
                sys.stdout.write("\n  " + me.c("2", "press enter to go back"))
                sys.stdout.flush()
                sys.stdin.readline()
            except (KeyboardInterrupt, OSError):
                pass
        self.term.enter()
        self.screen = "models"

    def show(self, args: list[str]) -> None:
        """Run a read-only stratamoe subcommand and hold the screen until a key."""
        self.term.leave()
        try:
            subprocess.run(self.tool_argv(*args))
            sys.stdout.write("\n  " + me.c("2", "press enter to go back"))
            sys.stdout.flush()
            sys.stdin.readline()
        except (KeyboardInterrupt, OSError):
            pass
        finally:
            self.term.enter()

    def plan(self) -> None:
        argv = ["plan", str(self.model["path"]),
                "--ctx", str(self.ctx), "--cache-mib", str(self.cache)]
        if self.ngl >= 0:
            argv += ["--ngl", str(self.ngl)]
        if self.cpu_moe >= 0:
            argv += ["--cpu-moe", str(self.cpu_moe)]
        if self.dio in ("on", "off"):
            argv += ["--dio", self.dio]
        self.show(argv)

    def ask_once(self) -> None:
        """One question, the answer, back to the menu: `--ask`, from a menu."""
        if self.session in ("serve", "harness"):
            return
        question = self.prompt("ask once, then exit", "")
        if not question:
            return
        self.launch(self.command(question))

    def save(self) -> None:
        cfg = {"model": str(self.model["path"]), **self.cfg()}
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        except OSError:
            pass

    def run(self) -> int:
        self.term.enter()
        try:
            while True:
                self.draw()
                key = self.term.key()
                if key == "quit":
                    return 0
                if key == "d":
                    self.show(["doctor"])
                    continue
                if key == "h":
                    self.show(["harnesses", "--port", str(self.port)])
                    continue
                if self.screen == "models":
                    if key == "up":
                        self.sel = (self.sel - 1) % len(self.models)
                    elif key == "down":
                        self.sel = (self.sel + 1) % len(self.models)
                    elif key == "left":
                        self.open_history()
                    elif key == "enter":
                        self.screen = "settings"
                        self.set_sel = 0
                elif self.screen == "history":
                    if key == "up":
                        self.chat_sel = (self.chat_sel - 1) % max(1, len(self.chats))
                    elif key == "down":
                        self.chat_sel = (self.chat_sel + 1) % max(1, len(self.chats))
                    elif key == "enter":
                        self.open_chat(self.chat_sel)
                    elif key == "r":
                        if self.chats:
                            self.resume(self.chats[self.chat_sel])
                    elif key == "esc":
                        self.screen = "models"
                elif self.screen == "advanced":
                    if key == "up":
                        self.adv_sel = (self.adv_sel - 1) % len(self.advanced_rows())
                    elif key == "down":
                        self.adv_sel = (self.adv_sel + 1) % len(self.advanced_rows())
                    elif key == "left":
                        self.adjust_advanced(self.adv_sel, -1)
                    elif key == "right":
                        self.adjust_advanced(self.adv_sel, 1)
                    elif key == "e":
                        self.edit_advanced(self.adv_sel)
                    elif key == "p":
                        self.plan()
                    elif key == "esc":
                        self.screen = "settings"
                elif self.screen == "view":
                    _cols, height = shutil.get_terminal_size((80, 24))
                    page = max(5, height - 12)
                    if key == "down":
                        self.view_top += 1
                    elif key == "up":
                        self.view_top = max(0, self.view_top - 1)
                    elif key == "pgdn":
                        self.view_top += page
                    elif key == "pgup":
                        self.view_top = max(0, self.view_top - page)
                    elif key == "home":
                        self.view_top = 0
                    elif key == "end":
                        self.view_top = 1 << 30      # the frame clamps it
                    elif key == "r":
                        self.resume(self.view)
                    elif key == "esc":
                        self.screen = "history"
                else:
                    if key == "up":
                        self.set_sel = (self.set_sel - 1) % len(self.rows())
                    elif key == "down":
                        self.set_sel = (self.set_sel + 1) % len(self.rows())
                    elif key == "left":
                        self.adjust(self.set_sel, -1)
                    elif key == "right":
                        self.adjust(self.set_sel, 1)
                    elif key == "e":
                        self.edit(self.set_sel)
                    elif key == "p":
                        self.plan()
                    elif key == "a":
                        self.ask_once()
                    elif key == "x":
                        self.screen = "advanced"
                        self.adv_sel = 0
                    elif key == "esc":
                        self.screen = "models"
                    elif key == "enter":
                        self.launch()
        finally:
            self.term.leave()


def load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def plain(models: list[dict], cfg: dict) -> int:
    """No terminal to drive: number the models and take the answer."""
    for i, m in enumerate(models, 1):
        info = m["info"]
        print(f"{i:3d}. {info.name}  {me.human(info.file_bytes)}  {info.quant}")
    try:
        pick = input("model number [1]: ").strip() or "1"
    except EOFError:
        return 1
    try:
        model = models[int(pick) - 1]
    except (ValueError, IndexError):
        print("no such model", file=sys.stderr)
        return 2
    settings = dict(cfg)
    if (str(settings.get("session") or "chat") == "harness"
            and str(settings.get("harness") or NONE_HARNESS) == NONE_HARNESS):
        settings["session"] = "serve"   # nothing to hand over to: leave it up
    return subprocess.run(build_command(settings, model["path"])).returncode


MENU_ARGV = {"--help", "-h", "--list"}


def main(argv: list[str]) -> int:
    # everything else -- run, agent, serve, plan, doctor, art, harness,
    # harnesses, and the global --server -- belongs to the engine, so the
    # product is one command: `stratamoe run MODEL.gguf` starts a chat
    if argv and argv[0] not in MENU_ARGV:
        return me.main(argv)
    if "--help" in argv or "-h" in argv:
        print(__doc__.strip())
        return 0
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if interactive:
        # scanning reads every model header, which is not instant on a cold page
        # cache: say so instead of showing a blank screen
        sys.stdout.write("  scanning " + ", ".join(str(d) for d in model_dirs()) + " ...\r")
        sys.stdout.flush()
    models = scan_models()
    if interactive:
        sys.stdout.write(" " * 78 + "\r")
        sys.stdout.flush()
    if "--list" in argv:
        if not models:
            print(f"no .gguf under {', '.join(str(d) for d in model_dirs())}")
            return 1
        for m in models:
            info = m["info"]
            print(f"{me.human(info.file_bytes):>9}  {info.quant:<28} {m['path']}")
        return 0
    if not models:
        dirs = ", ".join(str(d) for d in model_dirs()) or "~/models"
        print(f"stratamoe: no .gguf files under {dirs}", file=sys.stderr)
        print("  put a model there, or set STRATAMOE_MODELS=/path/to/models", file=sys.stderr)
        return 1
    cfg = load_config()
    if not interactive:
        return plain(models, cfg)
    return UI(models, cfg).run()


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print()
        sys.exit(130)
