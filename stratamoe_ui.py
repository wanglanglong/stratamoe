#!/usr/bin/env python3
"""
stratamoe -- the library the menu is built on.

The GGUF header reader and the model list, the raw terminal reader, and the
chat, file tools and kept transcripts that run against the strata engine over
the OpenAI API. The menu itself is `stratamoe`; this file starts no engine, so
what it answers is an address:

    ./stratamoe_ui.py run   --url http://127.0.0.1:8080 --ask "hello"
    ./stratamoe_ui.py run   --url ... --resume FILE    # a kept conversation
    ./stratamoe_ui.py agent --url ... --dir ~/proj     # file tools, one directory
    ./stratamoe_ui.py harnesses --port 8080            # what can talk to it

Every conversation is kept under `~/.local/share/stratamoe/history`, newest
first, so `--resume` picks one up where it stopped.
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
    """The menu lives in `stratamoe`. This file is the library it is built on,
    plus the chat and the file tools behind --url: everything else is that
    engine's, so a bare run just says where the menu went."""
    if not argv or argv[0] in ("-h", "--help"):
        print((__doc__ or "").strip())
        print()
        print("  the menu is `stratamoe`; this file only answers"
              " run --url / agent --url / harnesses")
        return 0
    return me.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
