# stratamoe

A menu in front of the
engine: every installed mixture-of-experts model on one screen, its settings a
key away, and a reply ceiling that is not pi's 16k default.

```
  █▀▀▀ █▀▀▀█ █▀▀█  █▀▀█ █▀▀▀█ █▀▀█     █▀▄▀█ █▀▀█ █▀▀▀
  ▀▀▀█   █   █▄▄▀  █▄▄█   █   █▄▄█     █ ▀ █ █  █ █▀▀▀
  ▀▀▀▀   ▀   ▀  ▀  ▀  ▀   ▀   ▀  ▀     ▀   ▀ ▀▀▀▀ ▀▀▀▀
  big MoE on the strata engine · pick a model, set the ceiling

  models   4 installed   ↑↓ ⏎   d doctor   q
    Qwen4-35B-A3B-UD-Q4_K_M                        32.8 GB  qwen4exp
    Qwen4-35B-A3B-UD-Q2_K_XL                       25.8 GB  qwen4exp
  ▸ Qwen4-35B-A3B UD-IQ2_XS                        22.8 GB  qwen4exp
    Qwen4-35B-A3B-UD-IQ1_S                         19.8 GB  qwen4exp
  3 from models/ · their config is built here
```

**Why it exists.** pi caps every request at its model entry's `maxTokens`, and
an entry without one gets 16384 (`provider-composer.js`). That is the 16k a
large `write` tool call runs into: the reply is cut off half-way and the tool
arguments arrive truncated. There is no switch for it in the agent, so this menu
owns the number instead -- it writes the ceiling you pick into the `strata`
entry of `~/.pi/agent/models.json` before pi starts, and hands it to the chat as
`--max`.

## Install

A package pins the launcher to one GPU vendor and one backend. On Linux that
backend is the engine:

| package | card | engine |
|---|---|---|
| `stratamoe-amd-rocm` | AMD | `strata-poly`, ROCm/HIP |
| `stratamoe-amd-vulkan` | AMD | llama.cpp, Vulkan |
| `stratamoe-intel-vulkan` | Intel | llama.cpp, Vulkan |
| `stratamoe-intel-sycl` | Intel | `strata-poly`, Level Zero |
| `stratamoe-nvidia-vulkan` | NVIDIA | llama.cpp, Vulkan |
| `stratamoe-nvidia-cuda` | NVIDIA | `strata-poly`, CUDA |

```sh
python3 packaging/build.py                 # dist/: .deb + .tar.gz per Linux variant,
                                           # .zip per Windows variant, one macOS archive
sudo dpkg -i dist/stratamoe-amd-rocm_0.2.0_all.deb
# or, anywhere else:
./install.sh                               # PREFIX=~/.local ./install.sh
```

Then drop the `.gguf` in the install's `models/` folder and run `stratamoe`:
that is the whole setup. `PREFIX=~/.local` keeps that folder yours; after a
`dpkg -i` the install belongs to root, so the folder is
`~/.local/share/stratamoe/models` instead, made on the first run with the same
`PUT-MODELS-HERE.txt` in it.

On Windows each variant is a `.zip`: unzip it, put the `.gguf` in
`lib\stratamoe\models`, and run `stratamoe.cmd` -- or
`powershell -ExecutionPolicy Bypass -File install.ps1` to put it on your PATH.
The same six names exist there, and each one really is that backend: the zips
pin the **llama.cpp** build for it — `win-cuda`, `win-rocm` (`win-hip-radeon` on
older releases), `win-sycl`, `win-vulkan` — so a native `llama-server.exe`
starts. The engine cannot come along: `strata-poly` is built for a
POSIX install (`venv/bin/python`, `env-amd.sh`, the `render` group for
`/dev/kfd`), so the zips drive llama.cpp instead of half-starting an engine that
would not run. Windows has no `termios` either, so there is no raw-mode menu —
the flags are the whole tool (`--list`, `--harnesses`, `--dry-run`, `--session
serve --model NAME`, `--set KEY=VALUE`).

macOS is a single archive, `stratamoe-0.2.1-macos.tar.gz`: unpack it and run
`./install.sh`. There is no vendor split there, because macOS has no ROCm, no
CUDA and no Level Zero to split over — llama.cpp reaches the Apple GPU through
Metal, so the package pins `metal` and starts llama.cpp's Metal `llama-server`,
on Apple Silicon and Intel Macs alike. The menu works exactly as it does on
Linux: same raw-mode terminal, `python3` from the Xcode command line tools or
Homebrew.

Building them is in [`packaging/README.md`](packaging/README.md); what each
variant needs is in [`packaging/variants.json`](packaging/variants.json) and in
the `BACKEND.md` inside the package.

From a checkout, without packaging:

```sh
./stratamoe.py                 # the menu
./stratamoe.py --list          # what it would offer, then exit
```

Either way it needs `python3` (3.9 or newer) and nothing else: the launcher, the
menu and the chat are three files, standard library only. The engine is
separate -- an engine install (`$STRATA_HOME`, default `~/strata`)
for the `rocm`/`cuda`/`sycl` backends, a Vulkan `llama-server` on `PATH` for
the `vulkan` ones.

## Uninstall

The package ships the script that undoes it:

```sh
stratamoe-uninstall            # the launcher, the docs and backend.json
stratamoe-uninstall --purge    # ... and the settings, logs and chat history
stratamoe-uninstall --models   # ... and the .gguf files
stratamoe-uninstall -n         # say what it would remove, remove nothing
```

Your models are the expensive part, so they are not deleted by default: they
are moved to `~/models`, which the launcher reads too, so reinstalling finds
them again -- including the ones in a system-wide install's
`~/.local/share/stratamoe/models` when `--purge` removes that folder. A `.deb`
is dpkg's, so the honest command there is
`sudo apt remove stratamoe-nvidia-cuda` -- and `stratamoe-uninstall -y` run as
root does exactly that, rescuing any `.gguf` you had put in `/usr/lib` first.
On Windows, `powershell -ExecutionPolicy Bypass -File uninstall.ps1` takes the
folder off `PATH` and removes it, with `-Models` and `-Purge` as above.

The engine install is a separate product with its own installer, and is never
touched by any of this.

## The menu

`⏎` on a model opens its settings; `x` opens the engine screen; `h` lists the
harnesses; `p` prints the whole argv a start would use; `d` is the doctor (what
is installed, which tokenizer, what is answering on the port, the last log
lines); `a` asks one question and quits; `esc` goes back.

**Settings** -- context, reply ceiling, temperature, threads, port, session
(`pi`, `chat`, `files`, `serve`, `harness`), the harness it hands over to, the
`files` sandbox (`work dir`, `max steps`, `approvals`), and the server's own
switches (`idle unload`, `lazy load`, `api monitor`, `strict model`, `offline`).

**Engine screen** (`x`) -- the knobs the engine's tuning lives in: the KV
format, whole-window KV, the speculative `window` and its `lookup`, `expert
swaps`, the VRAM reserve, RAM for the experts outside VRAM, the prompt batch and
the prompt cache. Every row is a real flag of `strata-poly` or of
`serve/server.py`.

Any row can be set from a script:

```sh
stratamoe --set idle=900 --set kv=q4_0 --dry-run
stratamoe --model Q2_K_XL --port 8081 --set lazy=true --session serve
```

## The context window

`context` is not a fixed ladder that stops at 64k. The menu reads
`<arch>.context_length` from the model's own GGUF header and offers every rung
up to it -- 8k, 16k, 32k, 64k, 128k, 256k, 512k, and the ceiling itself (1M for
the Qwen4 files here). The row's note shows what that window costs in KV cache
at the format the engine screen has selected, so a window the card cannot hold
is visible before the load rather than after it:

```
  ▸ context      262144 tokens     up to 1048576: this model's own ceiling · KV ~5.4 GB here
```

`s kv cache` (`q8_0`, `fp16`, `q4_0`) and `kv whole` are what make a large
window affordable: q4_0 is roughly a quarter of the fp16 cache, and *grows with
the chat* only reserves what the conversation has reached.

## Where the models come from

Every `terminal/strata-*.json` the engine's setup wrote, plus every GGUF in the
install's own `models/` folder -- the one beside `stratamoe.py`, so
`/usr/local/lib/stratamoe/models` after `install.sh`, and
`lib\stratamoe\models` in the Windows zip (plus `$STRATAMOE_MODELS`,
`:`-separated, for a folder somewhere else), a split set counted once, biggest
first. That folder is the whole setup: drop a `.gguf` in, run `stratamoe`, pick
it. `models/` is created at startup if it is missing, and `stratamoe --list`
prints the folder it read.

A `.deb` is the one case where that folder cannot be yours: `/usr/lib/stratamoe`
belongs to root, so the launcher uses `~/.local/share/stratamoe/models` there
instead -- created on the first run, with the same `PUT-MODELS-HERE.txt` in it --
and still reads a `.gguf` left in `/usr/lib/stratamoe/models` or `~/models`.

A GGUF in `models/` has no config of its own, so one is built for it from an
installed model: the same engine, library dirs and backend, and the flags this
card was measured with (the KV format, `--kv-whole`). The expert profile is left
out on purpose -- it is a list of which experts *that* quant used -- and the
tokenizer is lent from the installed model, which is right for another quant of
the same weights and wrong for another family; the card says which of the two
happened. With the `vulkan` backend none of that is needed: llama.cpp reads the
file's own vocabulary and easymoe plans the placement.

## Backends

`--backend hip|cuda|sycl|vulkan|auto` (or `$STRATAMOE_BACKEND`) picks the engine;
a package's `backend.json` supplies the default, and `auto` takes whatever the
model's engine config was built for. The `hip`, `cuda` and `sycl` backends
start `serve/server.py` with the engine's environment (`env-amd.sh`, the
`render` group for `/dev/kfd`, `STRATA_HOME`). The `vulkan` backend runs
`easymoe serve` on the same port instead, which plans `-ngl`, the experts left
in RAM and DirectIO, and keeps llama-server up: the sessions, `--attach` and the
OpenAI endpoint are identical.

## Harnesses

`session harness` starts the engine and hands the terminal to an agent, with
the endpoint in its environment or its config — the agent's own tool loop,
permissions and UI are untouched. `h` in the menu lists them, `⏎` starts the
engine with the one you picked, and `stratamoe --harnesses` prints the same
list, grouped by what a start can actually do with each:

| kind | what it means | which ones |
|---|---|---|
| `cli` | started against this endpoint | claude, codex, opencode, pi, hermes, omp, aider, qwen, goose, openhands, custom |
| `manual` | set the endpoint in its own settings | gemini, dsh, cursor, cline, zed, t3code, orca, openclaw, amp |
| `sdk` | a library: the snippet is the harness | claude-sdk, openai-agents, google-adk, ms-agent, pydantic-ai, langgraph, deepagents, crewai, mastra, smolagents, vercel-ai, agentcore, omnigent |

```sh
stratamoe --harnesses                         # who is installed, and how each connects
stratamoe --session harness --harness qwen    # start the engine, hand over
stratamoe --set harness=aider --session harness
```

For a `cli` one the endpoint arrives as the variables that tool documents
(`$OPENAI_BASE_URL`+`$OPENAI_MODEL` for Qwen Code, `--openai-api-base` for
Aider, `$ANTHROPIC_BASE_URL` for Claude Code, `$LLM_BASE_URL` for OpenHands,
`$OPENAI_HOST` for Goose) or as one provider block written into its config
(OpenCode, Codex, Pi, Oh My Pi, Hermes). Configs are backed up before the first
change and the file is left alone once the entry is there.

A `manual` or `sdk` harness cannot be launched from a terminal menu, so
`stratamoe --session harness --harness openai-agents` prints the endpoint and a
runnable snippet instead of pretending. Gemini CLI is the one that cannot work
at all: it only speaks the Gemini API, so it needs a Gemini-format proxy in
front of this server.

Expect less than you would get from a frontier model: a 20 GB model at 20 tok/s
is a poor driver for an agent that reads ten files before its first edit. It is
free and local, and the placement underneath is the one the chat uses.

## Measured here

AMD Radeon RX 5500 8 GB, Ryzen 5 3600, 15.5 GB RAM, NVMe, same Qwen4-35B-A3B
family, greedy, 96-128 token replies (the noise floor on this box is ±2 tok/s):

| weights | engine | decode |
|---|---|---|
| UD-IQ2_XS, 22.8 GiB | strata engine (HIP) | **36.7 tok/s** |
| UD-IQ2_XS, 22.8 GiB | llama.cpp, hot cache 800-2048 MiB | 3.2 - 3.8 tok/s |
| UD-IQ1_S, 19.8 GiB | llama.cpp, hot cache 899 MiB, no DirectIO | 4.7 tok/s |

That difference is the reason `stratamoe` exists: the strata engine streams
the experts itself instead of leaving that to mmap, and the launcher keeps every
one of its flags instead of re-planning them.

## What it will not do

- Compile or install the engine. The engine's own `setup.sh` does that, and the
  package's backend has to match it.
- Fit a window the card cannot hold. The KV size in the `context` note is an
  estimate from the header; `kv whole` off and a smaller KV format are the two
  ways to make a big window fit.
- Hide a quant's damage. At ~1.7 bits a 35B model still routes and reasons, but
  its prose degrades visibly.
- Keep the model inside a directory in the `files` session: `run` is a real
  shell. The file tools are sandboxed, commands you approve are not.

## Licence

Not chosen yet. Until one is added, the default applies: all rights reserved.
Open an issue if you want this settled before you build on it.
