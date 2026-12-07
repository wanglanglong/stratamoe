#!/bin/sh
# stratamoe-uninstall -- remove an installed stratamoe
#
#   stratamoe-uninstall             remove this install; your .gguf files are
#                                   moved to ~/models, so they survive
#   stratamoe-uninstall --models    delete them instead
#   stratamoe-uninstall --purge     also remove settings, logs, chat history and
#                                   the 'strata' entry in pi's models.json
#   stratamoe-uninstall -n          print what it would remove, change nothing
#   stratamoe-uninstall -y          do not ask
#
# An install under /usr/local is root's, so its last two files cannot be
# removed as yourself: this asks sudo for exactly those paths, and prints the
# command instead when sudo has no terminal to ask on. Everything you own is
# removed either way, so a refusal of sudo leaves no half-install.
#
# A .deb is dpkg's, so that job is apt's:
#   sudo apt remove stratamoe-nvidia-cuda
# and this runs it when run as root with -y.
#
# From a checkout or an unpacked tarball, name the prefix:
#   PREFIX=$HOME/.local ./uninstall.sh
#
# Nothing else is touched: the engine install ($STRATA_HOME) is a separate
# product with its own uninstaller.
set -u

yes=0
purge=0
models=0
dry=0

usage() {
	cat <<'USAGE'
stratamoe-uninstall: remove an installed stratamoe

  stratamoe-uninstall            remove the launcher, docs and backend file
                                 (any .gguf files are moved to ~/models first)
  stratamoe-uninstall --models   delete those .gguf files as well
  stratamoe-uninstall --purge    also delete settings, logs and chat history,
                                 and drop the 'strata' entry from pi's models.json
  stratamoe-uninstall -n         dry run: say what would go, remove nothing
  stratamoe-uninstall -y         do not ask before removing anything
  stratamoe-uninstall -h         this text

An install in /usr/local belongs to root: this removes what you own, then asks
sudo for the rest (or prints the command when sudo cannot ask).

A .deb is removed with apt instead, because dpkg owns its files:
  sudo apt remove stratamoe-nvidia-cuda

Settings, logs and history live in $XDG_DATA_HOME/stratamoe (default
~/.local/share), and they are only removed when you pass --purge. A
system-wide install keeps its models folder in
$XDG_DATA_HOME/stratamoe/models, so --purge moves those .gguf files to
~/models first unless you also pass --models.
USAGE
}

while [ $# -gt 0 ]; do
	case $1 in
	-y | --yes) yes=1 ;;
	--purge) purge=1 ;;
	--models) models=1 ;;
	-n | --dry-run) dry=1 ;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		echo "stratamoe-uninstall: unknown option: $1" >&2
		usage >&2
		exit 2
		;;
	esac
	shift
done

say() { printf '%s\n' "$*"; }
warn() { printf 'stratamoe-uninstall: %s\n' "$*" >&2; }

# run a command, or only say it under -n
run() {
	if [ "$dry" = 1 ]; then
		printf 'would: %s\n' "$*"
	else
		"$@"
	fi
}

# ---------------------------------------------------------------- whose files
# Under sudo this runs as root but must still touch the files of whoever asked:
# root's ~/models is not where a rescued .gguf belongs, and root's XDG dirs are
# not where the settings are.
me_uid=$(id -u)
if [ "$me_uid" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "${SUDO_USER}" != root ]; then
	owner=$SUDO_USER
	owner_home=$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6)
	[ -n "$owner_home" ] || owner_home=$(eval echo "~$SUDO_USER" 2>/dev/null)
	[ -n "$owner_home" ] || owner_home=$HOME
	data_root=$owner_home/.local/share
	conf_root=$owner_home/.config
	cache_root=$owner_home/.cache
else
	owner=${USER:-$(id -un)}
	owner_home=$HOME
	data_root=${XDG_DATA_HOME:-$owner_home/.local/share}
	conf_root=${XDG_CONFIG_HOME:-$owner_home/.config}
	cache_root=${XDG_CACHE_HOME:-$owner_home/.cache}
fi
state=$data_root/stratamoe
user_models=$state/models
rescue_dir=$owner_home/models
pi_config=$owner_home/.pi/agent/models.json

# ------------------------------------------------------------------- leftovers
# rm says "Permission denied" for root's files, which is not an error worth
# aborting on: it is a list to hand to sudo once everything else is done.
leftovers=

add_leftover() { leftovers="${leftovers}${leftovers:+
}$1"; }

each_leftover() { printf '%s\n' "$leftovers"; }
show_leftovers() { each_leftover | while IFS= read -r p; do printf '  %s\n' "$p"; done; }
manual_leftovers() { each_leftover | while IFS= read -r p; do printf "  sudo rm -rf '%s'\n" "$p"; done; }

drop_file() {
	[ -e "$1" ] || return 0
	if [ "$dry" = 1 ]; then
		printf 'would: rm -f %s\n' "$1"
		return 0
	fi
	rm -f -- "$1" 2>/dev/null && return 0
	add_leftover "$1"
}

drop_tree() {
	[ -e "$1" ] || return 0
	if [ "$dry" = 1 ]; then
		printf 'would: rm -rf %s\n' "$1"
		return 0
	fi
	rm -rf -- "$1" 2>/dev/null && return 0
	add_leftover "$1"
}

# A .gguf is the expensive part: it is only ever deleted with --models, and a
# move that fails stops the tree it lives in from being removed under it.
model_move_failed=0

keep_models() {		# rescue_dir for a prefix install, $1 = a folder of .gguf
	[ -d "$1" ] || return 0
	for f in "$1"/*.gguf; do
		[ -e "$f" ] || continue
		if [ "$models" = 1 ]; then
			if [ "$dry" = 1 ]; then
				printf 'would: rm -f %s\n' "$f"
			else
				say "deleting $f"
				rm -f -- "$f" || model_move_failed=1
			fi
			continue
		fi
		if [ "$dry" = 1 ]; then
			printf 'would: mkdir -p %s\n' "$rescue_dir"
			printf 'would: mv -n %s %s/\n' "$f" "$rescue_dir"
			continue
		fi
		mkdir -p -- "$rescue_dir" || { warn "cannot make $rescue_dir"; model_move_failed=1; continue; }
		if mv -n -- "$f" "$rescue_dir/" 2>/dev/null; then
			say "moved $f to $rescue_dir/"
		else
			warn "could not move $f out of the way; leaving the install alone"
			model_move_failed=1
		fi
	done
}

# ---------------------------------------------------------------- user state
# pi's models.json is pi's, but the 'strata' entry in it points at this install:
# after a --purge it would be a provider with nothing behind it, so it goes.
prune_pi() {
	[ -f "$pi_config" ] || return 0
	if [ "$dry" = 1 ]; then
		printf 'would: drop the "strata" provider from %s\n' "$pi_config"
		return 0
	fi
	if ! command -v python3 >/dev/null 2>&1; then
		warn "python3 is not here: $pi_config still names the 'strata' provider"
		return 0
	fi
	python3 - "$pi_config" <<'PY' || warn "left $1 alone: its JSON could not be read"
import json
import sys
import pathlib

path = pathlib.Path(sys.argv[1])
try:
    data = json.loads(path.read_text() or "{}")
except ValueError:
    raise SystemExit(1)
providers = data.get("providers") if isinstance(data, dict) else None
if isinstance(providers, dict) and "strata" in providers:
    backup = path.with_name(path.name + ".stratamoe-uninstall.bak")
    if not backup.exists():
        backup.write_text(path.read_text())
    del providers["strata"]
    path.write_text(json.dumps(data, indent=2) + "\n")
    print("dropped the 'strata' provider from %s" % path)
PY
}

purge_state() {
	# a system-wide install puts the models folder under the data dir, so a
	# .gguf there is rescued before the folder goes
	keep_models "$user_models"
	# the easymoe folders are what versions before 0.3.0 wrote; cleared as well
	for d in "$state" "$data_root/easymoe" "$conf_root/easymoe" "$cache_root/easymoe" "$cache_root/stratamoe"; do
		[ -e "$d" ] || continue
		if [ "$models" != 1 ] && [ -d "$d/models" ]; then
			keep_models "$d/models"
		fi
		say "removing $d"
		run rm -rf -- "$d"
	done
	prune_pi
}

# ------------------------------------------------------------- where it lives
here=$(cd -- "$(dirname -- "$0")" && pwd -P) || exit 1
prefix=${PREFIX:-${STRATAMOE_PREFIX:-}}
if [ -z "$prefix" ]; then
	if [ "$(basename -- "$here")" = "bin" ] && [ -d "$(dirname -- "$here")/lib/stratamoe" ]; then
		prefix=$(dirname -- "$here")
	elif [ -d "$here/usr/lib/stratamoe" ] || [ -d "$here/lib/stratamoe" ]; then
		warn "this is the copy that ships in the package; nothing is installed from here."
		warn "run the one install.sh put in place, or name a prefix:"
		warn "    PREFIX=\$HOME/.local ./uninstall.sh"
		exit 1
	else
		# run from a checkout: nothing lives here, but the .deb that does may
		pkg=$(dpkg -l 'stratamoe-*' 2>/dev/null | awk '$1 == "ii" { print $2; exit }') || true
		if [ -z "$pkg" ]; then
			warn "cannot tell where stratamoe is installed."
			warn "name the prefix: PREFIX=\$HOME/.local ./uninstall.sh"
			exit 1
		fi
		say "stratamoe is installed by the $pkg package, so dpkg owns these files."
		if [ "$me_uid" -ne 0 ]; then
			if [ "$purge" = 1 ]; then
				purge_state
			fi
			say ""
			say "    sudo apt remove $pkg"
			say ""
			exit 1
		fi
		if [ "$yes" != 1 ]; then
			say "as root this would run: apt-get remove -y $pkg"
			say "rerun with -y to do it"
			exit 1
		fi
		if [ "$purge" = 1 ]; then
			purge_state
			purge=0
		fi
		if [ "$dry" = 1 ]; then
			run apt-get remove -y "$pkg"
			exit 0
		fi
		exec apt-get remove -y "$pkg"
	fi
fi
if ! prefix=$(cd -- "$prefix" && pwd -P); then
	warn "no such prefix: $prefix"
	exit 1
fi
lib=$prefix/lib/stratamoe

if [ ! -d "$lib" ] && [ ! -e "$prefix/bin/stratamoe" ]; then
	say "nothing to remove: no stratamoe in $prefix"
	if [ "$purge" = 1 ]; then
		purge_state
	fi
	exit 0
fi

# ------------------------------------------------------------------ dpkg install
pkg=""
if command -v dpkg >/dev/null 2>&1 && [ -f "$lib/stratamoe.py" ]; then
	pkg=$(dpkg -S "$lib/stratamoe.py" 2>/dev/null |
		sed -n 's/^\(stratamoe-[a-z0-9][a-z0-9-]*\):.*/\1/p' | head -n 1) || true
fi

if [ -n "$pkg" ]; then
	say "stratamoe is installed by the $pkg package, so dpkg owns these files."
	# a .gguf dropped in /usr/lib/stratamoe/models is not dpkg's: rescue it
	# before apt deletes the whole tree
	keep_models "$lib/models"
	if [ "$model_move_failed" = 1 ]; then
		warn "a .gguf could not be moved, so $pkg was not removed."
		exit 1
	fi
	if [ "$me_uid" -ne 0 ]; then
		if [ "$purge" = 1 ]; then
			purge_state
		fi
		say ""
		say "    sudo apt remove $pkg"
		say ""
		say "(or run this again as root with -y, and it runs that for you)"
		exit 1
	fi
	if [ "$yes" != 1 ]; then
		say "as root this would run: apt-get remove -y $pkg"
		say "rerun with -y to do it"
		exit 1
	fi
	if [ "$purge" = 1 ]; then
		purge_state
		purge=0
	fi
	if [ "$dry" = 1 ]; then
		run apt-get remove -y "$pkg"
		exit 0
	fi
	# the package owns /usr/bin/stratamoe-uninstall, so hand over and go
	exec apt-get remove -y "$pkg"
fi

# ------------------------------------------------------------- prefix install
if [ "$yes" != 1 ] && [ "$dry" != 1 ]; then
	if [ ! -t 0 ]; then
		warn "no terminal to ask on: rerun with -y to remove it without asking."
		exit 1
	fi
	say "this removes stratamoe from $prefix:"
	say "  $prefix/bin/stratamoe  $prefix/bin/stratamoe-uninstall"
	say "  $prefix/lib/stratamoe  $prefix/share/stratamoe  $prefix/share/doc/stratamoe"
	[ "$purge" = 1 ] && say "  and your settings, logs and chat history (--purge)"
	printf 'continue? [y/N] '
	answer=""
	read -r answer || answer=""
	case $answer in
	y | Y | yes | YES) ;;
	*)
		say "nothing removed"
		exit 0
		;;
	esac
fi

# stop a launcher that is running from this prefix; the engine it started
# is a separate install and is left alone
if [ "$dry" != 1 ] && command -v pgrep >/dev/null 2>&1; then
	pids=$(pgrep -f "$lib/stratamoe.py" 2>/dev/null || true)
	if [ -n "$pids" ]; then
		say "stopping stratamoe: $(printf '%s' "$pids" | tr '\n' ' ')"
		kill $pids 2>/dev/null || true
		sleep 1
		kill -9 $pids 2>/dev/null || true
	fi
fi

# the .gguf files are the expensive part, so they are kept by default and
# parked in ~/models, which the launcher reads too
keep_models "$lib/models"
if [ "$model_move_failed" = 1 ]; then
	warn "a .gguf could not be moved, so $lib was left as it is."
	warn "move it out of $lib/models yourself, then run this again."
	exit 1
fi

drop_file "$prefix/bin/stratamoe"
drop_file "$prefix/bin/stratamoe-uninstall"
drop_tree "$lib"
drop_tree "$prefix/share/stratamoe"
drop_tree "$prefix/share/doc/stratamoe"

# ------------------------------------------------------------------ user state
if [ "$purge" = 1 ]; then
	purge_state
elif [ "$models" = 1 ]; then
	# --models means these files go, wherever this install kept them: a
	# system-wide install reads its folder from the data dir
	keep_models "$user_models"
fi

# ------------------------------------------------------------------- the rest
if [ -z "$leftovers" ]; then
	if [ "$dry" = 1 ]; then
		say "(dry run: nothing was removed)"
	else
		say "removed stratamoe from $prefix"
	fi
	exit 0
fi

if [ "$dry" = 1 ]; then
	say "(dry run: nothing was removed)"
	exit 0
fi

if [ "$me_uid" -eq 0 ]; then
	warn "even as root these could not be removed:"
	show_leftovers >&2
	exit 1
fi

# root's files, and root's alone: ask sudo for them. One path per command, so a
# space in a path cannot turn into two arguments; if sudo has no terminal to ask
# its password on, the command is printed instead of failing half-way.
say ""
say "these belong to root, so removing them needs sudo:"
show_leftovers
escalated=1
if command -v sudo >/dev/null 2>&1; then
	old_ifs=$IFS
	IFS='
'
	for p in $leftovers; do
		sudo rm -rf -- "$p" || escalated=0
	done
	IFS=$old_ifs
fi
if [ "$escalated" = 1 ] && command -v sudo >/dev/null 2>&1; then
	say "removed the rest with sudo: stratamoe is gone from $prefix"
	exit 0
fi

warn "sudo could not remove these here, so they are still there:"
warn "remove them with:"
manual_leftovers >&2
warn "the engine install (${STRATA_HOME:-~/strata}) was not touched."
exit 1
