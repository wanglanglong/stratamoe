#!/bin/sh
# stratamoe-uninstall -- remove an installed stratamoe
#
#   stratamoe-uninstall             remove this install; your .gguf files are
#                                   moved to ~/models, so they survive
#   stratamoe-uninstall --models    remove them too
#   stratamoe-uninstall --purge     also remove settings, logs and chat history
#   stratamoe-uninstall -n          print what it would remove, change nothing
#   stratamoe-uninstall -y          do not ask
#
# A .deb is dpkg's, so this hands the job to apt:
#   sudo apt remove stratamoe-nvidia-cuda
# and does that itself when run as root with -y.
#
# From a checkout or an unpacked tarball, name the prefix:
#   PREFIX=$HOME/.local ./uninstall.sh
#
# Nothing else is touched: the engine install ($STRATA_HOME) is a separate
# product with its own uninstaller, and ~/.pi/agent/models.json belongs to pi.
set -eu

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
  stratamoe-uninstall --purge    also delete settings, logs and chat history
  stratamoe-uninstall -n         dry run: say what would go, remove nothing
  stratamoe-uninstall -y         do not ask before removing anything
  stratamoe-uninstall -h         this text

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

# the prefix this copy came from: <prefix>/bin/stratamoe-uninstall
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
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
		if [ "$(id -u)" -ne 0 ]; then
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

purge_state() {
	data=${XDG_DATA_HOME:-$HOME/.local/share}
	conf=${XDG_CONFIG_HOME:-$HOME/.config}
	cache=${XDG_CACHE_HOME:-$HOME/.cache}
	# a system-wide install puts the models folder under the data dir, so a
	# .gguf there is rescued before the folder goes
	if [ -d "$data/stratamoe/models" ] && [ "$models" != 1 ]; then
		for f in "$data/stratamoe/models"/*.gguf; do
			[ -e "$f" ] || continue
			if [ "$dry" = 1 ]; then
				printf 'would: mv -n %s %s/\n' "$f" "$HOME/models"
			else
				mkdir -p "$HOME/models"
				mv -n "$f" "$HOME/models/"
				say "moved $f to $HOME/models/"
			fi
		done
	fi
	# the easymoe folders are what versions before 0.3.0 wrote; cleared as well
	for d in "$data/stratamoe" "$data/easymoe" "$conf/easymoe" "$cache/easymoe"; do
		[ -e "$d" ] || continue
		say "removing $d"
		run rm -rf "$d"
	done
	say "note: the 'strata' entry this launcher wrote into ~/.pi/agent/models.json is pi's file; it is left alone"
}

if [ ! -d "$lib" ] && [ ! -e "$prefix/bin/stratamoe" ]; then
	say "nothing to remove: no stratamoe in $prefix"
	if [ "$purge" = 1 ]; then
		purge_state
	fi
	exit 0
fi

# ---------------------------------------------------------------- dpkg install
pkg=""
if command -v dpkg >/dev/null 2>&1 && [ -f "$lib/stratamoe.py" ]; then
	pkg=$(dpkg -S "$lib/stratamoe.py" 2>/dev/null |
		sed -n 's/^\(stratamoe-[a-z0-9][a-z0-9-]*\):.*/\1/p' | head -n 1) || true
fi

if [ -n "$pkg" ]; then
	say "stratamoe is installed by the $pkg package, so dpkg owns these files."
	# a .gguf dropped in /usr/lib/stratamoe/models is not dpkg's: rescue it
	# before apt deletes the whole tree
	rescue=
	if [ -d "$lib/models" ]; then
		for f in "$lib/models"/*.gguf; do
			[ -e "$f" ] || continue
			rescue=1
		done
	fi
	if [ "$rescue" = 1 ] && [ "$models" != 1 ]; then
		if [ "$dry" = 1 ]; then
			printf 'would: move %s to %s/\n' "$lib/models/*.gguf" "$HOME/models"
		else
			mkdir -p "$HOME/models"
			for f in "$lib/models"/*.gguf; do
				[ -e "$f" ] || continue
				mv -n "$f" "$HOME/models/"
			done
			say "moved the .gguf files to $HOME/models first (pass --models to delete them instead)"
		fi
	fi
	if [ "$(id -u)" -ne 0 ]; then
		if [ "$purge" = 1 ]; then
			say "then remove the settings too:  sudo $0 --purge"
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
	else
		# the package owns /usr/bin/stratamoe-uninstall, so hand over and go
		exec apt-get remove -y "$pkg"
	fi
else
	# ------------------------------------------------------------- prefix install
	if [ "$yes" != 1 ] && [ "$dry" != 1 ]; then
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
			say "stopping stratamoe: $pids"
			kill $pids 2>/dev/null || true
			sleep 1
			kill -9 $pids 2>/dev/null || true
		fi
	fi

	# the .gguf files are the expensive part, so they are kept by default and
	# parked in ~/models, which the launcher reads too
	if [ -d "$lib/models" ]; then
		for f in "$lib/models"/*.gguf; do
			[ -e "$f" ] || continue
			if [ "$models" = 1 ]; then
				if [ "$dry" = 1 ]; then
					printf 'would: rm -f %s\n' "$f"
				else
					say "deleting $f"
					rm -f "$f"
				fi
			elif [ "$dry" = 1 ]; then
				printf 'would: mkdir -p %s\n' "$HOME/models"
				printf 'would: mv -n %s %s/\n' "$f" "$HOME/models"
			else
				mkdir -p "$HOME/models"
				mv -n "$f" "$HOME/models/"
				say "moved $f to $HOME/models/"
			fi
		done
	fi

	run rm -f "$prefix/bin/stratamoe" "$prefix/bin/stratamoe-uninstall"
	run rm -rf "$lib"
	run rm -rf "$prefix/share/stratamoe" "$prefix/share/doc/stratamoe"
	if [ "$dry" = 1 ]; then
		say "(dry run: nothing was removed)"
	else
		say "removed stratamoe from $prefix"
	fi
fi

# ------------------------------------------------------------------ user state
if [ "$purge" = 1 ]; then
	purge_state
fi
