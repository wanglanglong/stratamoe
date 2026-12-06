#!/bin/sh
# Copy the launcher -- and the menu and chat it is built on -- from the dev
# tree into this repo, so the published copy never drifts from the working one.
#
#     tools/sync.sh                 # from $HOME/moe-edge
#     tools/sync.sh ~/somewhere     # from another checkout
set -e
dev=${1:-$HOME/moe-edge}
cd "$(dirname "$0")/.."
for name in stratamoe.py stratamoe_ui.py stratamoe_core.py; do
    if [ ! -f "$dev/$name" ]; then
        echo "no $name in $dev" >&2
        exit 1
    fi
    cp "$dev/$name" "./$name"
done
echo "synced $dev -> $(pwd)"
