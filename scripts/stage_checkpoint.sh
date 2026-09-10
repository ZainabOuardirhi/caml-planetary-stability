#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$ROOT/../ckpts_bench/Megno-Lyapunov_TransformerAttn_best.pt"
DEST="$ROOT/checkpoints/Megno-Lyapunov_TransformerAttn_best.pt"

if [[ ! -f "$SOURCE" ]]; then
    echo "Checkpoint not found:"
    echo "$SOURCE"
    exit 1
fi

cp "$SOURCE" "$DEST"

echo "Checkpoint staged:"
ls -lh "$DEST"

size_bytes=$(stat -c%s "$DEST")
limit=$((100 * 1024 * 1024))

if (( size_bytes >= limit )); then
    echo
    echo "The checkpoint is at or above 100 MB."
    echo "Use Git LFS or a release asset instead of a normal Git push."
else
    echo
    echo "The checkpoint is below 100 MB."
    echo "Run 'git status' and review it before committing."
fi
