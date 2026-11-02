#!/bin/sh
# Standalone environment launcher. No path to the original repository is used.
set -eu
REVISED_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$REVISED_ROOT/.plot-cache"
for REVISED_OMP_DIR in "$REVISED_ROOT"/.venv/lib/python*/site-packages/sklearn/.dylibs; do
    if [ -f "$REVISED_OMP_DIR/libomp.dylib" ]; then
        export DYLD_LIBRARY_PATH="$REVISED_OMP_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
        break
    fi
done
exec "$REVISED_ROOT/.venv/bin/python" "$@"
