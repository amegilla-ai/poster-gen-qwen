#!/usr/bin/env bash
#
# Apply the GB10 unified-memory patch to a running ComfyUI container.
#
# Patches /opt/ComfyUI/comfy/model_management.py::get_free_memory() to use
# psutil.virtual_memory().available instead of torch.cuda.mem_get_info().
# On GB10 with a co-resident CUDA process (e.g. vLLM), cudaMemGetInfo
# under-reports free memory; ComfyUI then partial-offloads the text encoder
# and sampling takes ~2x longer. See docs/comfy-mem.md for the full story.
#
# This script is idempotent. Running it on an already-patched container
# reports "already patched" and exits 0.
#
# Usage:
#   tools/patch_comfy_container.sh                  # patch default container (comfyui-spark)
#   tools/patch_comfy_container.sh my-container     # patch a named container
#
# After patching, restart the container for the change to take effect:
#   docker restart comfyui-spark
#
# For a permanent fix, add the equivalent RUN step to the container's
# Dockerfile. See docs/comfy-mem.md for the Dockerfile snippet.

set -euo pipefail

CONTAINER="${1:-comfyui-spark}"
TARGET_FILE="/opt/ComfyUI/comfy/model_management.py"

if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    echo "error: container '${CONTAINER}' is not running." >&2
    echo "       start it first, then re-run this script." >&2
    exit 1
fi

# Detect state: unpatched | patched | missing
# Check "patched" first because the patch REPLACES the old line, so both
# markers could theoretically coexist only if multiple CUDA branches exist.
STATE=$(docker exec -i "${CONTAINER}" python3 - <<'PY'
from pathlib import Path
import sys
p = Path("/opt/ComfyUI/comfy/model_management.py")
if not p.exists():
    print("missing")
    sys.exit(0)
text = p.read_text()
old = "mem_free_cuda, _ = torch.cuda.mem_get_info(dev)"
patched_marker = "mem_free_cuda = _psutil.virtual_memory().available"
if patched_marker in text:
    print("patched")
elif old in text:
    print("unpatched")
else:
    print("unknown")
PY
)

case "${STATE}" in
    patched)
        echo "[patch] ${CONTAINER}: already patched. No action."
        exit 0
        ;;
    unpatched)
        ;;
    missing)
        echo "error: ${TARGET_FILE} not found in container '${CONTAINER}'." >&2
        echo "       is this actually a ComfyUI container?" >&2
        exit 2
        ;;
    unknown|*)
        echo "error: could not determine patch state of ${TARGET_FILE}." >&2
        echo "       expected pattern not found; file may have been modified." >&2
        exit 3
        ;;
esac

echo "[patch] ${CONTAINER}: applying memory-reporting patch..."
docker exec -i "${CONTAINER}" python3 - <<'PY'
from pathlib import Path
p = Path("/opt/ComfyUI/comfy/model_management.py")
text = p.read_text()
old = "mem_free_cuda, _ = torch.cuda.mem_get_info(dev)"
new = "import psutil as _psutil; mem_free_cuda = _psutil.virtual_memory().available"
if old not in text:
    raise SystemExit("pattern not found; already patched or file changed upstream")
p.write_text(text.replace(old, new, 1))
print("  wrote patched file")
PY

echo "[patch] done. Restart the container to activate the patch:"
echo "        docker restart ${CONTAINER}"
