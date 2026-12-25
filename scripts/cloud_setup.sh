#!/usr/bin/env bash
# One-command bootstrap for RunPod / Vast / Modal A100 80GB or L40S 48GB GPU hosts.
# Installs Python 3.12 via uv, CUDA PyTorch (native BF16), and cloud HF extras.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
CONFIG_PATH="${REPO_ROOT}/configs/cloud_sweep_day1_7.yaml"
TORCH_CUDA_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu126}"
SKIP_INSTALL=false
CHECK_ONLY=false
CHECK_HF=false
REQUIRE_GPU=false

usage() {
  cat <<'EOF'
Usage: bash scripts/cloud_setup.sh [--skip-install] [--check-only] [--check-hf] [--require-gpu]

  --skip-install  Use the existing project .venv; run verification without installing.
  --check-only    Inspect GPU/HF prerequisites and exit without installs, tests, or smoke runs.
  --check-hf      Non-fatally verify gated-model access when HF_TOKEN is set.
  --require-gpu   Fail if no native-BF16 CUDA GPU (>= 45,000 MiB) is visible.

Environment:
  TORCH_CUDA_INDEX  PyTorch wheel index (default: https://download.pytorch.org/whl/cu126).
  HF_TOKEN          Hugging Face token used only for the optional --check-hf preflight.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-install)
      SKIP_INSTALL=true
      shift
      ;;
    --check-only)
      CHECK_ONLY=true
      shift
      ;;
    --check-hf)
      CHECK_HF=true
      shift
      ;;
    --require-gpu)
      REQUIRE_GPU=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cd "${REPO_ROOT}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "ERROR: Sweep config not found: ${CONFIG_PATH}" >&2
  exit 1
fi

PYTHON_BIN=""
select_python() {
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    PYTHON_BIN=""
  fi
}
select_python

VISIBLE_VRAM_MIB=0
NATIVE_BF16=unknown
GPU_FOUND=false

detect_visible_gpu() {
  VISIBLE_VRAM_MIB=0
  NATIVE_BF16=unknown
  GPU_FOUND=false

  # Prefer PyTorch's CUDA-visible device 0 (respects CUDA_VISIBLE_DEVICES and checks
  # native BF16 with emulation disabled when supported).
  if [[ -n "${PYTHON_BIN}" ]]; then
    local py_gpu=""
    if py_gpu="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null
try:
    import torch
except Exception:
    raise SystemExit(1)

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit(2)

props = torch.cuda.get_device_properties(0)
vram_mib = int(props.total_memory // (1024 * 1024))
try:
    bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16 = bool(torch.cuda.is_bf16_supported())
print(f"{props.name}\t{vram_mib}\t{'true' if bf16 else 'false'}")
PY
    )"; then
      local gpu_name gpu_mib gpu_bf16
      IFS=$'\t' read -r gpu_name gpu_mib gpu_bf16 <<< "${py_gpu}"
      if [[ "${gpu_mib}" =~ ^[0-9]+$ ]]; then
        GPU_FOUND=true
        VISIBLE_VRAM_MIB="${gpu_mib}"
        NATIVE_BF16="${gpu_bf16}"
        printf 'Visible CUDA device 0: %s | VRAM: %s MiB | native_bf16: %s\n' \
          "${gpu_name}" "${VISIBLE_VRAM_MIB}" "${NATIVE_BF16}"
        return 0
      fi
    fi
  fi

  # Fallback before PyTorch/CUDA is installed: inspect nvidia-smi for the first
  # visible device (honoring CUDA_VISIBLE_DEVICES when it specifies an integer index).
  if command -v nvidia-smi >/dev/null 2>&1; then
    local target_idx="0"
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
      local first_vis="${CUDA_VISIBLE_DEVICES%%,*}"
      if [[ "${first_vis}" =~ ^[0-9]+$ ]]; then
        target_idx="${first_vis}"
      fi
    fi
    local line=""
    line="$(
      nvidia-smi --id="${target_idx}" --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true
    )"
    if [[ -n "${line}" ]]; then
      local gpu_name gpu_memory gpu_driver
      IFS=',' read -r gpu_name gpu_memory gpu_driver <<< "${line}"
      gpu_memory="${gpu_memory//[[:space:]]/}"
      if [[ "${gpu_memory}" =~ ^[0-9]+$ ]]; then
        GPU_FOUND=true
        VISIBLE_VRAM_MIB="${gpu_memory}"
        printf 'GPU (nvidia-smi id=%s): %s | VRAM: %s MiB | driver:%s\n' \
          "${target_idx}" "${gpu_name}" "${VISIBLE_VRAM_MIB}" "${gpu_driver}"
      fi
    fi
  fi
}

recommend_tier() {
  # Align thresholds with configs/cloud_sweep_day1_7.yaml:
  # - Core Track A + Track B (12B-14B BF16): 48 GB class (>= 45,000 MiB)
  # - Frontier scale-up (27B-30B BF16): 80 GB class (>= 78,000 MiB)
  if (( VISIBLE_VRAM_MIB >= 78000 )); then
    echo "Recommended tier: --tier all (80GB A100/H100 class; includes a100_80gb_frontier)."
    echo "Launch: bash scripts/run_cloud_burst.sh --tier all --rollouts-dir data/rollouts"
  elif (( VISIBLE_VRAM_MIB >= 45000 )); then
    echo "Recommended tier: --tier core_2026 (48GB L40S/A6000 class)."
    echo "Launch: bash scripts/run_cloud_burst.sh --tier core_2026 --rollouts-dir data/rollouts"
  else
    echo "WARNING: BF16 12B-14B models require a 48GB+ GPU (>= 45,000 MiB); visible VRAM is ${VISIBLE_VRAM_MIB} MiB." >&2
    echo "WARNING: Do NOT run quantized 4-bit Procrustes; use an L40S 48GB or A100 80GB host." >&2
  fi
}

echo "[1/5] Checking visible GPU, VRAM tier, and native BF16..."
detect_visible_gpu
if [[ "${GPU_FOUND}" == false ]]; then
  echo "WARNING: No usable CUDA GPU detected; CPU mock/dry-run checks are allowed, live BF16 runs are not." >&2
fi
recommend_tier
printf 'PyTorch CUDA index: %s\n' "${TORCH_CUDA_INDEX}"

list_gated_repos() {
  [[ -n "${PYTHON_BIN}" ]] || return 1
  "${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
from pathlib import Path
import sys

# Deliberately use only the stdlib so this preflight also works before installation.
current_id = None
seen = set()
for raw_line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    stripped = raw_line.strip()
    if stripped.startswith("- id: "):
        current_id = stripped.removeprefix("- id: ").strip().strip("'\"")
    elif stripped == "gated: true" and current_id and current_id not in seen:
        seen.add(current_id)
        print(current_id)
PY
}

hf_preflight() {
  # Use ${HF_TOKEN:+set} rather than ${HF_TOKEN:-} so `bash -x` never expands the secret token.
  local hf_token_present="${HF_TOKEN:+set}"
  if [[ "${CHECK_HF}" == false && -z "${hf_token_present}" ]]; then
    return 0
  fi

  local repos=()
  if ! mapfile -t repos < <(list_gated_repos); then
    echo "WARNING: Could not enumerate gated repos; Python 3 is required for HF preflight." >&2
    return 0
  fi
  if (( ${#repos[@]} == 0 )); then
    echo "WARNING: No gated repos were read from ${CONFIG_PATH}." >&2
    return 0
  fi

  echo "Gated repositories from configs/cloud_sweep_day1_7.yaml:"
  printf '  - %s\n' "${repos[@]}"

  if [[ "${CHECK_HF}" == false ]]; then
    echo "HF_TOKEN is set; run with --check-hf for a non-fatal gated-access preflight."
    return 0
  fi
  if [[ -z "${hf_token_present}" ]]; then
    echo "WARNING: --check-hf requested but HF_TOKEN is unset; accept licenses and set HF_TOKEN first." >&2
    return 0
  fi
  if [[ -z "${PYTHON_BIN}" ]]; then
    echo "WARNING: Python 3 unavailable; skipping non-fatal HF access preflight." >&2
    return 0
  fi

  echo "Checking gated-model authorization (network/access failures are non-fatal)..."
  if ! "${PYTHON_BIN}" - "${repos[@]}" <<'PY'
import os
import sys
import urllib.request

try:
    from huggingface_hub import HfApi, hf_hub_url
except ImportError:
    print("WARNING: huggingface-hub is not installed; skipping access queries.", file=sys.stderr)
    raise SystemExit(0)

token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
failures = []
for repo in sys.argv[1:]:
    try:
        if hasattr(api, "auth_check"):
            # auth_check verifies gated license authorization rather than public repo metadata.
            api.auth_check(repo, token=token)
        else:
            url = hf_hub_url(repo_id=repo, filename="config.json")
            req = urllib.request.Request(
                url,
                method="HEAD",
                headers={"Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}")
    except Exception as exc:
        failures.append(repo)
        print(f"ACCESS NOT CONFIRMED: {repo} ({type(exc).__name__})", file=sys.stderr)
    else:
        print(f"ACCESS OK: {repo}")
raise SystemExit(1 if failures else 0)
PY
  then
    echo "WARNING: Some gated repos need license acceptance or token access; setup will continue." >&2
  fi
}

check_transformers_classes() {
  "${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
from pathlib import Path
import sys
import yaml

try:
    import transformers
except ImportError:
    print("INFO: transformers not installed in this CPU-only .venv; skipping model-class check.")
    raise SystemExit(0)

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")) or {}
classes = []
for group in ("trusted", "untrusted"):
    for entry in cfg.get("models", {}).get(group, []):
        cls_name = entry.get("transformers_class")
        if cls_name and cls_name not in classes:
            classes.append(str(cls_name))

missing = [c for c in classes if not hasattr(transformers, c)]
print(f"transformers {transformers.__version__}: checked {len(classes)} configured model classes.")
if missing:
    print(
        f"ERROR: Installed transformers ({transformers.__version__}) lacks configured classes: "
        f"{missing}. Upgrade to transformers>=5.15.0.",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY
}

if [[ "${CHECK_ONLY}" == true ]]; then
  if [[ -n "${PYTHON_BIN}" ]]; then
    "${PYTHON_BIN}" --version
  else
    echo "Python 3 not found; normal setup will install Python 3.12 through uv."
  fi
  hf_preflight
  if [[ "${REQUIRE_GPU}" == true ]]; then
    if [[ "${GPU_FOUND}" != true || "${NATIVE_BF16}" == "false" || VISIBLE_VRAM_MIB -lt 45000 ]]; then
      echo "ERROR: --require-gpu failed: need visible native-BF16 CUDA GPU with >= 45,000 MiB VRAM." >&2
      exit 1
    fi
  fi
  echo "Check-only complete: no packages installed, no tests run, and no model weights downloaded."
  exit 0
fi

if [[ "${SKIP_INSTALL}" == true ]]; then
  echo "[2/5] Skipping installation; using the existing project .venv..."
  if [[ ! -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    echo "ERROR: --skip-install requires ${REPO_ROOT}/.venv/bin/python." >&2
    exit 1
  fi
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
else
  echo "[2/5] Ensuring uv is available..."
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi

  echo "[3/5] Creating project-root .venv with Python 3.12..."
  uv venv --python 3.12 .venv

  echo "[4/5] Installing CUDA PyTorch (native BF16) + plato-oversight[cloud,dev]..."
  uv pip install --python .venv/bin/python --index-url "${TORCH_CUDA_INDEX}" torch
  uv pip install --python .venv/bin/python -e ".[cloud,dev]"
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
fi

echo "[5/5] Verifying BF16 capability, transformers classes, and synthetic smoke tests..."
detect_visible_gpu
"${PYTHON_BIN}" - "${REQUIRE_GPU}" <<'PY'
import sys
import torch

require_gpu = sys.argv[1] == "true"
cuda_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
bf16_ok = False
vram_mib = 0
if cuda_ok:
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
print(
    f"PyTorch: {torch.__version__} | CUDA: {cuda_ok} | "
    f"visible_vram_mib: {vram_mib} | native_bf16: {bf16_ok}"
)
if cuda_ok and not bf16_ok:
    raise SystemExit("ERROR: Visible CUDA GPU does not support native BF16!")
if require_gpu and (not cuda_ok or vram_mib < 45000):
    raise SystemExit(
        f"ERROR: --require-gpu failed: need CUDA native-BF16 GPU >= 45,000 MiB (got {vram_mib} MiB)."
    )
PY
check_transformers_classes
"${REPO_ROOT}/.venv/bin/pytest" -q
"${PYTHON_BIN}" scripts/run_sweep.py --mode synthetic --out results/cloud_smoke_check.json
"${PYTHON_BIN}" scripts/run_sweep.py --mode hf --config "${CONFIG_PATH}" --dry-run
hf_preflight

cat <<'EOF'
Cloud BF16 environment ready. Accept licenses for late-2026 gated models
(Gemma-4 / Gemma-3 / Llama-3.x / Ministral-8B), set HF_TOKEN, prepare genuine
trusted+untrusted rollouts under data/rollouts, and launch:
  bash scripts/run_cloud_burst.sh --rollouts-dir data/rollouts
Use bash scripts/run_cloud_burst.sh --help for tiers, preflight, and resume options.
EOF
