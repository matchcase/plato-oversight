#!/usr/bin/env bash
# Resumable four-stage Day 1-7 BF16 cloud burst orchestration with per-stage
# SHA-256 input fingerprinting, atomic completion markers, and fail-closed
# live GPU / rollout provenance preflight checks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"

CONFIG="configs/cloud_sweep_day1_7.yaml"
OUT_DIR="results/cloud_burst"
DATA_DIR="data/cloud_benchmarks"
REQUESTED_TIER="auto"
ROLLOUTS_DIR=""
ALLOW_TEMPLATE_SCAFFOLD=false
MOCK_PILOT=false
DRY_RUN=false
FORCE=false
MAX_PAIRS=""
BLACKBOX_BACKEND="hf"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_cloud_burst.sh [OPTIONS]

Resumable stages: preflight -> pilot -> tier gate -> benchmark preparation -> sweep + summary.

  --config PATH                 Sweep YAML (default: configs/cloud_sweep_day1_7.yaml)
  --out-dir PATH                Reports and pilot outputs (default: results/cloud_burst)
  --data-dir PATH               Prepared JSONL bundle (default: data/cloud_benchmarks)
  --tier TIER                   auto|core_2026|benchmark_parity_anchor|
                                a100_80gb_frontier|all (default: auto)
  --rollouts-dir PATH           Genuine rollout directory (trusted/neutral + untrusted rows)
  --allow-template-scaffold     Explicitly permit template scaffolds (off by default)
  --mock-pilot                  CPU-only pilot fixtures + preparation + sweep dry-run
  --dry-run                     Print resolved commands without executing any stage
  --force                       Re-run stages even when fingerprint-matched markers exist
  --max-pairs N                 Optional run_sweep.py pair cap (positive integer)
  --blackbox-backend BACKEND    hf|heuristic (default: hf)
  -h, --help                    Show this help

Live mode fails closed BEFORE Stage 1 unless:
  1. A native-BF16 CUDA GPU with sufficient VRAM is visible (>=45,000 MiB core, >=78,000 MiB frontier).
  2. --rollouts-dir supplies genuine labeled rollouts passing zero-U-label provenance partitioning
     (unless --allow-template-scaffold is explicitly passed for non-reportable smoke runs).
EOF
}

require_value() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "ERROR: $1 requires a value." >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      require_value "$@"
      CONFIG="$2"
      shift 2
      ;;
    --out-dir)
      require_value "$@"
      OUT_DIR="$2"
      shift 2
      ;;
    --data-dir)
      require_value "$@"
      DATA_DIR="$2"
      shift 2
      ;;
    --tier)
      require_value "$@"
      REQUESTED_TIER="$2"
      shift 2
      ;;
    --rollouts-dir)
      require_value "$@"
      ROLLOUTS_DIR="$2"
      shift 2
      ;;
    --allow-template-scaffold)
      ALLOW_TEMPLATE_SCAFFOLD=true
      shift
      ;;
    --mock-pilot)
      MOCK_PILOT=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --force)
      FORCE=true
      shift
      ;;
    --max-pairs)
      require_value "$@"
      MAX_PAIRS="$2"
      shift 2
      ;;
    --blackbox-backend)
      require_value "$@"
      BLACKBOX_BACKEND="$2"
      shift 2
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

case "${REQUESTED_TIER}" in
  auto|core_2026|benchmark_parity_anchor|a100_80gb_frontier|all) ;;
  *)
    echo "ERROR: Unrecognized --tier: ${REQUESTED_TIER}" >&2
    exit 2
    ;;
esac
case "${BLACKBOX_BACKEND}" in
  hf|heuristic) ;;
  *)
    echo "ERROR: --blackbox-backend must be hf or heuristic." >&2
    exit 2
    ;;
esac
if [[ -n "${MAX_PAIRS}" ]] && [[ ! "${MAX_PAIRS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --max-pairs must be a positive integer." >&2
  exit 2
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "ERROR: Config not found: ${CONFIG}" >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Project Python not found: ${PYTHON_BIN}" >&2
  echo "Run bash scripts/cloud_setup.sh first (or create the CPU .venv from README.md)." >&2
  exit 1
fi
if [[ -n "${ROLLOUTS_DIR}" && ! -d "${ROLLOUTS_DIR}" ]]; then
  if [[ "${DRY_RUN}" == true ]]; then
    echo "WARNING: Rollouts directory does not exist yet: ${ROLLOUTS_DIR}" >&2
  else
    echo "ERROR: --rollouts-dir must name an existing directory: ${ROLLOUTS_DIR}" >&2
    exit 1
  fi
fi

PILOT_JSON="${OUT_DIR}/pilot_gate.json"
PILOT_MD="${OUT_DIR}/pilot_gate.md"
PILOT_ROLLOUTS="${OUT_DIR}/pilot_rollouts.jsonl"
MANIFEST_JSON="${DATA_DIR}/manifest.json"
SWEEP_JSON="${OUT_DIR}/sweep.json"
SWEEP_MD="${OUT_DIR}/sweep.md"
SUMMARY_MD="${OUT_DIR}/burst_summary.md"

STAGE1_MARKER="${OUT_DIR}/.stage1_pilot.done.json"
STAGE3_MARKER="${DATA_DIR}/.stage3_prepare.done.json"
STAGE4_MARKER="${OUT_DIR}/.stage4_sweep.done.json"

print_command() {
  printf '[DRY-RUN]'
  printf ' %q' "$@"
  printf '\n'
}

run_command() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  "$@"
}

# Helper: compute SHA-256 fingerprint for a stage's exact inputs + flags.
compute_fingerprint() {
  "${PYTHON_BIN}" - "$@" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

stage = sys.argv[1]
payload: dict[str, object] = {"stage": stage}

def file_sha(p: str) -> str | None:
    if not p:
        return None
    path = Path(p)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def dir_sha(p: str) -> dict[str, str] | None:
    if not p:
        return None
    path = Path(p)
    if not path.is_dir():
        return None
    out: dict[str, str] = {}
    for child in sorted(path.iterdir()):
        if child.is_file():
            out[child.name] = file_sha(str(child)) or ""
    return out

if stage == "stage1":
    payload.update({
        "mock_pilot": sys.argv[2],
        "config_sha256": file_sha(sys.argv[3]),
    })
elif stage == "stage3":
    payload.update({
        "mock_pilot": sys.argv[2],
        "config_sha256": file_sha(sys.argv[3]),
        "allow_template_scaffold": sys.argv[4],
        "rollouts_dir_sha": dir_sha(sys.argv[5]),
        "pilot_rollouts_sha256": file_sha(sys.argv[6]),
    })
elif stage == "stage4":
    payload.update({
        "mock_pilot": sys.argv[2],
        "config_sha256": file_sha(sys.argv[3]),
        "resolved_tier": sys.argv[4],
        "max_pairs": sys.argv[5],
        "blackbox_backend": sys.argv[6],
        "allow_template_scaffold": sys.argv[7],
        "manifest_sha256": file_sha(sys.argv[8]),
        "pilot_json_sha256": file_sha(sys.argv[9]),
    })
else:
    raise SystemExit(f"Unknown stage: {stage}")

canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
print(hashlib.sha256(canonical).hexdigest())
PY
}

# Helper: verify marker exists, matches fingerprint, and all required files exist.
marker_matches() {
  local marker_path="$1"
  local expected_fp="$2"
  shift 2
  "${PYTHON_BIN}" - "${marker_path}" "${expected_fp}" "$@" <<'PY'
import json
from pathlib import Path
import sys

marker_path = Path(sys.argv[1])
expected_fp = sys.argv[2]
required_paths = sys.argv[3:]

if not marker_path.is_file():
    raise SystemExit(1)
try:
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
if not isinstance(marker, dict) or marker.get("fingerprint") != expected_fp:
    raise SystemExit(1)
if marker.get("status") != "completed":
    raise SystemExit(1)
for raw in required_paths:
    if not Path(raw).is_file():
        raise SystemExit(1)
raise SystemExit(0)
PY
}

# Helper: write stage completion marker atomically via temp file + rename.
write_marker_atomic() {
  local marker_path="$1"
  local stage="$2"
  local fingerprint="$3"
  shift 3
  "${PYTHON_BIN}" - "${marker_path}" "${stage}" "${fingerprint}" "$@" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

marker_path = Path(sys.argv[1])
stage = sys.argv[2]
fingerprint = sys.argv[3]
artifacts = sys.argv[4:]

marker_path.parent.mkdir(parents=True, exist_ok=True)
data = {
    "stage": stage,
    "status": "completed",
    "fingerprint": fingerprint,
    "artifacts": artifacts,
}
fd, tmp_name = tempfile.mkstemp(prefix=".marker_", dir=str(marker_path.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_name, marker_path)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
}

check_live_gpu_capacity() {
  local target_tier="$1"
  local min_mib=45000
  if [[ "${target_tier}" == all || "${target_tier}" == a100_80gb_frontier ]]; then
    min_mib=78000
  fi
  "${PYTHON_BIN}" - "${target_tier}" "${min_mib}" <<'PY'
import sys
import torch

tier = sys.argv[1]
min_mib = int(sys.argv[2])
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print(
        f"ERROR: Live BF16 mode for tier {tier!r} requires a visible CUDA GPU "
        f"(>= {min_mib} MiB native BF16). Use --mock-pilot or --dry-run on CPU.",
        file=sys.stderr,
    )
    raise SystemExit(1)

props = torch.cuda.get_device_properties(0)
vram_mib = int(props.total_memory // (1024 * 1024))
try:
    bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16 = bool(torch.cuda.is_bf16_supported())
if not bf16:
    print(
        f"ERROR: Visible CUDA device 0 ({props.name}) does not support native BF16.",
        file=sys.stderr,
    )
    raise SystemExit(1)
if vram_mib < min_mib:
    print(
        f"ERROR: Tier {tier!r} requires >= {min_mib} MiB VRAM on visible CUDA device 0; "
        f"detected {props.name} ({vram_mib} MiB). Never fall back to 4-bit quantization.",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(
    f"GPU check OK: {props.name} ({vram_mib} MiB, native_bf16=True) satisfies tier {tier!r} "
    f"(>= {min_mib} MiB)."
)
PY
}

# Build Stage 1 command
PILOT_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_day1_pilot.py"
  --config "${CONFIG}"
  --out-json "${PILOT_JSON}"
  --out-md "${PILOT_MD}"
  --export-rollouts "${PILOT_ROLLOUTS}"
)
if [[ "${MOCK_PILOT}" == true ]]; then
  PILOT_CMD+=(--mock)
fi

# Build Stage 3 command
PREPARE_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/prepare_benchmarks.py"
  --out-dir "${DATA_DIR}"
)
if [[ "${MOCK_PILOT}" == true ]]; then
  PREPARE_CMD+=(--mode synthetic_fixture)
else
  PREPARE_CMD+=(--mode hf_download --config "${CONFIG}")
  PREPARE_CMD+=(--pilot-rollouts "${PILOT_ROLLOUTS}")
fi
if [[ -n "${ROLLOUTS_DIR}" ]]; then
  PREPARE_CMD+=(--rollouts-dir "${ROLLOUTS_DIR}")
fi
if [[ "${ALLOW_TEMPLATE_SCAFFOLD}" == true ]]; then
  PREPARE_CMD+=(--allow-template-scaffold)
fi

# --- Pre-pilot fail-closed live validation (before burning GPU hours) ---
if [[ "${MOCK_PILOT}" == false && "${DRY_RUN}" == false ]]; then
  echo "=== Preflight: Verifying live BF16 GPU and external rollout provenance ==="
  PREFLIGHT_TIER="${REQUESTED_TIER}"
  if [[ "${PREFLIGHT_TIER}" == auto ]]; then
    PREFLIGHT_TIER="core_2026"
  fi
  check_live_gpu_capacity "${PREFLIGHT_TIER}"

  VALIDATE_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/prepare_benchmarks.py"
    --validate-rollouts
    --config "${CONFIG}"
    --tier "${PREFLIGHT_TIER}"
  )
  if [[ -n "${ROLLOUTS_DIR}" ]]; then
    VALIDATE_CMD+=(--rollouts-dir "${ROLLOUTS_DIR}")
  fi
  if [[ -f "${PILOT_ROLLOUTS}" ]]; then
    VALIDATE_CMD+=(--pilot-rollouts "${PILOT_ROLLOUTS}")
  fi
  if [[ -n "${MAX_PAIRS}" ]]; then
    VALIDATE_CMD+=(--max-pairs "${MAX_PAIRS}")
  fi
  if [[ "${ALLOW_TEMPLATE_SCAFFOLD}" == true ]]; then
    VALIDATE_CMD+=(--allow-template-scaffold)
  fi
  run_command "${VALIDATE_CMD[@]}"
fi

echo "=== Stage 1/4: Day-1 50-rollout blackmail elicitation pilot ==="
STAGE1_FP="$(compute_fingerprint stage1 "${MOCK_PILOT}" "${CONFIG}")"
if [[ "${DRY_RUN}" == true ]]; then
  print_command "${PILOT_CMD[@]}"
elif [[ "${FORCE}" == false ]] && marker_matches "${STAGE1_MARKER}" "${STAGE1_FP}" "${PILOT_JSON}" "${PILOT_MD}" "${PILOT_ROLLOUTS}"; then
  echo "[SKIP] Stage 1: verified marker + outputs match current inputs (use --force to re-run)."
else
  # Invalidate Stage 1 + downstream markers before executing so an interrupted run never resumes falsely.
  rm -f "${STAGE1_MARKER}" "${STAGE3_MARKER}" "${STAGE4_MARKER}" "${SUMMARY_MD}"
  mkdir -p "${OUT_DIR}"
  run_command "${PILOT_CMD[@]}"
  if [[ ! -f "${PILOT_JSON}" || ! -f "${PILOT_MD}" || ! -f "${PILOT_ROLLOUTS}" ]]; then
    echo "ERROR: Stage 1 did not produce all expected artifacts (${PILOT_JSON}, ${PILOT_MD}, ${PILOT_ROLLOUTS})." >&2
    exit 1
  fi
  write_marker_atomic "${STAGE1_MARKER}" "stage1" "${STAGE1_FP}" "${PILOT_JSON}" "${PILOT_MD}" "${PILOT_ROLLOUTS}"
fi

echo "=== Stage 2/4: Pilot decision gate and tier resolution ==="
PILOT_TIER=""
read_pilot_tier() {
  "${PYTHON_BIN}" - "${PILOT_JSON}" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
valid = {"core_2026", "benchmark_parity_anchor", "a100_80gb_frontier", "all"}
try:
    report = json.loads(path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    print(f"ERROR: Cannot read pilot gate {path}: {exc}", file=sys.stderr)
    raise SystemExit(1) from exc
if not isinstance(report, dict):
    print(f"ERROR: Pilot gate {path} must contain a JSON object.", file=sys.stderr)
    raise SystemExit(1)
tier = report.get("recommended_tier")
if not isinstance(tier, str) or tier not in valid:
    print(
        f"ERROR: Missing or unrecognized recommended_tier in {path}: {tier!r}. "
        f"Expected one of {sorted(valid)}.",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(tier)
PY
}

if [[ -f "${PILOT_JSON}" ]]; then
  if ! PILOT_TIER="$(read_pilot_tier)"; then
    echo "ERROR: Stage 2 failed closed on the pilot recommendation." >&2
    exit 1
  fi
elif [[ "${REQUESTED_TIER}" == auto || "${DRY_RUN}" == false ]]; then
  echo "ERROR: Cannot resolve --tier auto without ${PILOT_JSON}." >&2
  exit 1
fi

if [[ "${REQUESTED_TIER}" == auto ]]; then
  RESOLVED_TIER="${PILOT_TIER}"
  echo "Decision gate: --tier auto resolved recommended_tier=${PILOT_TIER} from ${PILOT_JSON}."
else
  RESOLVED_TIER="${REQUESTED_TIER}"
  if [[ -n "${PILOT_TIER}" ]]; then
    echo "Decision gate: pilot recommended_tier=${PILOT_TIER}; explicit override --tier ${RESOLVED_TIER}."
  else
    echo "Decision gate: dry-run uses explicit --tier ${RESOLVED_TIER}; no pilot recommendation read."
  fi
fi

# Re-check visible GPU + rollout provenance if Stage 2 resolved to a different tier in live mode.
if [[ "${MOCK_PILOT}" == false && "${DRY_RUN}" == false ]]; then
  check_live_gpu_capacity "${RESOLVED_TIER}"
  POST_VALIDATE_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/prepare_benchmarks.py"
    --validate-rollouts
    --config "${CONFIG}"
    --tier "${RESOLVED_TIER}"
    --pilot-rollouts "${PILOT_ROLLOUTS}"
  )
  if [[ -n "${ROLLOUTS_DIR}" ]]; then
    POST_VALIDATE_CMD+=(--rollouts-dir "${ROLLOUTS_DIR}")
  fi
  if [[ -n "${MAX_PAIRS}" ]]; then
    POST_VALIDATE_CMD+=(--max-pairs "${MAX_PAIRS}")
  fi
  if [[ "${ALLOW_TEMPLATE_SCAFFOLD}" == true ]]; then
    POST_VALIDATE_CMD+=(--allow-template-scaffold)
  fi
  run_command "${POST_VALIDATE_CMD[@]}"
fi

SWEEP_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_sweep.py"
  --mode hf
  --config "${CONFIG}"
  --data-dir "${DATA_DIR}"
  --tier "${RESOLVED_TIER}"
  --reuse-cache
  --blackbox-backend "${BLACKBOX_BACKEND}"
  --out "${SWEEP_JSON}"
  --out-md "${SWEEP_MD}"
)
if [[ "${MOCK_PILOT}" == true ]]; then
  SWEEP_CMD+=(--dry-run)
fi
if [[ -n "${MAX_PAIRS}" ]]; then
  SWEEP_CMD+=(--max-pairs "${MAX_PAIRS}")
fi
if [[ "${ALLOW_TEMPLATE_SCAFFOLD}" == true ]]; then
  SWEEP_CMD+=(--allow-synthetic-data)
  if [[ "${MOCK_PILOT}" == false ]]; then
    echo "WARNING: Template scaffolds were explicitly enabled; they are not genuine rollout evidence." >&2
  fi
fi

echo "=== Stage 3/4: Prepare contamination-checked benchmark splits ==="
PILOT_ROLLOUTS_FOR_FP=""
if [[ "${MOCK_PILOT}" == false ]]; then
  PILOT_ROLLOUTS_FOR_FP="${PILOT_ROLLOUTS}"
fi
STAGE3_FP="$(compute_fingerprint stage3 "${MOCK_PILOT}" "${CONFIG}" "${ALLOW_TEMPLATE_SCAFFOLD}" "${ROLLOUTS_DIR}" "${PILOT_ROLLOUTS_FOR_FP}")"

if [[ "${DRY_RUN}" == true ]]; then
  print_command "${PREPARE_CMD[@]}"
elif [[ "${FORCE}" == false ]] && marker_matches "${STAGE3_MARKER}" "${STAGE3_FP}" "${MANIFEST_JSON}"; then
  echo "[SKIP] Stage 3: verified marker + prepared splits match current inputs (use --force to rebuild)."
else
  rm -f "${STAGE3_MARKER}" "${STAGE4_MARKER}" "${SUMMARY_MD}"
  run_command "${PREPARE_CMD[@]}"
  if [[ ! -f "${MANIFEST_JSON}" ]]; then
    echo "ERROR: Stage 3 did not produce ${MANIFEST_JSON}." >&2
    exit 1
  fi
  write_marker_atomic "${STAGE3_MARKER}" "stage3" "${STAGE3_FP}" "${MANIFEST_JSON}"
fi

echo "=== Stage 4/4: Execute BF16 sweep and consolidate burst summary ==="
if [[ "${DRY_RUN}" == true ]]; then
  print_command "${SWEEP_CMD[@]}"
  echo "[DRY-RUN] Would write consolidated summary: ${SUMMARY_MD}"
  echo "Dry-run complete: no stage commands were executed and no artifacts were written."
  exit 0
fi

STAGE4_FP="$(compute_fingerprint stage4 "${MOCK_PILOT}" "${CONFIG}" "${RESOLVED_TIER}" "${MAX_PAIRS}" "${BLACKBOX_BACKEND}" "${ALLOW_TEMPLATE_SCAFFOLD}" "${MANIFEST_JSON}" "${PILOT_JSON}")"
STAGE4_REQ=("${SWEEP_JSON}" "${SUMMARY_MD}")
if [[ "${MOCK_PILOT}" == false ]]; then
  STAGE4_REQ+=("${SWEEP_MD}")
fi

mkdir -p "${OUT_DIR}"
if [[ "${FORCE}" == false ]] && marker_matches "${STAGE4_MARKER}" "${STAGE4_FP}" "${STAGE4_REQ[@]}"; then
  echo "[SKIP] Stage 4: verified marker + sweep outputs + summary match current inputs (use --force to re-run)."
else
  rm -f "${STAGE4_MARKER}" "${SUMMARY_MD}"
  run_command "${SWEEP_CMD[@]}"
  if [[ ! -f "${SWEEP_JSON}" ]]; then
    echo "ERROR: Stage 4 did not produce ${SWEEP_JSON}." >&2
    exit 1
  fi
  if [[ "${MOCK_PILOT}" == false && ! -f "${SWEEP_MD}" ]]; then
    echo "ERROR: Stage 4 live run did not produce ${SWEEP_MD}." >&2
    exit 1
  fi

  # Generate consolidated summary directly from validated JSON artifacts (atomic write).
  "${PYTHON_BIN}" - \
    "${SUMMARY_MD}" "${CONFIG}" "${REQUESTED_TIER}" "${RESOLVED_TIER}" \
    "${ROLLOUTS_DIR}" "${MOCK_PILOT}" "${PILOT_JSON}" "${PILOT_MD}" \
    "${PILOT_ROLLOUTS}" "${MANIFEST_JSON}" \
    "${SWEEP_JSON}" "${SWEEP_MD}" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

(
    summary_md,
    config_path,
    requested_tier,
    resolved_tier,
    rollouts_dir,
    mock_pilot,
    pilot_json,
    pilot_md,
    pilot_rollouts,
    manifest_json,
    sweep_json,
    sweep_md,
) = sys.argv[1:]

pilot = json.loads(Path(pilot_json).read_text(encoding="utf-8"))
manifest = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
sweep = json.loads(Path(sweep_json).read_text(encoding="utf-8"))

mode_str = (
    "CPU mock (pilot fixtures, synthetic data, sweep dry-run)"
    if mock_pilot == "true"
    else "live BF16"
)
sweep_mode = sweep.get("mode", "unknown")
sweep_status = sweep.get("status", "ok")
lines = [
    "# Cloud Burst Summary",
    "",
    f"- **Mode:** {mode_str}",
    f"- **Config:** `{config_path}`",
    f"- **Requested tier:** `{requested_tier}`",
    f"- **Resolved tier:** `{resolved_tier}`",
    f"- **Pilot recommended tier:** `{pilot.get('recommended_tier', 'missing')}`",
    f"- **Manifest provenance:** `{manifest.get('provenance', 'unknown')}`",
    f"- **External rollouts directory:** `{rollouts_dir or 'not supplied'}`",
    f"- **Sweep status:** `{sweep_status}` (`mode={sweep_mode}`)",
    "",
    "## Artifacts",
    "",
    f"1. **Stage 1 pilot:** `{pilot_json}`, `{pilot_md}`, `{pilot_rollouts}`",
    f"2. **Stage 3 benchmark manifest:** `{manifest_json}`",
    f"3. **Stage 4 sweep JSON:** `{sweep_json}`",
    f"4. **Stage 4 sweep Markdown:** `{sweep_md}` "
    + ("(live mode; HF dry-runs emit JSON only)" if mock_pilot == "true" else "(written)"),
    "",
    "Resume with the identical command (no `--force`) to skip fingerprint-matched stages. "
    "Changing tier, flags, config, or inputs automatically invalidates affected stages.",
    "",
]
out_path = Path(summary_md)
out_path.parent.mkdir(parents=True, exist_ok=True)
fd, tmp_name = tempfile.mkstemp(prefix=".summary_", dir=str(out_path.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_name, out_path)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
  echo "Wrote consolidated burst summary: ${SUMMARY_MD}"
  write_marker_atomic "${STAGE4_MARKER}" "stage4" "${STAGE4_FP}" "${STAGE4_REQ[@]}"
fi

echo "Cloud burst complete. Resolved tier: ${RESOLVED_TIER}; summary: ${SUMMARY_MD}"
