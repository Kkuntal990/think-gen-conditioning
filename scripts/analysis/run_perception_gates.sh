#!/usr/bin/env bash
# Run every gate the perception arm must clear, against one extraction directory.
#
# These four checks are what stand between a smoke run and committing ~520 GPU-hours of
# 32B extraction plus a LoRA run, so they exist as a script rather than as four remembered
# commands. Each has already caught something real:
#
#   1. LEAK      - perception text that predicts/plans/instructs reintroduces the channel
#                  Run A measured at 0.5350 vs 0.5866 for plain LoRA, and makes a win
#                  unattributable. perception_leak_check.py, per-family.
#   2. TRUNCATION- the perception variant FAILS CLOSED on an unclosed <think>, and the 8B
#                  arm once hit the thinking cap on 98.1% of clips. A high empty rate means
#                  raise --thinking-budget, not ship.
#   3. COMPOSED  - the budget that matters is the COMPOSED prompt (task + perception), not
#      BUDGET      the perception text alone. Measured on perception text alone, G-11 read
#                  101 tokens of 512 and looked entirely safe; composed across real
#                  families it reaches 450. umT5 truncates SILENTLY at 512.
#   4. FAMILY    - `--limit N` takes the FIRST N rows of a family-contiguous CSV, so a smoke
#      COVERAGE    can silently cover one generator out of 100. Refuses below --min-families.
#
# Runs where the PVC is mounted (think-gen-mon is enough -- CPU only, no GPU). Needs
# `pip install transformers sentencepiece` for the exact tokenizer; the gate refuses the
# character estimate on purpose.
#
# Usage:
#   scripts/analysis/run_perception_gates.sh --text-dir /outputs/vbvr/plan_text/perception32b \
#       [--src /outputs/perception-src] [--out-dir /outputs/analysis/gates] [--min-families 90]
set -euo pipefail

SRC="/outputs/perception-src"
TEXT_DIR=""
OUT_DIR="/outputs/analysis/gates"
METADATA_CSV="/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv"
TOKENIZER="/outputs/models/Wan2.2-TI2V-5B/google/umt5-xxl"
MIN_FAMILIES="90"
MAX_LEAK_FRAC="0.05"
MAX_EMPTY_FRAC="0.02"

while [ $# -gt 0 ]; do
  case "$1" in
    --text-dir) TEXT_DIR="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --metadata-csv) METADATA_CSV="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --min-families) MIN_FAMILIES="$2"; shift 2 ;;
    --max-leak-frac) MAX_LEAK_FRAC="$2"; shift 2 ;;
    --max-empty-frac) MAX_EMPTY_FRAC="$2"; shift 2 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done
[ -n "$TEXT_DIR" ] || { echo "ERROR: --text-dir is required" >&2; exit 2; }

mkdir -p "$OUT_DIR"
FAILED=""

echo "=== perception gates: $TEXT_DIR ==="

# --- gates 2 + 4: truncation and family coverage (cheap, pure stdlib) ----------------
python3 - "$TEXT_DIR" "$MIN_FAMILIES" "$MAX_EMPTY_FRAC" "$OUT_DIR/coverage.json" <<'PY' || FAILED="$FAILED coverage/truncation"
import collections, glob, json, os, sys
text_dir, min_families, max_empty_frac, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rows = []
for p in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: pass
fam = collections.Counter(r.get("video", "").split("/")[0] for r in rows)
empty = sum(1 for r in rows if not (r.get("answer_text") or "").strip())
unclosed = sum(1 for r in rows if r.get("answer_closed") is False)
frac = empty / max(1, len(rows))
rep = {"n_rows": len(rows), "n_families": len(fam), "min_families": min_families,
       "n_empty": empty, "empty_frac": round(frac, 4), "n_unclosed": unclosed,
       "min_per_family": min(fam.values()) if fam else 0}
ok = len(fam) >= min_families and frac <= max_empty_frac
rep["passed"] = ok
open(out, "w", encoding="utf-8").write(json.dumps(rep, indent=1))
print(f"  rows={len(rows)} families={len(fam)} (bar {min_families}) empty={empty} "
      f"({frac:.4f}, bar {max_empty_frac}) unclosed={unclosed} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY

# --- gate 1: plan leakage ------------------------------------------------------------
echo "--- leak ---"
python3 "$SRC/scripts/analysis/perception_leak_check.py" \
  --input "$TEXT_DIR" --max-leak-frac "$MAX_LEAK_FRAC" \
  --out "$OUT_DIR/leak.json" --show 10 2>&1 | grep -E "rows=|by category|worst|  \[" \
  || FAILED="$FAILED leak"

# --- gate 3: COMPOSED umT5 budget ----------------------------------------------------
# Composed, not raw: the raw perception text has ~4x more headroom than the thing Wan
# actually encodes, so measuring it alone reads safe when the real prompt is near the cap.
echo "--- composed budget ---"
python3 - "$TEXT_DIR" "$METADATA_CSV" "$OUT_DIR/subset_meta.csv" <<'PY'
import csv, glob, json, os, sys
text_dir, meta_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
want = set()
for p in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try: want.add(json.loads(line)["video"])
                except Exception: pass
n = 0
with open(meta_csv, newline="", encoding="utf-8") as fin, \
     open(out, "w", newline="", encoding="utf-8") as fout:
    w = csv.DictWriter(fout, fieldnames=["video", "prompt"]); w.writeheader()
    for r in csv.DictReader(fin):
        if (r.get("video") or "").strip() in want:
            w.writerow({"video": r["video"], "prompt": r["prompt"]}); n += 1
print(f"  matched {n}/{len(want)} clips from the source CSV")
PY

python3 "$SRC/scripts/data/build_plan_metadata.py" \
  --metadata-csv "$OUT_DIR/subset_meta.csv" \
  --text-dir "$TEXT_DIR" \
  --out "$OUT_DIR/composed.csv" \
  --mode augmented --plain-frac 0.10 --steps-drop-frac 0.15 2>&1 | grep -E "variant|approx"

python3 "$SRC/scripts/analysis/token_budget_check.py" \
  --input "$OUT_DIR/composed.csv" --tokenizer "$TOKENIZER" --require-exact \
  --out "$OUT_DIR/composed_budget.json" >/dev/null 2>&1 || FAILED="$FAILED composed-budget"

python3 - "$OUT_DIR/composed_budget.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  n=%d p50=%d p90=%d max=%d of %d | overflow=%d (%.4f) -> %s" % (
    d["n_rows"], d["token_p50"], d["token_p90"], d["token_max"], d["budget"],
    d["n_overflow"], d["overflow_frac"], "PASS" if d["passed"] else "FAIL"))
if d["sections_lost"]: print("  sections lost:", d["sections_lost"])
PY

echo
if [ -n "$FAILED" ]; then
  echo "=== GATES FAILED:$FAILED ==="
  echo "reports under $OUT_DIR"
  exit 1
fi
echo "=== ALL PERCEPTION GATES PASSED (reports under $OUT_DIR) ==="
