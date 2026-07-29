#!/usr/bin/env bash
# Download & prepare BrowseComp-Plus data + BM25 index for Phase-1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

BC_PLUS_DIR="${BC_PLUS_DIR:-$ROOT/third_party/BrowseComp-Plus}"
DATA_DIR="$ROOT/data"
INDEX_DIR="$ROOT/indexes"
mkdir -p "$DATA_DIR" "$INDEX_DIR" third_party

echo "[1/4] Ensure BrowseComp-Plus checkout..."
if [[ ! -d "$BC_PLUS_DIR/searcher" ]]; then
  echo "BrowseComp-Plus missing at $BC_PLUS_DIR"
  echo "Fetch via: gh/curl tarball of texttron/BrowseComp-Plus into third_party/BrowseComp-Plus"
  exit 1
fi

echo "[2/4] Decrypt BrowseComp-Plus queries/answers..."
if [[ ! -f "$DATA_DIR/browsecomp_plus_decrypted.jsonl" ]]; then
  python "$BC_PLUS_DIR/scripts_build_index/decrypt_dataset.py" \
    --output "$DATA_DIR/browsecomp_plus_decrypted.jsonl" \
    --generate-tsv "$DATA_DIR/queries.tsv"
else
  echo "  decrypted jsonl already exists"
fi

echo "[3/4] Download prebuilt BM25 index..."
if [[ ! -d "$INDEX_DIR/bm25" ]] || [[ -z "$(ls -A "$INDEX_DIR/bm25" 2>/dev/null || true)" ]]; then
  hf download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "bm25/*" --local-dir "$INDEX_DIR"
else
  echo "  BM25 index already present"
fi

echo "[4/4] Build smoke parquet subset for veRL..."
python - <<'PY'
from pathlib import Path
import sys
root = Path.cwd()
sys.path.insert(0, str(root))
from envs.browsecomp_plus.dataset import ensure_smoke_dataset

dec = root / "data" / "browsecomp_plus_decrypted.jsonl"
info = ensure_smoke_dataset(
    decrypted_jsonl=dec,
    train_parquet=root / "data" / "train_smoke.parquet",
    val_parquet=root / "data" / "val_smoke.parquet",
    n_train=16,
    n_val=4,
    seed=0,
)
print(info)
PY

echo "Done."
echo "  decrypted: $DATA_DIR/browsecomp_plus_decrypted.jsonl"
echo "  bm25:      $INDEX_DIR/bm25"
echo "  train:     $DATA_DIR/train_smoke.parquet"
