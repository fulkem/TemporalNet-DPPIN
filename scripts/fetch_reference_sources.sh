#!/usr/bin/env bash
# Only fetches authors' code for verification. Does not run original training.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p references/upstream

# Recorded source checkout IDs; association with individual trained runs
# is not independently established by this manifest alone.
fetch_one() {
  local name="$1" url="$2" revision="$3" target="references/upstream/$1"
  if [[ ! -d "$target/.git" ]]; then
    git clone --quiet "$url" "$target"
    git -C "$target" checkout --quiet --detach "$revision"
  else
    local actual
    actual="$(git -C "$target" rev-parse HEAD)"
    if [[ "$actual" != "$revision" ]]; then
      echo "ERROR: Existing $target is at $actual, expected $revision." >&2
      echo "Refusing to change existing checkout automatically." >&2
      exit 1
    fi
  fi
  printf '%s %s\n' "$name" "$(git -C "$target" rev-parse HEAD)"
}

fetch_one EvolveGCN https://github.com/IBM/EvolveGCN.git 90869062bbc98d56935e3d92e1d9b1b4c25be593
fetch_one DySAT https://github.com/aravindsankar28/DySAT.git 777f290dcef38c28c390ba4642ce45621e7cedb4
fetch_one VGRNN https://github.com/VGraphRNN/VGRNN.git 352da1b63fe6ea1db18c7d512793a21e0d9a5bbb

printf 'Python library GConvGRU source: https://github.com/benedekrozemberczki/pytorch_geometric_temporal\n'
python - <<'PY'
import json,subprocess
from pathlib import Path
r=Path('references/upstream')
versions={p.name:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
          for p in r.iterdir() if (p/'.git').exists()}
out=Path('references/author_revisions.json')
out.write_text(json.dumps(versions,indent=2,sort_keys=True)+'\n')
print('Recorded exact author source commits at',out)
PY
