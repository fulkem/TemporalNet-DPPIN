#!/usr/bin/env bash
#SBATCH --job-name=TN_smtgnn
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
VENV_DIR="${TEMPORALNET_VENV:-$PWD/.venv}"
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "Missing virtual environment: $VENV_DIR (set TEMPORALNET_VENV)" >&2
  exit 2
fi
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
python - <<'PY'
import csv,subprocess,sys,os
rows=list(csv.DictReader(open(os.environ['SMTGNN_MANIFEST'])))
task=int(os.environ['SLURM_ARRAY_TASK_ID']);start=task*3
chunk=rows[start:start+3]
assert len(chunk)==3,(task,len(chunk))
for row in chunk:
 cmd=[sys.executable,'scripts/publication/smtgnn_matched.py',
   '--author-zip',os.environ['SMTGNN_AUTHOR_ZIP'],
   '--network',row['network'],'--dataset',row['dataset'],
   '--seed',row['seed'],'--device','cuda']
 print('RUN',row,flush=True)
 subprocess.run(cmd,check=True)
PY
