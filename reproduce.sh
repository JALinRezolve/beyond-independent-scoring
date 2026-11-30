#!/usr/bin/env bash
# Reproduce the WSDM 2027 paper "Beyond Independent Scoring: When Catalog
# Graphs Help Product Search". Run from the repository root:
#
#   ./reproduce.sh verify    Check every reported number against the archived results (about 1 minute)
#   ./reproduce.sh wands     Rerun the WANDS experiments (Tables 1-5 and 7, Figures 2-4)
#   ./reproduce.sh esci      Rerun the ESCI and ESCI-S experiments (Tables 1 and 6)
#   ./reproduce.sh compare   Compare rerun outputs in outputs/ with the archived results in artifacts/
#
# See README.md for requirements, run times and what each step produces.

set -euo pipefail
cd "$(dirname "$0")"

WANDS_REVISION=3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5

run_notebook() {
  # Execute a numbered notebook from the repository root and keep the
  # executed copy under outputs/notebooks/.
  local prefix="$1"
  echo "--> notebook ${prefix}"
  python -m embedding_ft.notebooks.execute_notebook_incremental \
    embedding_ft/notebooks/"${prefix}"_*.ipynb --output "outputs/notebooks/${prefix}.ipynb"
}

step() {
  echo "--> $*"
  "$@"
}

verify() {
  step python -m paper.scripts.verify
}

wands() {
  if [ ! -e datasets/WANDS ]; then
    step git clone https://github.com/wayfair/WANDS.git datasets/WANDS
  fi
  if [ -d datasets/WANDS/.git ]; then
    step git -C datasets/WANDS checkout --quiet "${WANDS_REVISION}"
  fi
  step python -m embedding_ft.data_prep.wands_data_prep
  run_notebook 04   # baselines, GRIT, LexBoost and the Reference graph
  run_notebook 05   # 112-configuration factorial and field diagnostics
  step python -m paper.scripts.coherence_baselines
  step python -m paper.scripts.followup_analysis
  step python -m paper.scripts.prepare_wands_examples
  run_notebook 12   # query-level neighbourhood purity
  run_notebook 10   # degree-preserving attribute shuffles
  run_notebook 11   # whole-catalog Top-20 pool
  step python -m paper.scripts.whole_catalog
}

esci() {
  step python -m embedding_ft.graph_retrieval.prepare_vertical_data
  ESCI_RUN_TCT_LEXBOOST=0 run_notebook 03   # ESCI brand+colour graph
  run_notebook 07                           # ESCI-S enriched graph
  run_notebook 09                           # ESCI-S hard subset, type+brand/colour graph
}

compare() {
  step python -m paper.scripts.compare_rerun
}

case "${1:-}" in
  verify) verify ;;
  wands) wands ;;
  esci) esci ;;
  compare) compare ;;
  *)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
