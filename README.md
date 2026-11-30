<div align="center">

# Beyond Independent Scoring: When Catalog Graphs Help Product Search

[![WSDM 2027](https://img.shields.io/badge/WSDM-2027-blue.svg)](https://doi.org/10.1145/3862322.3863808)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3862322.3863808-informational.svg)](https://doi.org/10.1145/3862322.3863808)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

**Junan Lin**<sup>1,2</sup> · **Diogo S. Carvalho**<sup>2</sup> · **Shereef Bankole**<sup>2</sup> · **Senka Krivić**<sup>3,2</sup> · **Salman Ahmad**<sup>2</sup>

<sup>1</sup>University of Oxford &nbsp;|&nbsp; <sup>2</sup>Rezolve Ai Labs &nbsp;|&nbsp; <sup>3</sup>University of Sarajevo

</div>

---

## Overview

Modern product search models already consume structured catalog metadata (product class, category hierarchy, key–value specifications) as product text. **Does explicitly connecting products through shared catalog attributes add ranking signal beyond a strong lexical–dense retriever?**

We study this question using a deliberately simple **product–attribute bipartite graph**:
1. **Offline:** Convert catalog metadata into a weighted, row-normalized sparse incidence matrix $X \in \mathbb{R}^{|P| \times |A|}$.
2. **Online:** Select the top-$s$ products from an initial lexical–dense ranking as seeds $z_q$, propagate support one hop through shared attributes ($g_q = X X^\top z_q$), and fuse the graph score with the retrieval score to rerank the candidate list.

### Key Findings

- **Product-type coherence, not exact matching:** On WANDS, the pre-specified catalog-BM25–fused one-hop reference graph reaches `0.8601` graded nDCG@20 versus `0.8444` for the candidate BM25–E5 hybrid (`+0.0156`, Holm-adjusted $p = 0.0358$), and `0.8634` when matched to the same hybrid scorer, without reliably improving exact-only relevance (`0.6520` and `0.6740` vs. `0.6691`). It mainly replaces *Irrelevant* items (`-0.46`/query) with *Partial* items (`+0.35`/query) of the right product type.
- **Fine-grained features & assignment sensitivity:** Field isolation shows that cleaned semantic features carry most of the gain over broader taxonomy. Under degree-preserving assignment shuffles, correct product–attribute assignments account for essentially all of the class-only gain, but only part (~31%) of the feature-graph gain, leaving a residual advantage above the hybrid.
- **When catalog scoring fails:** The same recipe does not beat the BM25–E5 hybrid on ESCI or ESCI-S (including the harder 415-case subset), and shows a negative failure slice on WANDS queries with low-purity graph neighbourhoods.
- **Lightweight compute:** On a single Apple M4 CPU, building the WANDS reference matrix $X$ (42,994 products, 56,588 attributes, 2.19M non-zeros) takes `3.9 s` offline; online one-hop scoring and fusion takes `1.2 ms/query` over the full catalog (`0.1–0.2 ms/query` on the candidate set $C_q$).

Together, these positive and null results motivate a three-condition diagnostic framework (**Relevance–Complementarity–Alignment**):
1. **Attribute relevance** — shared attributes should link products relevant to the same query intent.
2. **Signal complementarity** — graph relations should add information not already captured by the independent retriever.
3. **Objective alignment** — the ranking objective should reward the coarse, type-level coherence that catalog scoring promotes (e.g., linear 2/1/0 graded gains).

---

## Main Results

| Setting | Method | Graded nDCG@20 | Exact-only nDCG@20 | Notes |
| --- | --- | :---: | :---: | --- |
| **WANDS** (480 queries) | Candidate BM25–E5 hybrid | `0.8444` | `0.6691` | Principal independent baseline |
| | GRIT / LexBoost | `0.8409` / `0.8520` | `0.6395` / `0.6479` | Graph baselines |
| | **Reference graph** (1-hop) | **`0.8601`** | `0.6520` | Pre-specified, Catalog-BM25 fused ($\Delta = +0.0156$, $p = 0.0358$) |
| | **Coherence graph** (post hoc) | **`0.8634`** | `0.6740` | Matched BM25–E5 scorer ($\Delta = +0.0189$) |
| **WANDS 20-item lists** | Hybrid → Reference graph | `0.9338` → **`0.9499`** | — | Gain retained on short lists (`+0.0160`, unrounded) |
| **ESCI** (1,502 cases) | Hybrid → Brand+color graph | `0.9417` → `0.9417` | — | Validation selects zero graph weight |
| **ESCI-S** (1,502 cases) | Hybrid → Enriched graph | `0.9417` → `0.9417` | — | Task-1 nDCG@20; no gain over hybrid |
| **ESCI-S hard** (415 cases) | Hybrid → Type+brand/color | `0.8223` → `0.8235` | — | No clear improvement (`+0.0011`, unrounded) |

---

## Quick Start

### 1. Verify reported numbers (~1 minute, CPU only)

Recomputes every table, statistical test, and figure directly from the per-query results archived in [`artifacts/`](artifacts/README.md)—no GPU, dataset download, or model download required. Recomputed tables and redrawn Figures 2–4 are written to `outputs/paper/verification/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-verify.txt

./reproduce.sh verify
python -m pytest -q embedding_ft/tests
```

### 2. Full rerun from raw datasets

Requires Python 3.12+, ~10 GB free disk space, and internet access (GitHub & Hugging Face). A CPU is sufficient; CUDA or Apple Silicon MPS accelerates E5/TCT-ColBERT encoding (set `WANDS_DEVICE=cpu` or `ESCI_DEVICE=cpu` to force CPU).

```bash
pip install -r requirements-graph.txt

./reproduce.sh wands     # WANDS experiments (Tables 1–5, 7; Figures 2–4)
./reproduce.sh esci      # ESCI & ESCI-S experiments (Tables 1, 6)
./reproduce.sh compare   # Diff regenerated outputs/ against artifacts/
```

> [!TIP]
> Each notebook supports a fast smoke mode for end-to-end sanity checks (e.g., `WANDS_BENCHMARK_SMOKE=1`, `WANDS_HETERO_ABLATION_SMOKE=1`, `WANDS_CORRUPTION_SMOKE=1`, `ESCI_BENCHMARK_SMOKE=1`, `ESCI_ENRICHED_SMOKE=1`), writing to separate `*_smoke` folders.

---

## Repository Structure

```text
.
├── reproduce.sh               # Entry point: verify | wands | esci | compare
├── requirements-verify.txt    # Minimal dependencies for 1-minute verification
├── requirements-graph.txt     # Full pinned dependencies for end-to-end reruns
├── artifacts/                 # Archived per-query results (~16 MB) & dataset licences
├── embedding_ft/
│   ├── data_prep/             # WANDS, ESCI, and ESCI-S preprocessing
│   ├── graph_retrieval/       # ESCI vertical reconstruction
│   ├── notebooks/             # Experiment notebooks (03–12) & headless runner
│   ├── analysis/              # Whole-catalog blind-review analysis
│   ├── tests/                 # Unit tests
│   └── *.py                   # Core retrieval, graph propagation, and statistics
└── paper/
    ├── figures/               # Paper figures
    └── scripts/               # Verification, rerun comparison, and analysis/plotting scripts
```

The core graph implementation lives in [`embedding_ft/wands_benchmark_utils.py`](embedding_ft/wands_benchmark_utils.py): `build_attribute_matrix` constructs the IDF-weighted, row-normalized incidence matrix $X$ (dropping attributes appearing in $<2$ or $>20\%$ of products in the Reference graph), and `heterogeneous_seed_signals` computes one- and two-hop propagation ($\gamma = 0.5$). `datasets/` and `outputs/` are generated at runtime and ignored by git.

---

## Additional Details

<details>
<summary><strong>Where each table and figure comes from</strong></summary>

| Paper Item | Pipeline Step | Archived Output (`artifacts/`) |
| --- | --- | --- |
| Table 1 (Scope) | `wands_data_prep`, `prepare_vertical_data`, Notebook `09` | `wands/data/`, `data_prep/` |
| Table 2 & Fig. 2 (Configs & fields) | Notebook `05`, `paper/scripts/redraw_metadata_fields.py` | `wands/heterogeneous_ablation/` |
| Table 3 & Table 4 (WANDS main & label mix) | Notebook `04`, `paper/scripts/coherence_baselines.py`, `followup_analysis.py` | `wands/reranking/`, `wands/coherence/` |
| Table 5 (Qualitative examples) | `paper/scripts/prepare_wands_examples.py` | `wands/table5_examples.csv` |
| Figure 3 (Attribute shuffles) | Notebook `10`, `paper/scripts/redraw_attribute_shuffles_vertical.py` | `wands/attribute_corruption/` |
| Table 6 (Boundary results) | Notebooks `03`, `07`, `09`; `followup_analysis.py` (WANDS 20-item) | `reranking_graph_benchmark*/`, `reranking_graph_curated_type_nodes/` |
| Figure 4 (Neighbourhood purity) | Notebook `12` | `wands/query_level_graph_gain/` |
| Table 7 (Whole-catalog check) | Notebook `11`, `paper/scripts/whole_catalog.py` | `wands/full_catalog_sanity/` |

**Paper-to-code naming map:**
- *Candidate BM25* → `BM25 candidate rerank` · *Catalog BM25* → `BM25 full catalog → judged candidates`
- *Candidate BM25–E5 hybrid* → `Hybrid BM25 + E5` (ESCI: `Hybrid BM25 + E5 (w=0.8)`)
- *Reference graph* → `Heterogeneous attribute graph 1-hop` (`A1__B1__C1__D1`) · *Coherence graph* → `Hybrid-seeded/fused attribute graph`
- *GRIT* → `GRIT-WANDS fused` · *LexBoost* → `LexBoost TCT-HNP`
- *Class / Feature / Class+feature / Class+feature+hierarchy* → `A5__B1__C2__D2` / `A7__B2__C2__D1` / `A6__B2__C2__D1` / `A3__B2__C2__D1`

</details>

<details>
<summary><strong>Datasets, models, and licences</strong></summary>

| Resource | Pinned Revision | Licence | Source |
| --- | --- | --- | --- |
| [WANDS](https://github.com/wayfair/WANDS) | `3b74dcf` | MIT | Cloned automatically by `./reproduce.sh wands` |
| [ESCI](https://github.com/amazon-science/esci-data) | [`tasksource/esci`](https://huggingface.co/datasets/tasksource/esci) `8113b17` | Apache 2.0 | Downloaded by `prepare_vertical_data` |
| [ESCI-S](https://github.com/shuttie/esci-s) | Metadata projection | Apache 2.0 | Included in `artifacts/data_prep/enriched_esci/` (~5 MB) |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | `614241f` | MIT | Downloaded from Hugging Face on first use |
| [TCT-ColBERT v2 HNP](https://huggingface.co/castorini/tct_colbert-v2-hnp-msmarco) | `3b46a82` | See model card | Downloaded on first use (LexBoost baseline) |

Licence texts and notices live in `artifacts/licenses/`.

**Optional: rebuilding the ESCI-S projection from the raw 11.5 GB snapshot.** The included 5 MB projection (`artifacts/data_prep/enriched_esci/products_enriched.parquet`) yields identical graph tokens across all 217,269 products, so downloading the full snapshot is not required. To rebuild it yourself (via the Internet Archive mirror of the original S3 file):

```bash
mkdir -p datasets/enriched_ESCI
curl -L -o datasets/enriched_ESCI/esci.json.zst \
  "https://web.archive.org/web/20230810191416id_/https://esci-s.s3.amazonaws.com/esci.json.zst"
zstd -d datasets/enriched_ESCI/esci.json.zst
python -m embedding_ft.data_prep.enriched_esci_data_prep
```

Expected SHA-256 checksums:
- `esci.json.zst` (3,620,467,456 bytes): `14bca728ebd02862bf7b47a8ae8e54b3febcd4817a1c9f4b387e11845edb62bb`
- `esci.json` (11,539,399,406 bytes): `133d73b80f7ef05f3bcba1064c4aa77ae505f240a31f1fd9c0959bb5d9a961e5`

</details>

<details>
<summary><strong>Reproducibility notes</strong></summary>

- **Determinism:** Fold splits (`seed=42`), parameter selection, shuffles, subsampling, and bootstrap/permutation tests use fixed seeds; ranking ties break by product ID.
- **Query counts:** WANDS has 480 queries; graded nDCG@20 averages over the 479 queries with at least one relevant item, and exact-only nDCG@20 averages over the 379 queries with at least one *Exact* item.
- **ESCI hard subset:** Reads `small_version` flags from the Hugging Face cache created by `prepare_vertical_data`; set `WSDM_ESCI_ARROW_DIR` if multiple revisions are cached. `ESCI_RUN_TCT_LEXBOOST=0` skips an unreported TCT-ColBERT baseline.
- **Archived annotations:** Whole-catalog human/LLM grades (`artifacts/wands/full_catalog_sanity/ratings.csv`) and query-type labels (`artifacts/wands/query_types/`, `artifacts/query_types/`) are fixed inputs; rerunning Notebook `11` rebuilds the retrieval pool without collecting new annotations.

</details>

---

## License

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE) (free for noncommercial research; commercial use requires permission). Third-party dataset and model licences and notices are in `artifacts/licenses/`.

## Citation

```bibtex
@inproceedings{lin2027catalog,
  title     = {Beyond Independent Scoring: When Catalog Graphs Help Product Search},
  author    = {Lin, Junan and Carvalho, Diogo S. and Bankole, Shereef and Krivi{\'c}, Senka and Ahmad, Salman},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  month     = feb,
  address   = {Hong Kong, Hong Kong},
  publisher = {ACM},
  doi       = {10.1145/3862322.3863808}
}
```
