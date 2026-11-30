# Archived results

This folder holds the per-query results of the runs reported in the paper. `./reproduce.sh verify`
recomputes the paper's numbers from these files only. `./reproduce.sh compare` checks a fresh rerun
against them.

The files were exported from the original experiment outputs. They keep the identifiers and columns
needed to recompute and audit the paper; embedding caches and full retrieval corpora are left out.
Query and product IDs are those of the source datasets.

## What is where

| Folder | Contents | Used for |
| --- | --- | --- |
| `wands/data/` | Dataset counts, label counts, list-depth statistics and the five query folds | Table 1 |
| `wands/reranking/` | Per-query nDCG@20 for all fixed-list methods, and per-pair scores of the hybrid and the Reference graph | Tables 3–5 |
| `wands/coherence/` | Per-query nDCG@20 for the coherence graph and its matched hybrid | Table 3 |
| `wands/heterogeneous_ablation/` | Registry and nDCG@20 summaries of the 112 factorial configurations; per-query scores for the configurations in the headline tests | Table 2, Figure 2, Table 3 |
| `wands/attribute_corruption/` | Per-query and summary nDCG@20 for every shuffle family, rate and seed, with degree-preservation checks | Figure 3 |
| `wands/query_level_graph_gain/` | Per-query graph gain and neighbourhood purity | Figure 4 |
| `wands/full_catalog_sanity/` | The two whole-catalog top-20 lists, the judging pool and the grades from two LLM and two human judges | Table 7 |
| `wands/table5_examples.csv` | The three qualitative examples | Table 5 |
| `wands/query_types/` | WANDS query-type labels (query ID, type, short reason) | Query selection for Table 7 |
| `data_prep/` | ESCI vertical and hard-subset counts; the ESCI-S metadata projection | Table 1, Table 6 |
| `reranking_graph_benchmark/` | ESCI per-case nDCG@20 (brand+colour graph) | Table 6 |
| `reranking_graph_benchmark_enriched/` | ESCI-S per-case nDCG@20 (enriched graph) | Table 6 |
| `reranking_graph_curated_type_nodes/` | ESCI-S hard-subset per-case nDCG@20 (type+brand/colour graph) | Table 6 |
| `query_types/` | ESCI query-type labels | Input to the ESCI notebooks |
| `licenses/` | Licence texts and attribution notices for the datasets | – |

## Provenance notes

- **WANDS.** Source revision [`3b74dcf`](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5), MIT licence.
- **ESCI.** [Shopping Queries Dataset](https://github.com/amazon-science/esci-data), read through the
  [`tasksource/esci`](https://huggingface.co/datasets/tasksource/esci/tree/8113b17a5d4099e20243282c926f1bc1a08a4d13)
  mirror at revision `8113b17`, Apache 2.0 licence.
- **ESCI-S.** [shuttie/esci-s](https://github.com/shuttie/esci-s), Apache 2.0 licence.
  `data_prep/enriched_esci/products_enriched.parquet` is a projection of the original ASIN/locale join.
  It keeps the graph fields and only the semantic key–value pairs accepted by `semantic_tokens`. It
  produces the same graph tokens as the full join for all 217,269 unique ASIN/locale rows. The full source
  file (`esci.json`, decompressed) was 11,539,399,406 bytes with SHA-256
  `133d73b80f7ef05f3bcba1064c4aa77ae505f240a31f1fd9c0959bb5d9a961e5`; the main README explains how to
  download it. Attribution and a description of the changes are in `licenses/ESCI-S-NOTICE.txt`.
- **Models.** [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
  at `614241f` and [TCT-ColBERT v2 HNP](https://huggingface.co/castorini/tct_colbert-v2-hnp-msmarco/tree/3b46a821282996e0ada304e4bcc5d659712972a8)
  at `3b46a82`. The model loaders pin these revisions (`embedding_ft/model_versions.py`).
- **Headline test family.** The Holm correction in Table 3 covers four pre-specified tests: the
  Reference graph and an earlier nested-selection system, each against the hybrid, under graded and
  exact-only gains. Only the Reference graph is reported in the paper; the four-test family makes the
  reported adjusted p-value conservative.
- **Whole-catalog judgments.** Human judges appear as `Human 1` and `Human 2`. Rationales, raw
  spreadsheets, personal identifiers and internal judging keys are not included. One Human 2 calibration
  item was left ungraded because its title and description contradicted each other; it is kept as a blank
  grade. The reported human interval is for the mean of both human votes, resampling query clusters.

The figure PDFs in `paper/figures/` are the camera-ready versions. Verification writes new copies under
`outputs/` and never replaces them.
