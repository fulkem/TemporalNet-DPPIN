# DPPIN / TemporalNet: reproducible figure generation

This repository contains **code and reference-value checks** for the quantitative figures in the temporal protein--protein interaction network study. It does not contain the individual experiment results. The `result.json` files must be obtained separately.

## Outputs

- **Figure 2**: eight-model average precision comparison across three graph-construction regimes (`figure_2_eight_model_ap.{png,svg,pdf}`).
- **Figure 3**: paired topological information-ablation effects (`figure_3_topology_ablation.{png,svg,pdf}`).
- **Figure 4**: all twelve third-cycle causal targets, both seasonal rules, and positive prevalence (`figure_4_causal_transition.{png,svg,pdf}`).
- **Supplementary Figure S1**: causal topology effect by target (`SFig_2_causal_topology_by_target.{png,svg,pdf}`).
- **Supplementary Figure S2**: bidirectional Ito/Lambert cross-prior transfer gaps (`SFig_3_Ito_Lambert_transfer_gaps.{png,svg,pdf}`).

The scripts also export the source-value CSVs, dataset-level AP heatmaps and a GO false-discovery-rate quality-control report.

## Prerequisites

Python 3 with NumPy, Pandas, and Matplotlib; see `requirements.txt` for minimum versions. Install them in the Python environment you will run the scripts with. The runner will record the *actual* installed versions and write `requirements.figure-pinned.txt` and `figure_environment_versions.json` to its output directory **before** figure generation starts. These are a record of the execution environment, not proof of reproducibility on another installation.

The result root must contain these six complete cycle-held-out directories:

```
results_composite_holdout/  results_reference_holdout/  results_paper_ports/
results_smtgnn_matched/     results_cycle_holdout/     results_matched_controls/
```

Exactly 864 main neural, 648 trained-control, and 72 seasonal-rule evaluations are required. Do not point the scripts to the older five-transition protocol. This release also bundles the *derived* transfer, GO, and edge-error CSV inputs in `data_inputs/`. The raw training runs and 144 seed-level transfer JSON files should be archived separately for complete independent reproduction.

## Run (no results ZIP required)

```bash
python3 -m pip install -r requirements.txt
bash run_valar_figures.sh "/path/to/extracted-experiment-results" \
  "/path/to/figure-output"
```

The runner writes to `<output>/main` and `<output>/optional_supplement`. It automatically runs `code/verify_reproduction.py`; **any failed generation or numerical check exits nonzero**. If a failure occurs, the output directory still contains its recorded environment versions.

To provide different CSV locations, set `TRANSFER_SUMMARY`, `TRANSFER_DETAILED`, `GO_ENRICHMENT`, or `PAIRED_ERRORS` in the environment. If the six result folders are not under one root, run the two plotting scripts manually with repeated `--input-dir` arguments (see `--help`). Then run `code/record_environment.py --outdir <output>` and `code/verify_reproduction.py --main-dir <output>/main --supp-dir <output>/optional_supplement --paired-errors data_inputs/paired_edge_error_contrasts.csv`. The transfer summary and transfer-detailed inputs must be supplied together.

## What is verified

- AP and topology effects reported in the main article and the target-31/32 AP and prevalence summaries,
- supplementary causal topology effects and selected confidence-interval bounds,
- transfer minimum, maximum, median, count of negative gaps, and the **descriptive** 7/48 comparison using twice each target-trained group's seed SD,
- GO test-count consistency (9322 total, 105 within-group, 102 global, and 82 overlapping discoveries),
- target-32 disappearing-edge false-positive excess and top-K precision.

The plotting functions take no expected values as input. The reference values live in `code/verify_reproduction.py`. One exception: `revised_supplementary_figures.py` also stops if the transfer seed-noise summary (median target-trained SD 0.0086, 7/48) or the GO totals (105/102/82) differ from the published values. To apply it to new results, update those audit constants first. The transfer comparison is not a significance test: varying the treatment of transfer-arm seed noise changes the number of noteworthy groups. Dataset-level bootstrap intervals are descriptive because the 12 PPI priors share a common expression trajectory.

## Reproducibility and provenance

In directory mode, the `file` columns record paths that start at the `results_*` folder name (for example `results_composite_holdout/causal/...`), not absolute home-directory paths. Text rendering in the PDF and SVG output can differ slightly between Matplotlib versions. For identical output, use the versions recorded in `requirements.figure-pinned.txt` of the published run.

The `result.json` archive needed to run these scripts and the model implementations are distributed separately, see the article's Data availability statement.
