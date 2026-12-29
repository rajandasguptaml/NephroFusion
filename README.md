# NephroFusion

Code, data tables, result files and figures for the paper

> **NephroFusion, a Hybrid of Missingness-Aware Transformers and Boosted Trees for Chronic Kidney Disease Detection**
> Ridwan Jamal Sadib, Rajan Das Gupta, Rijwana Rahman, Mohon Raihan, Binrui Jiang, Dengfeng Jiang

The paper is under review. A link to the published version will be added here.

The study detects chronic kidney disease (CKD) from routine measurements on two cohorts: the 400-patient UCI cohort and a label-safe cohort of 5,516 adults built from NHANES 2021-2023. It compares 15 baseline models with RenalFormer, a tabular transformer with learned missing-value tokens, and with NephroFusion, which fuses four tree models, RenalFormer and TabM-mini through a learned gate and temperature scaling. It also analyses which patients the model gets wrong and tests fixes for the main failure patterns.

## Repository layout

```
nephrofusion/          library: preprocessing, models, gate, temperature scaling, metrics (core.py), bootstrap (stats.py)
scripts/               one script per group of results (see the table below)
data/                  NHANES 2021-2023 table (5,516 adults), UCI table, checksums of the raw CDC files
results/ieee_main/     Tables 1 and 2, ablation, robustness curves, gate weights, data checks
results/ieee_revision/ per-patient predictions, failure analysis, targeted fixes
figures/               Figures 2 and 3 of the paper, as written by the scripts
```

## Install

Python 3.12. The versions used for the stored results are pinned in `requirements.txt`. No GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce

Run the commands from the repository root. The `export` line keeps every worker on one thread, so `--jobs` sets the number of CPU cores in use (in PowerShell, set the same four variables with `$env:NTHREADS = 1` and so on).

```bash
export NTHREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/13_ieee_main_results.py --jobs 10      # Tables 1 and 2, ablation, robustness, gate, Figure 2
python scripts/14_ieee_data_checks.py                 # cohort counts, missing-pattern AUC, TreeSHAP ranking
python scripts/10_ieee_predictions.py --jobs 10       # per-patient predictions for the failure analysis
python scripts/11_ieee_failure_analysis.py            # failure statistics, Table 3, Figure 3
python scripts/12_ieee_targeted_fixes.py --jobs 10 --nf   # Table 4
```

| Script | What it does | Run time |
|---|---|---|
| `13_ieee_main_results.py` | Fits the 14 single models, the tree stack, NephroFusion and its ablation variants on every split of both cohorts, then repeats the test with 10 to 40% of the test values hidden | 26 minutes on 10 cores |
| `14_ieee_data_checks.py` | Cohort counts and the checks of Section III | under 1 minute |
| `10_ieee_predictions.py` | Out-of-fold and hold-out risk of each expert and of NephroFusion for every NHANES adult | about 40 minutes on 11 cores |
| `11_ieee_failure_analysis.py` | Thresholds, KDIGO categories, error groups, grey zone, subgroups | a few seconds |
| `12_ieee_targeted_fixes.py` | Component heads, derived features, age-band thresholds, triage pathway | not timed |

Script 13 saves each finished split under `results/ieee_main/jobs/`, so an interrupted run continues where it stopped. `python scripts/13_ieee_main_results.py --analyze` rebuilds the tables and the figure from the saved predictions (`raw.pkl`, about 15 MB, not stored in the repository).

All seeds are fixed. On one machine with the pinned versions, repeated runs gave the same predictions (scripts 10 and 13 fit the same NephroFusion model independently and agree to within 1e-7). Other library versions or another CPU can change the third decimal, mainly for the neural models (RenalFormer, TabM-mini, FT-Transformer, TabNet, the MLP).

## Where each result in the paper comes from

| Paper | Script | File |
|---|---|---|
| Section III, cohort counts and missing-pattern AUC | 14 | `results/ieee_main/data_checks.json` |
| Table 1, cross-validation | 13 | `results/ieee_main/table1_nhanes_cv.csv`, `table1_uci_cv.csv` |
| Table 2, hold-out set | 13 | `results/ieee_main/table2_nhanes_holdout.csv`; paired bootstrap against XGBoost in `summary.json` |
| Figure 2 | 13 | `figures/figure2_ablation_robustness.png` |
| Figure 2a, ablation | 13 | `results/ieee_main/ablation_nhanes_cv.csv` |
| Figure 2b-d, missing values | 13 | `results/ieee_main/robustness_uci_cv.csv`, `robustness_nhanes_cv.csv`, columns `auc_10` to `auc_40` of `table2_nhanes_holdout.csv` |
| Section VI-B, gate weights and temperature | 13 | `results/ieee_main/summary.json` |
| Section VI-B, TreeSHAP ranking | 14 | `results/ieee_main/shap_importance.csv` |
| Section VI-C, failure statistics | 10, 11 | `results/ieee_revision/predictions.csv`, `failure_summary.json`, `miss_rate_by_group_*.csv`, `fp_by_kidney_band_*.csv`, `subgroup_errors_*.csv`, `cells_*.csv`, `profile_*.csv` |
| Figure 3 | 11 | `figures/figure3_failure_analysis.png` |
| Table 3, failure patterns | 11 | `results/ieee_revision/taxonomy_dev.csv`, `taxonomy_holdout.csv` |
| Table 4, targeted fixes | 12 | `results/ieee_revision/targeted_fixes.csv`, `age_thresholds.csv`, `rule_out_pathway.csv` |
| Figure 1 | | schematic of the method, drawn in the paper's LaTeX source |

Files ending in `_dev` hold the cross-validation (development) results and files ending in `_holdout` hold the hold-out results.

## Protocol

* **NHANES.** A stratified 20% hold-out set (1,104 adults, `random_state=2026`) is set aside and used once. The other 4,412 adults go through 2 repeats of stratified five-fold cross-validation (`random_state` 0 and 1).
* **UCI.** 3 repeats of stratified five-fold cross-validation (`random_state` 0 to 2).
* **Inside each training fold.** Imputation and scaling are fitted on the training part only. The six experts produce out-of-fold logits through an inner five-fold split, and the gate and the temperature are fitted on those logits. The experts are then refitted on the whole training part.
* **Statistics.** Fold AUCs are compared with the corrected resampled t-test of Nadeau and Bengio. Hold-out intervals use 1,000 stratified bootstrap samples.
* **Missing-value test.** Each observed test cell is hidden with probability 10, 20, 30 or 40%, for all inputs. Cross-validation uses one draw per fold and the hold-out set uses the mean of five draws. Training data are not changed.
* **Failure analysis.** Thresholds (Youden point, grey-zone limits, age-band thresholds) are chosen on the out-of-fold development predictions and applied unchanged to the hold-out set.

## Data

* `data/nhanes_2021_2023.csv` holds one row per adult from the NHANES August 2021 to August 2023 cycle (public files of the CDC National Center for Health Statistics, <https://wwwn.cdc.gov/nchs/nhanes/>). The label `CKD` is 1 when the CKD-EPI 2021 race-free eGFR is below 60 mL/min/1.73 m² or the urine albumin-to-creatinine ratio is at least 30 mg/g. The columns `egfr`, `acr` and `scr` define the label and are kept for auditing only; with `SEQN`, `cycle`, `race` and `weight` they are never model inputs. The other 32 columns are the inputs.
* `data/uci_ckd_clean.csv` is the UCI chronic kidney disease table (400 patients, 24 attributes, <https://doi.org/10.24432/C5G020>).
* `scripts/01_build_data.py` builds the NHANES table from the raw XPT files (`DEMO_L`, `BIOPRO_L`, `ALB_CR_L`, `BMX_L`, `BPXO_L`, `DIQ_L`): place them in `raw/L/` and run `python scripts/01_build_data.py --raw raw --out data`.
* **Provenance.** When the table was built, the CDC servers could not be reached from the build environment, so the six raw files were copied from public GitHub mirrors of the CDC release. `data/raw_file_checksums.json` lists the SHA-256 checksum of each file. Compare them with files downloaded from the CDC before you rely on the numbers; if a checksum differs, the CDC file is authoritative. The table stored here was produced by that build. We could not repeat the build step for this release, because the raw files were not available on the machine that produced the results.

## Agreement with the paper

Every number in the revised paper comes from the code and the result files in this repository. Tables 1 and 2 and Figure 2 are the output of `scripts/13_ieee_main_results.py`, the data checks of Section III come from `scripts/14_ieee_data_checks.py`, and the failure analysis comes from scripts 10 to 12.

Notes for readers who compare the files with the text:

* In Table 1 the AUC is the mean over the ten folds, and the other NHANES metrics use the pooled predictions of both repeats. Section VI-C and Table 4 first average the two out-of-fold risks of each adult. The two views therefore differ slightly: NephroFusion's sensitivity and specificity are 0.721 and 0.796 in Table 1 and 70.4% and 81.7% in Section VI-C, and XGBoost's AUC is 0.831 in Table 1 and 0.832 in Table 4.
* The missing-pattern AUC in Section III is the mean over 5 repeats of five-fold cross-validation (0.858 on UCI, 0.536 on NHANES).
* The TreeSHAP ranking uses the XGBoost expert fitted on the whole cohort.
* The first submitted version of the paper reported an earlier run on a different software setup. The revised paper reports the rerun stored here. Cross-validation AUCs changed by at most 0.004 and hold-out AUCs by at most 0.014. The conclusions are the same; the response to the reviewers lists the statements that changed.

## Citation

If you use this code or the NHANES cohort table, please cite the paper. It is under review; this entry will be replaced by the published reference.

```bibtex
@misc{sadib2026nephrofusion,
  title  = {NephroFusion, a Hybrid of Missingness-Aware Transformers and Boosted Trees for Chronic Kidney Disease Detection},
  author = {Sadib, Ridwan Jamal and Das Gupta, Rajan and Rahman, Rijwana and Raihan, Mohon and Jiang, Binrui and Jiang, Dengfeng},
  year   = {2026},
  note   = {Manuscript under review},
  howpublished = {\url{https://github.com/rajandasguptaml/NephroFusion}}
}
```

## Licence and contact

* **Code** (`nephrofusion/`, `scripts/`): MIT licence, see `LICENSE`.
* **Data.** NHANES public-use files are released by the CDC National Center for Health Statistics and are subject to its data use restrictions. The UCI table (Rubini, Soundarapandian and Eswaran, 2015, doi:10.24432/C5G020) is licensed under CC BY 4.0.
* **Not a clinical tool.** The models are research code. They have not been validated for patient care and must not be used to diagnose or rule out kidney disease.

Questions: Rajan Das Gupta (corresponding author), 18-36304-1@student.aiub.edu.
