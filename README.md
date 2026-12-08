# Measuring Social Anxiety in Online Gamers with Item Response Theory

**Final Individual Project – Data Visualisation (NEU, Faculty of Data Science & AI)**
Student: Bùi Khang Long (11247312) · Instructor: ThS. Ngô Thái Hòa

This folder contains the code that produces every visual and number in the report and the defence slides, plus the outputs it generated. The Python notebooks rebuild all of them from the raw Kaggle file. Notebook 07 then checks 45 numbers quoted in the report and slides against the fresh results.

---

## 1. Folder structure

```
SPIN_IRT_project/
├── README.md                     ← this file: data, setup, steps, checks
├── requirements.txt              ← Python packages (pinned versions)
├── run_all.py                    ← runs notebooks 01 → 07 in order
│
├── data/
│   ├── raw/GamingStudy_data.csv  ← original Kaggle file (unchanged)
│   └── processed/clean.csv       ← made by notebook 01
│
├── src/                          ← reusable code imported by the notebooks
│   ├── grm.py                    ← own Graded Response Model: EM estimation, EAP θ,
│   │                               information, S-X², M2, Q3
│   └── style.py                  ← paths, colour palette, figure style, save()
│
├── notebooks/                    ← run in this order (saved with their outputs)
│   ├── 01_data_cleaning.ipynb
│   ├── 02_rq1_exploration.ipynb
│   ├── 03_rq2_grm_fit_shortform.ipynb
│   ├── 04_rq3_explain_figures.ipynb
│   ├── 05_validation_checks.ipynb
│   ├── 06_slide_figures.ipynb
│   └── 07_check_against_report.ipynb
│
└── outputs/                      ← everything the notebooks produce
    ├── results/                  ← numbers (JSON / CSV / NPY)
    └── figures/
        ├── report/               ← fig_*.pdf / .png (figures in the report)
        └── slides/               ← s_*.pdf / .png (large-font figures in the slides)
```

## 2. Data

* **Source:** *Online Gaming Anxiety Data*, Kaggle, `divyansh22/online-gaming-anxiety-data`, file `GamingStudy_data.csv` (13,464 rows × 55 columns). It is the survey analysed by Sauter, Braun & Mack (2021).
* **Used variables:** SPIN1–SPIN17 (0–4), `whyplay` (motive, free text → 5 groups), `Hours` (per week → 5 bands), `accept`, plus `Gender` and `Age` for the sample description.
* **Cleaning (notebook 01):** 13,464 → consent accepted 13,050 → duplicates removed 13,000 → complete SPIN 12,384 → Hours ≤ 112 **12,350**.

## 3. How to reproduce (Windows + VS Code)

1. Install **Python 3.11–3.13** from python.org (tick *Add python.exe to PATH*) and **VS Code** with the *Python* and *Jupyter* extensions.
2. Open PowerShell in the `SPIN_IRT_project` folder:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   pip install -r requirements.txt
   ```
3. **Option A – everything at once:** `python run_all.py` (about 1–2 minutes).
   **Option B – step by step:** open `notebooks/01_...ipynb` in VS Code, choose the `.venv` kernel, press **Run All**, then do the same for 02 → 07 **in order**. Each notebook uses the files written by the previous ones.
4. Open `notebooks/07_check_against_report.ipynb`. It should print **"45 / 45 numbers match"** and **"All checks passed"**.

The random seed is fixed (`SEED = 2026`). The 50/50 split, parallel analysis and bootstrap CIs give the same values on every run. The regenerated figures are pixel-identical to the ones in the report and slides. Delete `outputs/` and `data/processed/` and run again to see this for yourself.

## 4. Which notebook makes what

| Notebook | RQ | What it does | Output → where it is used |
|---|---|---|---|
| 01 data cleaning | – | Filters, duplicate removal, groups motive and hours | `data/processed/clean.csv`, `outputs/results/cleaning_flow.json` → Fig. 1 |
| 02 exploration | RQ1 | Likert distributions, floor effects, polychoric correlations, scree + parallel analysis, Kruskal–Wallis by group | Fig. 1 flow, Fig. 3 Likert, Fig. 4 correlations/scree, Fig. 5 groups; `rq1.json` |
| 03 GRM fit + short form | RQ2 | Fits the GRM (own code, checked against `girth`); M2/RMSEA2/SRMSR, S-X², Q3; refit without dependent pairs; θ scores; short form chosen on half A, tested on half B | `params.csv`, `rq2.json`, `theta.csv` → Table 2, RQ2 text |
| 04 explanation figures | RQ2–3 | Worked example, fit plots, a/b parameters, answer curves, information/SE, group effects (total vs θ) | Fig. 2, 6–10; `rq3.json` |
| 05 validation | RQ2 | Observed vs expected item curves, split-half stability, parameter table | `fig_obs_exp`, `fig_splithalf`, `validate.json` |
| 06 slide figures | all | Simplified large-font figures from the saved results (no re-estimation) | `outputs/figures/slides/s_*.pdf` |
| 07 check | all | Compares 45 numbers quoted in the report/slides with the new results | Match table (all OK) |

## 5. Assumptions and checks that matter

| Assumption / risk | Check | Result |
|---|---|---|
| One main trait (unidimensionality) | Scree plot + Horn parallel analysis | Factor 1 = 50% of variance, 6× factor 2; PA keeps 2 → *approximately* one trait |
| Local independence | Yen's Q3 (adjusted > .20 flagged) | 9 pairs with near-identical wording (5–12, 3–8, 1–16 …); without them RMSEA2 = .04 and θ barely changes (r = .98) |
| Model fit | M2 / RMSEA2 / SRMSR, S-X² per item, observed vs expected curves | Items fit well (RMSEA ≤ .01, gaps ≤ 0.19); whole model only approximate (RMSEA2 = .11) |
| Stable estimates | Refit in two random halves | r(a) = .99, r(b) = .999 |
| Correct implementation | Same data in `girth` | r(a) = .9999 |
| Over-optimistic short form | Select items on half A, evaluate on half B | IRT-3 {6,10,14} r = .92, κ = .73; Mini-SPIN r = .90, κ = .73 |

**Limitations:** self-selected online sample, 94% male. The SPIN is a screening tool, not a diagnosis. The data are cross-sectional, so no causal claims. A one-trait model was used although a small second factor exists.

## 6. Key references

* Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph Supplement*, 17.
* Embretson, S. E., & Reise, S. P. (2000). *Item Response Theory for Psychologists*. Erlbaum.
* Connor, K. M., et al. (2000). Psychometric properties of the Social Phobia Inventory (SPIN). *British Journal of Psychiatry*, 176, 379–386.
* Connor, K. M., et al. (2001). Mini-SPIN: A brief screening assessment for generalized social anxiety disorder. *Depression and Anxiety*, 14(2), 137–140.
* Sauter, M., Braun, T., & Mack, W. (2021). Social context and gaming motives predict mental health better than time played. *Cyberpsychology, Behavior, and Social Networking*. doi:10.1089/cyber.2020.0234
* Bock & Aitkin (1981); Horn (1965); Yen (1984); Maydeu-Olivares & Joe (2014). Full list in the report's reference section.
