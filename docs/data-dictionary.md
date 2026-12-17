# Data dictionary

Dataset: Dolbier et al., *Mental health pre during and post pandemic in college students data and analysis syntax*, Figshare v3,
doi:[10.6084/m9.figshare.27340773.v3](https://doi.org/10.6084/m9.figshare.27340773.v3), CC BY 4.0.
Raw file: `data/raw/MH pre during post pandemic data.sav` (4,335 rows; never edited, SHA-256 in [`data/README.md`](../data/README.md)).
Analytic file: `data/processed/analytic.csv` (4,278 rows × 20 columns), produced by `python read_data.py` with
`tfmshift.data.clean` (`src/tfmshift/data.py`).

Variable labels and value codes below are those stored in the `.sav` file. Observed ranges and missing counts refer to the analytic
file and are checked against it by `tests/test_data_dictionary.py`.

## Analytic columns

Role: **target** = outcome; **predictor** = one of the 17 model inputs (`tfmshift.data.PREDICTORS`);
**group** = period, used only to build validation folds; **id** = row identifier, never a model input.
Type: **cont.** = treated as continuous (`tfmshift.data.CONTINUOUS`; median imputation); **bin.** = binary 0/1 (mode imputation).

| Variable | Role | Type | Values / range (observed in analytic file) | Missing | Source in `.sav` | Description |
|---|---|---|---|---|---|---|
| `PHQTotal` | target | cont. | possible 0–24; observed 0–24 | 0 | recomputed from `PHQ8_1`…`PHQ8_8` (each 0 "Not at all" – 3 "Nearly every day") | Depressive symptom severity, PHQ-8 total (Kroenke et al., 2009). Rows with any missing item are excluded (57 rows), because the source total summed only the answered items. Zeros (317 rows) are valid scores and are kept. |
| `GADTotal` | predictor | cont. | possible 0–21; observed 0–21 | 48 | recomputed from `GAD7_1`…`GAD7_7` (each 0–3) | Anxiety symptoms, GAD-7 total (Spitzer et al., 2006). Missing if any item is missing (not prorated). |
| `PSSTotal` | predictor | cont. | possible 0–40; observed 0–39 | 75 | recomputed from `PSS10_1`…`PSS10_10` (each 0 "Never" – 4 "Very often") | Perceived stress, PSS-10 total (Cohen & Williamson, 1988). Items 4, 5, 7 and 8 are reverse-scored (4 − x). Missing if any item is missing. |
| `Age` | predictor | cont. | years; observed 18–26 | 0 | `Age` | Age in years (the source sample covers ages 18–26). |
| `highestpared` | predictor | cont. | observed 1–9 | 4 | `highestpared` | Highest parental education (ordinal): 1 did not finish high school; 2 high school diploma or GED; 3 postsecondary school other than college; 4 college but no degree; 5 associate degree; 6 bachelor's degree; 7 graduate school but no degree; 8 master's degree; 9 doctoral or professional degree. |
| `Studentyear` | predictor | cont. | observed 1–4 | 9 | `Studentyear` | Student year (ordinal): 1 freshman (1–29 credit hours); 2 sophomore (30–59); 3 junior (60–89); 4 senior (90 or more). Source code 5 "Other (please describe)" is set to missing; the 9 missing values include these. |
| `Firstgen` | predictor | bin. | 0 continuing-generation, 1 first-generation | 4 | `Firstgen` | First-generation college student. |
| `Hetero` | predictor | bin. | 0 not heterosexual, 1 heterosexual | 25 | `Hetero` | Sexual orientation indicator, as distributed in the source file. |
| `Latinx` | predictor | bin. | 0 no, 1 yes | 17 | `Latinx` | Hispanic or Latina/o/x heritage. |
| `Woman` | predictor | bin. | 0 no, 1 yes | 11 | `Woman` | Gender indicator: woman, as distributed in the source file. |
| `Man` | predictor | bin. | 0 no, 1 yes | 11 | `Man` | Gender indicator: man. |
| `Anothergender` | predictor | bin. | 0 no, 1 yes | 11 | `Anothergender` | Gender indicator: another gender identity. |
| `Indigenous` | predictor | bin. | 0 no, 1 yes | 25 | `Indigenous` | Race indicator: Indigenous, as distributed in the source file. |
| `Asian` | predictor | bin. | 0 no, 1 yes | 25 | `Asian` | Race indicator: Asian. |
| `Black` | predictor | bin. | 0 no, 1 yes | 25 | `Black` | Race indicator: Black. |
| `Multiracial` | predictor | bin. | 0 no, 1 yes | 25 | `Multiracial` | Race indicator: multiracial. |
| `Otherrace` | predictor | bin. | 0 no, 1 yes | 25 | `Otherrace` | Race indicator: other race. |
| `White` | predictor | bin. | 0 no, 1 yes | 25 | `White` | Race indicator: White. |
| `Sample` | group | categorical | observed 1–6 | 0 | `Sample` | Collection period: 1 Fall 2019, pre-pandemic (n = 492); 2 Spring 2020, pandemic onset (412); 3 AY 2020–21 (693); 4 AY 2021–22 (1,176); 5 AY 2022–23 (989); 6 Fall 2023, post-pandemic (516). Used only to build the folds, never as a predictor. |
| `row_id` | id | integer | 0–4334 (unique) | 0 | row position in the `.sav` (0-based) | Links predictions to rows (paired comparisons across models, period and subgroup lookup). Never a model input. |

Counts per period are those of the analytic file. Missing predictor values are imputed inside each training set only;
ridge, KNN, SVR and MLP also get standardisation fitted on the training set, and the foundation models receive the imputed, unscaled matrix.

## Source columns not used as predictors

| Columns | Why not used |
|---|---|
| `PHQ8_1`…`PHQ8_8` | Items of the outcome (target leakage). Used only to compute `PHQTotal`. |
| `GAD7_1`…`GAD7_7`, `PSS10_1`…`PSS10_10` | Enter only through their totals. |
| `PHQTotal` as stored in the `.sav` | Replaced by the recomputed total (the stored one sums only answered items). |
| `Gender`, `Race`, `sexorient` | Original multi-category items; represented by the binary indicators above. |
| `Sample` | Period of collection; used only for the folds. |
| All other columns of the `.sav` | Outside the scope of the study. |

## Instruments

- PHQ-8: Kroenke, K., Strine, T. W., Spitzer, R. L., Williams, J. B. W., Berry, J. T., & Mokdad, A. H. (2009). The PHQ-8 as a measure of current depression in the general population. *Journal of Affective Disorders, 114*(1–3), 163–173. doi:10.1016/j.jad.2008.06.026
- GAD-7: Spitzer, R. L., Kroenke, K., Williams, J. B. W., & Löwe, B. (2006). A brief measure for assessing generalized anxiety disorder: The GAD-7. *Archives of Internal Medicine, 166*(10), 1092–1097. doi:10.1001/archinte.166.10.1092
- PSS-10: Cohen, S., & Williamson, G. M. (1988). Perceived stress in a probability sample of the United States. In S. Spacapan & S. Oskamp (Eds.), *The social psychology of health* (pp. 31–67). Sage.
- Survey and samples: Dolbier, C., Simon, A., Dietrich, K., & Signorelli, J. (2025). Mental health in college students before, during, and after the COVID-19 pandemic. *Emerging Adulthood, 13*(5), 1294–1307. doi:10.1177/21676968251354995
