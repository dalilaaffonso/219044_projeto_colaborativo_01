# Data

- **Source:** Dolbier et al., "MH pre during post pandemic" student mental-health dataset (SPSS .sav + syntax).
- **DOI:** 10.6084/m9.figshare.27340773.v3
- **License:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Redistributed in `data/raw/` with attribution to the original authors (Dolbier et al.).
- **Raw files are never edited.** `load_raw` verifies the SHA-256 before use.

| File | SHA-256 |
|------|---------|
| `raw/MH pre during post pandemic data.sav` | `c02e683147eae4312f182ea69a695d3c33fabbdfd4da2b0b68d7b8cf059aefe0` |
| `raw/MH pre during post pandemic syntax.sps` | `1c094539b97218501816cdd12c647c8ab48fd86deed2c2762733c21ca7ea6299` |

`processed/analytic.csv` is derived by `read_data.py` (n = 4278 rows).

## Variables

Full data dictionary (types, value codes, observed ranges, missing counts, instruments): [`docs/data-dictionary.md`](../docs/data-dictionary.md).

**Target:** `PHQTotal` = sum of `PHQ8_1..8` (rows with any item missing are excluded).
**Group / period:** `Sample` (1-6). Used only for grouping/splitting, never as a predictor.

| # | Variable | Description |
|---|----------|-------------|
| 1 | GADTotal | Sum of GAD7_1..7 (recomputed; NaN if any item missing) |
| 2 | PSSTotal | Sum of PSS10 items with 4, 5, 7, 8 reverse-scored (recomputed; NaN if any missing) |
| 3 | Age | Age (years) |
| 4 | Firstgen | First-generation student (0/1) |
| 5 | Hetero | Heterosexual (0/1) |
| 6 | Latinx | Latinx ethnicity (0/1) |
| 7 | Woman | Woman gender (0/1) |
| 8 | Man | Man gender (0/1) |
| 9 | Anothergender | Another gender identity (0/1) |
| 10 | Indigenous | Race: Indigenous (0/1) |
| 11 | Asian | Race: Asian (0/1) |
| 12 | Black | Race: Black (0/1) |
| 13 | Multiracial | Race: multiracial (0/1) |
| 14 | Otherrace | Race: other (0/1) |
| 15 | White | Race: White (0/1) |
| 16 | highestpared | Highest parental education (ordinal) |
| 17 | Studentyear | Student year (code 5 "other" set to NaN) |

Never used as predictors: PHQ8/GAD7/PSS10 items, Gender, Race, sexorient, Sample.
