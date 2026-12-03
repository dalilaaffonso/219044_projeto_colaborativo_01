# Tabular foundation models: exact versions, checkpoints and licenses

Checked 2026-12-02 with tabpfn 10.3.0 and tabicl 2.2.0 (installed in `.venv`).

## TabPFN v2 (regressor)

- Call (`src/tfmshift/tfm.py`): `TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=..., random_state=42)`.
  This sets `model_path = <cache>/tabpfn-v2-regressor.ckpt` and `n_estimators="auto"`.
  Source: `.venv/Lib/site-packages/tabpfn/regressor.py` (`create_default_for_version`, ~line 809).
  A plain `TabPFNRegressor()` is NOT used: in 10.x it selects newer weights.
- Checkpoint: `tabpfn-v2-regressor.ckpt` (44,390,977 bytes, SHA-256 `2ab5a07d...c10736`), HF repo `Prior-Labs/TabPFN-v2-reg`
  (source: `tabpfn/model_loading.py`, `ModelSource.get_regressor_v2`).
- Cache: `%APPDATA%\tabpfn\` on Windows (`get_cache_dir()` in `model_loading.py`); here `C:\Users\Pilar\AppData\Roaming\tabpfn\`.
- Download: no account/token. In `_download_model`, only v2.5, v2.6, v3, v3.5 go through `ensure_license_accepted`; v2 does not.
  HF API (`https://huggingface.co/api/models/Prior-Labs/TabPFN-v2-reg`): `"gated": false`.
- License: Prior Labs License 1.1 (Apache 2.0 plus Paragraph 10, additional attribution); `license_name: priorlabs-1-1`.
  Source: https://huggingface.co/Prior-Labs/TabPFN-v2-reg/raw/main/LICENSE.txt (read 2026-12-02). Paragraph 10: if weights or a derived
  product are distributed/made available, include the license and display "Built with PriorLabs-TabPFN" on related documentation;
  internal benchmarking and testing are not restricted. No academic-use or publication restriction found. We do not redistribute weights;
  acknowledging "Built with PriorLabs-TabPFN" in the repo/paper is a low-cost courtesy. [inferência]
- Package license: Apache-2.0 (`tabpfn-10.3.0.dist-info/METADATA`).

## TabICLv2 (regressor)

- Call: `TabICLRegressor(checkpoint_version="tabicl-regressor-v2-20260212.ckpt", device=..., random_state=42)` (also the package default).
  Source: `.venv/Lib/site-packages/tabicl/_sklearn/regressor.py` (signature ~line 255; docstring ~line 99; `_load_model` ~line 286-349).
  `model_path=None` so the file is fetched with `hf_hub_download(repo_id="jingang/TabICL", filename=checkpoint_version)`; fitted attr `model_path_`.
- Checkpoint: `tabicl-regressor-v2-20260212.ckpt` (114,324,594 bytes, SHA-256 `0db9cb53...bd9748ae7a`), HF repo `jingang/TabICL`, revision `4dcd344e...ed57b5ad83e19`.
- Cache: Hugging Face hub cache, `C:\Users\Pilar\.cache\huggingface\hub\models--jingang--TabICL\`.
- Download: no account/token (`"gated": false` in https://huggingface.co/api/models/jingang/TabICL).
- License: BSD-3-Clause for the weights (model card `license: bsd-3-clause`, https://huggingface.co/jingang/TabICL/raw/main/README.md)
  and for the package (`tabicl-2.2.0.dist-info/licenses/LICENSE`, "Copyright (c) 2025, Soda team @ Inria"). Allows academic use with publication.
  The model card asks to cite TabICL (arXiv:2502.05564) and TabICLv2 (arXiv:2602.11139) [not yet in fontes/INDICE.md: needs the literatura subagent].

## Settings used for both
In-context, default inference settings, no fine-tuning, no changed ensembles; context = whole fold training set; seed 42; CUDA required
(`make_tfm` raises `RuntimeError("CUDA required ...")` otherwise; `allow_cpu=True` only for tests).

## Inference speed for permutation importance and partial dependence (I5, measured 2026-12-02)
Fold S2-p1 (3786 context rows, 492 test rows), RTX 3060 12 GB shared with a running job; scratch script not committed.

| Model | Option | Predict time | Max abs diff vs default (PHQ points) |
|-------|--------|--------------|--------------------------------------|
| TabPFN v2 | default | 4.2-4.6 s | 0 |
| TabPFN v2 | `fit_mode="fit_with_cache"` | 8.5 s (peak 18.6 GB, spills over 12 GB) | 0.0068 |
| TabPFN v2 | default, 10 copies in one call (4920 rows) | 96 s (vs ~44 s for 10 calls) | 0.0080 |
| TabICL v2 | default | 0.86-1.08 s | 0 |
| TabICL v2 | `kv_cache=True` | 0.12 s | 0.0029 |
| TabICL v2 | default, 10 copies in one call (4920 rows) | 1.57 s (0.16 s per copy) | 0.0 (exact) |

Ruling R17 (estimand kept exact): TabPFN v2 uses plain default per-copy predicts (no cache, no batching; the fitted model is reused across
repeats of a fold, about 1.3-2 h in total); TabICL v2 predicts permuted copies / PD grid copies in exact batched calls, chunked to 10,000 rows per call
(`interpret.CHUNK_ROWS`). Permutation definition unchanged for every model: 10 repeats, seed 42, importance = RMSE(permuted) - RMSE(baseline),
reproducing sklearn's random stream (tests compare against `sklearn.inspection.permutation_importance`).
