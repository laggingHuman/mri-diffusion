# MRI denoising with regularized reverse diffusion (Rician variant)

Thesis work: a reproduction and comparison with

> H. Chung, E. S. Lee, J. C. Ye, *MR Image Denoising and Super-Resolution Using Regularized Reverse Diffusion*, IEEE TMI 42(4), 2023.

built on [`yang-song/score_sde_pytorch`](https://github.com/yang-song/score_sde_pytorch) (VE-SDE, NCSN++, predictor-corrector sampler), plus an extension: a **Rician-aware data-consistency target** for magnitude MRI, compared against the paper's Gaussian target on the same Rician noise.

Everything lives in one Colab notebook: [`Diffusion_Repro_Colab_Setup_v4_rician.ipynb`](Diffusion_Repro_Colab_Setup_v4_rician.ipynb). The notebook clones the base repo, then writes all patched/new source files into it with `%%writefile`, so this repository holds no separate `.py` files.

---

## Contents

- [Pipeline overview](#pipeline-overview)
- [How to run](#how-to-run)
- [Data](#data)
- [Changes vs. the base repo (`score_sde_pytorch`)](#changes-vs-the-base-repo-score_sde_pytorch)
- [Changes vs. the paper](#changes-vs-the-paper)
- [Contribution: Rician consistency target](#contribution-rician-consistency-target)
- [Evaluation protocol](#evaluation-protocol)
- [Changelog](#changelog)
- [Interpreting the results](#interpreting-the-results)
- [Credits](#credits)

---

## Pipeline overview

| Section | What it does |
|---|---|
| 1. Mount Drive | Sets `PROJECT_DIR = MyDrive/mri_thesis/diffusion_repro` (falls back to a local dir outside Colab). |
| 2. Clone base repo | Clones `score_sde_pytorch` into `PROJECT_DIR` and patches a device-mismatch bug in `sde_lib.VESDE.discretize()`. |
| 2b–2c. Data | Downloads fastMRI knee single-coil val (~14.9 GB `.tar.xz`) to local disk from a signed URL entered at a hidden prompt, extracts it and checks the `.h5` schema (`reconstruction_esc`). |
| 3. Patched files | Writes `requirements_mri.txt`, `mri_datasets.py`, `run_lib_mri.py`, `train_mri.py`, `configs/ve/mri_ncsnpp_continuous.py`, `test_cuda_kernels.py`, `noise_level_estimation.py`, `lora_adapt.py`, `hijacked_sampling.py`, `comparison_table.py`. |
| 3b. Slices | Extracts 40 volumes into 128×128 `.npy` slices named `v###_s###.npy`, split **by volume** 32 / 2 / 6 (train / val / test). |
| 4–6. Setup checks | Installs deps, compiles and tests the FIR `upfirdn2d` CUDA kernel, prints the MRI config. |
| 7. Training | Trains NCSN++ (VE-SDE, continuous) for 30k iterations, resumable after a Colab disconnect. |
| 8. Sampling | Hijacked reverse diffusion from the noisy input: demo slice, poster figures and galleries. |
| 7.4b / 7.4c | Sampler ablation and per-noise-level sampler choice on **validation** slices. |
| 7.5a / 7.5b | Formula checks (gradcheck, limits, float32 extremes) and model checks for the Rician target; every line must print `PASS`. |
| Tuning + main run | λ tuned per arm and per level on val; paired comparison on 99 test slices at SNR 5 / 10 / 20 and σ = 13/255. |
| Final table | Markdown + CSV table and volume-level statistics written to `results/`. |
| Optional | SCD test-time LoRA adaptation on one slice (not part of the main comparison). |

## How to run

1. Open the notebook in Google Colab with a GPU runtime (T4 is enough: ~0.4 s/iter, ~3.5 h for 30k iterations).
2. Run sections 1–6 in order.
3. Train (section 7). Watch `eval_loss` on the val volumes fall and flatten.
4. Run section 8 top to bottom: 7.4c (sampler choice), 7.5a/7.5b (all `PASS`), λ tuning, main comparison, final table, volume statistics.
5. Stop if any check fails, or if the sanity check shows denoised PSNR ≤ noisy PSNR.

Results are appended to `results/*.jsonl` on Drive after every run, so a disconnect loses at most the run in progress, and re-running a cell skips what is already on disk.

## Data

fastMRI knee single-coil data must be requested from NYU (<https://fastmri.med.nyu.edu/>) and cannot be redistributed. The notebook asks for your personal signed download link with a hidden `getpass` prompt; **never paste it into a cell or commit it**. Data, slices, checkpoints, results and the cloned base repo are all excluded by `.gitignore`.

---

## Changes vs. the base repo (`score_sde_pytorch`)

**Removed TensorFlow / JAX.** The base repo hard-imports TensorFlow, TF-GAN and TFDS for natural-image loading and FID. None of that is needed for MRI, and installing TF 2.4 on Colab causes conflicts.

| File | Change |
|---|---|
| `requirements_mri.txt` (new) | Replaces `requirements.txt`: `ml-collections`, `torch`, `torchvision`, `ninja`, `numpy`, `scipy`, `scikit-image`, `h5py`, `pandas`, `bm3d`, `lpips`. No TF stack. |
| `mri_datasets.py` (new, replaces `datasets.py`) | Same `get_dataset()` / `get_data_scaler()` / `get_data_inverse_scaler()` interface on plain PyTorch `DataLoader`s. Extracts `reconstruction_esc` slices from fastMRI `.h5`, resizes 320 → 128 with anti-aliasing, scales to [0,1]. Names slices `v###_s###.npy` and splits by volume (`split_files`). Grayscale only. |
| `run_lib_mri.py` (adapted from `run_lib.py`) | Drops `tensorflow`, `tensorflow_gan`, `datasets`, `evaluation`, `likelihood` imports. `tf.io.gfile.makedirs` → `os.makedirs`, `tf.io.gfile.GFile` → `open`, `batch['image']._numpy()` → `batch['image']`. Adds val-volume `eval_loss`. |
| `train_mri.py` (adapted from `main.py`) | Drops `absl.flags` and `ml_collections.config_flags`, which import `imp` (removed in Python 3.12, Colab's runtime). Uses `argparse` with `--workdir`, `--slice_dir`, `--fastmri_dir`. |
| `configs/ve/mri_ncsnpp_continuous.py` (new) | VE-SDE, `continuous=True`, 128×128, 1 channel, `nf=64`, `ch_mult=(1,2,2,2)`, batch 8, 30k iterations, LR warm-up 1000, meta checkpoint every 500 steps. |
| `sde_lib.py` (patched) | `self.discrete_sigmas[timestep - 1].to(t.device)` → `self.discrete_sigmas.to(t.device)[timestep - 1]` (CPU/GPU index mismatch). |
| `utils.py` (patched) | `torch.load(..., weights_only=False)` for PyTorch ≥ 2.6 checkpoints. |
| `test_cuda_kernels.py` (new) | Compiles and checks the `op/upfirdn2d` FIR CUDA kernel before training relies on `model.fir=True`. |
| `noise_level_estimation.py` (new) | Chen, Zhu & Heng (ICCV 2015) noise-level estimator, adapted from `zsyOAOA/noise_est_ICCV2015` (Apache-2.0) to single-channel. This is the estimator the paper uses to pick the start time t′. |
| `hijacked_sampling.py` (new) | The paper's hijacked PC sampler: start at t′ from the noisy input, low-frequency regularization, optional MCG, plus the Rician / bias-corrected targets, optional SCD-LoRA, per-step diagnostics. |
| `lora_adapt.py` (new) | Minimal LoRA for `Conv2d` (Barbano, Denker, Chung et al., IEEE TMI 2025, Eq. 10), for optional SCD test-time adaptation. |
| `comparison_table.py` (new) | Rician noise simulation, PSNR / SSIM / LPIPS, SNR → σ, region MSE, BM3D and Noise2Score baselines. |

## Changes vs. the paper

| Item | Paper | Here | Why |
|---|---|---|---|
| Resolution | 320×320 | 128×128 | Colab GPU budget |
| Batch size | 2 | 8 | Smaller images |
| Model width | NCSN++ (church-sized) | `nf=64`, `ch_mult=(1,2,2,2)` | Colab GPU budget |
| Data | fastMRI knee + private liver set | fastMRI knee single-coil only, 40 volumes | Private set unavailable |
| Ground truth | — | `reconstruction_esc` used as reference (itself noisy) | Only available reference |
| Low-pass region Ω | Centred square (Fig. 2) | `lf_shape="square"`, `radius_frac=0.25` option, or disc | Read off a figure, so approximate |
| Step schedule | Algorithm 2: N′ = αt′N steps on the N-grid | `schedule="paper_grid"` (only schedule) | See changelog 9(c), 13(a) |
| MCG | Eq. 14, differentiated through x′ | `mcg_mode="coupled"`; off in final runs | Hurt PSNR at every γ tried |
| Sampler config | One setting | Chosen per noise level on val | No single setting was best at every level |
| Noise levels | σ = 13/255 | SNR 5 / 10 / 20 and σ = 13/255 (`'s13'`) | `'s13'` matches Table II |

## Contribution: Rician consistency target

The paper's low-frequency step blends the iterate toward the measurement y (Eq. 12):

```
x ← (1 − λ) x + λ · LP(target)
```

`meas_mode` chooses the target:

| `meas_mode` | Target | Notes |
|---|---|---|
| `"gauss"` | y | Original paper behaviour |
| `"rice"` | y · I₁(z) / I₀(z), z = x⁺ y / σ² | Proposed. With the full mask this is exactly one gradient step on the Rician NLL; with the low-pass mask it is an extension by analogy. Computed from the current iterate (not a Tweedie estimate). No retraining. |
| `"biascorr"` | √max(y² − 2σ², 0) | Optional extra baseline (`INCLUDE_BIASCORR = True`) |

Rician noise is simulated as `|(x + n₁) + i·n₂|` with n₁, n₂ ~ N(0, σ²), as described in the paper (Sec. IV-A). Noisy inputs are **not** clipped to [0,1].

## Evaluation protocol

- Same network, same noisy realisation and same sampler seed for every arm; only the blend target differs.
- Sampler config chosen per noise level on **validation** slices using the **Gaussian** arm only, so it cannot favour the Rician arm.
- λ tuned separately per arm and per level on val (grid 0.005–0.2, 8 slices, equal budget).
- Test: 99 slices from 6 held-out volumes at SNR 5, 10, 20 and σ = 13/255.
- Arms: Noisy, BM3D (true σ), Noise2Score (one-step Tweedie, same network), Original (Gaussian), Proposed (Rician), optional bias-correction.
- Metrics: PSNR (overall and by region: low-signal vs tissue), SSIM, LPIPS; paired differences.
- Volume-level statistics: per-volume means, bootstrap CI over volumes, exact sign-flip test (with 6 volumes the smallest two-sided p is 0.031).
- Result files are tagged with a hash of the sampler config so runs with different settings never mix.

---

## Changelog

### v4 (Rician, current)
- **7.4c selection rule (2026-12-02):** always pick the highest-PSNR sampler per level on val. Previously a cheaper candidate won within 0.1 dB. Cost per slice is still printed, and a budget gate estimates main-run time.
- 7.4c candidates: disc 0.5 / α 0.2, square 0.25 / α 0.5, square / α 1.0.
- Measured on val (Gaussian arm): at SNR 5 the square mask beats the disc by ~1.2 dB (31.84 vs 30.6 dB); at SNR 10 the disc wins (36.44 vs 35.68 dB).
- Poster figures and multi-slice galleries with automatic ROI boxes.

### v3.1 — corrections after review (item 13)
- **(a)** `schedule="t_prime"` removed. The `reverse_diffusion` predictor ignores the time-grid spacing, so N′ coarse steps from t′ removed only ~α of the noise variance (α = 0.1 left ~0.94 of the starting σ). It was an under-denoising bug, not an ambiguity in the paper.
- **(b)** Demo cell and 7.5b now use `paper_grid` and the per-level config of the main table (`SAMPLER_BY_LEVEL`).
- **(c)** Noted that the item-12 α sweep must be re-run to confirm which schedule it used, and that the 7.4c candidates differ in both mask and α.
- **(d)** Removed the broken, never-called `comparison_table.run_sid`.
- **(e)** `hijacked_sampling.py` docstring states exactly what the Rician update is.
- **(f)** Added volume-level statistics after the final table.

### v3 — sampler checked against the paper (items 9–12)
- **9(a) MCG:** the first version treated x′ as a constant, pushing it away from the denoised estimate (~10 dB vs ~30 dB). Now differentiates through x′ = predictor(xᵢ₊₁) per Eq. 14 (`mcg_mode="coupled"`; old behaviour kept as `"detached"` for ablation).
- **9(b) Low-pass region:** the disc of radius 0.5 covered ~78% of the spectrum; added the paper's centred square (`lf_shape="square"`, `radius_frac=0.25`).
- **9(c) Step schedule:** Algorithm 2 starts at αt′ on the N-grid; added `paper_grid`.
- **9(d)** Added the paper's operating point σ = 13/255 (`'s13'`) to compare with Table II (Rician: Proposed 31.13 dB / 0.908, BM3D 31.01 / 0.896, N2Score 28.41 / 0.801).
- **10** Noise2Score (Tweedie) baseline; MCG γ ∈ {1, 0.3, 0.1} sweep; λ grid extended; all 99 test slices used.
- **11** BM3D baseline; final-table cell writes markdown + CSV.
- **12** α diagnostic at SNR 5: α = 1 with the square mask reaches 31.83 dB vs ~30.6 dB for all disc settings. New 7.4c cell; result files tagged by sampler config. MCG stays off.
- **Added:** `meas_mode="rice"` and `"biascorr"`, per-step `diag=`, 7.5a formula checks, 7.5b model checks, λ tuning on val, paired main comparison with results appended to Drive.

### v2 — bugs fixed from v1 (items 1–8)
1. **Sampler used `continuous=False`** while the model was trained with `continuous=True`, feeding it timestep labels it never saw (PSNR ~4 dB, SSIM ~0.002). Now `continuous=True`, asserted.
2. **Training too short:** 2000 → 30000 iterations (resumable, fresh `workdir_v2`); LR warm-up 5000 → 1000.
3. **Train/test leakage:** slices now carry the volume id and are split by volume.
4. **Noisy input was clipped to [0,1]**, cutting the Rician upper tail. Removed.
5. Table printed "σ = 13.0" but used 13/255, and ran one Gaussian sampler on two noise types. Now Gaussian vs Rician sampler arms on the same Rician noise.
6. **Checkpoints sorted as text** (`checkpoint_10` < `checkpoint_4`). Now numeric.
7. **fastMRI signed URL** was stored in a cell and on Drive. Now entered at a hidden prompt. Delete any old `fastmri_download.sh` from Drive and treat that link as exposed.
8. **SCD/LoRA** re-injection nested adapters and leaked weights between slices. Adapters are now re-initialised.

### v1
- First Colab port: TF-free training on fastMRI knee, hijacked sampler, Gaussian vs Rician noise table.

---

## Interpreting the results

- PSNR/SSIM are measured against `reconstruction_esc`, which is itself noisy, so they measure agreement with that reference, not with true ground truth.
- This is a controlled synthetic benchmark with known Rician σ, not validation on real clinical Rician data.
- Report PSNR by region as well as overall: the Rician target should help mainly at low signal.
- Slices of one volume are correlated and the test set has only 6 volumes, so use the volume-level statistics for any claim of a difference.
- λ was tuned on 8 slices from 2 validation volumes, which is a thin basis.

## Credits

- Chung, Lee & Ye (2023), IEEE TMI 42(4) — method being reproduced.
- Song et al., [`score_sde_pytorch`](https://github.com/yang-song/score_sde_pytorch) — base code (Apache-2.0).
- Chen, Zhu & Heng (2015), ICCV — noise-level estimation, via `zsyOAOA/noise_est_ICCV2015` (Apache-2.0).
- Barbano, Denker, Chung et al. (2025), IEEE TMI — SCD / LoRA adaptation.
- fastMRI (Zbontar et al., 2018) — data, used under the NYU fastMRI data agreement.
