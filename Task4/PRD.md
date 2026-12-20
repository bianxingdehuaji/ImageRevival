# Product Requirements Document (PRD): Background Decoupling & Uncertainty-Gated Sparsity for `PG-Bayes-sLSSIM`

## 1. Background & Motivation

In `Task4/PI_sLSSIM/`, the Physics-Guided Bayesian SIM framework (`PG-Bayes-sLSSIM`) already surpasses the `Task3` deterministic baseline (`31.20 dB / 0.8654` vs `30.52 dB / 0.8426` on `val`, and `30.20 dB / 0.7260` vs `29.48 dB / 0.6834` on `mie_scattering`). However, under severe out-of-focus haze or low-SNR/scattering stress conditions, faint residual background fog ("purple haze" in `inferno` colormap) can still appear in dark regions.

To eliminate this residual background haze without modifying the `RCAN` backbone or sacrificing high-frequency sub-diffraction details, this PRD specifies two physically grounded, lightweight extensions:
1. **Explicit Out-of-Focus Background Component ($\hat{B}$) Decoupling** in physical reprojection;
2. **Uncertainty-Weighted Sparsity Gating** via the Coefficient of Variation ($\text{CV} = \frac{\sigma}{\mu + \epsilon}$).

---

## 2. Core Design

### 2.1 Explicit Out-of-Focus Background Branch ($\hat{B}$)

Raw SIM frames $I_k$ inherently contain out-of-focus fluorescence background, whereas High-NA `GT` contains only the in-focus super-resolved signal $S$. Forcing the in-focus output $\hat{S}$ to account for all reprojected photons in GT-free or forward-residual terms causes background leakage.

- **Architecture**:
  - Retain the `RCAN` backbone and `Rec. tail` to predict the in-focus super-resolved image $\hat{S}$.
  - Attach a lightweight, globally smooth background branch from shallow stem features (`AvgPool(16×16)` $\rightarrow$ `2 × Conv2d(3×3) + ReLU` $\rightarrow$ `BilinearUpsample`) to predict a low-frequency out-of-focus background map $\hat{B} \ge 0$.
- **Physical Reprojection**:
  - In `ForwardConfocalConsistencyLoss` (Phase 3B GT-free) and the forward residual observable $R_{\text{fwd}}$ inside `PhysicsGuidedUncertaintyHead`, enforce energy-conserving reprojection:
    $$R_{\text{fwd}}(r) = \left| (\hat{S} * h_{\text{PSF}})(r) + \hat{B}(r) - \bar{I}_{\text{raw}}(r) \right|$$
  - In supervised `CleanSIMForwardConsistencyLoss`, $\hat{S}$ continues to be compared directly against $I_{\text{GT}}$ via $A(\hat{S} - I_{\text{GT}})$.

### 2.2 Uncertainty-Weighted Sparsity Gating ($\text{CV}$)

Residual background haze regions lack coherent SIM fringe modulation, resulting in low predicted intensity $\mu$ alongside relatively high predictive variance $\sigma$. Thus, the **Coefficient of Variation (CV)** naturally separates uncertain background fog from confident bright structures:
$$\text{CV}(r) = \frac{\sigma(r)}{\mu(r) + \epsilon}$$

- **Training-Time Loss (Step 3 `cSGLD`)**:
  - Because epistemic STD $\sigma_{\text{epis}}$ requires $K=5$ snapshots, single-forward-pass training uses $\sigma_{\text{alea}}$ from the frozen `Uncer. tail`:
    $$w_{\text{CV}}(r) = \operatorname{clip}\!\left(\frac{\sigma_{\text{alea}}(r)}{\operatorname{ReLU}(\mu(r)) + \epsilon},\; 0.0,\; w_{\max}\right)$$
  - Apply an uncertainty-weighted $L_1$ sparsity penalty on $\hat{S}$:
    $$\mathcal{L}_{\text{CV-Sparse}}(\hat{S}) = \operatorname{mean}\!\Big(w_{\text{CV}}(r) \cdot \operatorname{ReLU}(\hat{S}(r))\Big)$$
- **Inference-Time Post-Gating (Optional)**:
  - At MC inference ($K=5$), $\text{CV}_{\text{epis}} = \frac{\sigma_{\text{epis}}}{\mu + \epsilon}$ can optionally be used alongside `bg_gate_tau` to suppress low-confidence background speckles.

---

## 3. Compatibility & Verification Plan

1. **Backward Compatibility**: Both $\hat{B}$ and $\mathcal{L}_{\text{CV-Sparse}}$ are gated behind optional flags (`enable_bg_branch: bool = False`, `--lambda-cv-sparse`), preserving 100% `state_dict` compatibility with existing `Task3` / `Task4` checkpoints.
2. **Verification**:
   - **CPU Check**: Verify `py_compile`, $\hat{B}$ low-frequency smoothness, and zero-leakage gradient flow.
   - **GPU Benchmark**: Evaluate on `val`, `snr_low`, `snr_very_low`, `mie_scattering`, and `zernike_aberration` via `5_PG_Bayes_Stress_Eval.py`, verifying reduced background variance $V_\perp$ and cleaner dark background without PSNR/FWHM degradation.
