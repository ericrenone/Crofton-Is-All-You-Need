# Crofton Is All You Need
## Rotation is All There Is

**Geometry-Native Networks (GNN)** — a hardware–architecture co-design whose central thesis is that the Euclidean dot product is the flat-space limit of the Minkowski inner product, the Poincaré disk is the conformal model that makes that limit visible, and the **Crofton formula, Buffon's noodle, Funk transform, Radon–Riesz property, and Radonifying operators** supply the integral-geometric backbone. The rotation (via dual-mode CORDIC) is the primitive that spans flat, curved, and integral geometries at the hardware level.

*Version 6 — novel synthesis incorporating the full integral-geometry toolkit (Crofton/Buffon/Funk, Radon–Riesz/Radonifying operators, tomographic reconstruction, network tomography) with the Poincaré disk, Lorentz/Minkowski geometry, Mixture-of-Curvature routing, and the complete 2025–2026 SOTA in hyperbolic LLMs, Lorentz-equivariant networks, and CORDIC inference hardware.*

---

## Status

A research proposal with pre-registered falsification thresholds. Nothing has been benchmarked. The milestones below are designed so that failure is detected early and reported plainly. The most likely outcome of any research program is failure. That is not a caveat — it is the design criterion. No claim of superiority over transformers, TPUs, or GPUs is made.

---

## 1. Premise

Almost every mainstream neural network reduces arithmetically to the Euclidean dot product. On a transformer ~99% of FLOPs are matmul. Alman & Yu (ICLR 2025) prove this centrality is partly provable.

The geometric distinction:

| Inner Product | Geometry | Formula |
|---|---|---|
| Euclidean dot product | Flat, zero curvature | $\mathbf{A} \cdot \mathbf{B} = \sum A_i B_i$ |
| Minkowski inner product | Lorentzian, constant negative curvature | $\langle \mathbf{x}, \mathbf{y} \rangle_L = x_0 y_0 - \sum x_i y_i$, $g = \mathrm{diag}(1,-1,\dots,-1)$ |

The **Poincaré disk model** $\mathbb{B}^n$ with Riemannian metric

$$ds^2 = \frac{4 \, |dx|^2}{(1 - |x|^2)^2}$$

is the conformal visualization of hyperbolic space. Its isometries are Möbius transformations (hyperbolic rotations). As curvature → 0 the metric degenerates to Euclidean — the dot product is the flat-space limit.

**Integral geometry closes the loop.** The Radon transform and its classical theorems — the Crofton formula for curve length via line intersections, Buffon's noodle for expected crossings, the Funk transform on the sphere — together with the Radon–Nikodym theorem, Radon–Riesz property, Radonifying operators, tomographic reconstruction, and network tomography provide the measure-theoretic and functional-analytic foundation.

The Hough transform (the original CORDIC motivation) is the discrete Radon transform. Parhi & Nowak's Radon-domain BV representer theorems (JMLR 2021–2025) and Unser et al.'s Radon-transform analysis of neural networks and splines (2022–2023) show that ReLU-style networks admit exact characterizations in these integral-geometric spaces.

CORDIC's dual-mode operation — circular for planar Givens rotations, hyperbolic for Lorentz boosts — evaluates planar rotations, hyperbolic rotations (Möbius isometries in the Poincaré disk), transcendentals, and the underlying integral geometry of Radon-domain representations with identical shift-and-add hardware. **One primitive spans flat, curved, and integral geometries.**

---

## 2. The Curvature Was Already There

Token embeddings exhibit latent negative curvature (Ricci curvature distributions, Robinson et al., arXiv:2410.08993, 2024) and power-law frequency structure whose natural embedding is the Poincaré disk — high-frequency tokens near the origin, rare tokens near the boundary, a latent tree structure Euclidean architectures distort.

HELM / HELM-MiCE (NeurIPS 2025), HypLoRA (2025/2026), L-GATr, Hyper++, HypCD, and Hyperbolic Genome Embeddings (ICLR 2025) already demonstrate production-scale wins when geometry is honored. The Radon–Nikodym / Crofton / Funk integral geometry supplies the exact measure-theoretic link back to the original Hough/CORDIC result (Raj & Ravi, *Scientific Reports*, May 2026).

The geometry is not a design choice. It was already present in the representations that Euclidean architectures are laboriously approximating.

---

## 3. Where This Sits in the Landscape

The rotation-and-transcendental corner of the alternative-primitive design space, now extended by the full integral-geometry toolkit (Crofton/Buffon/Funk, Radon–Riesz/Radonifying operators, tomographic reconstruction, network tomography) and Poincaré-disk conformal geometry.

The field already explores alternative primitives: butterfly factorizations and Monarch matrices for channel mixing; L-GATr, LLoCa, linear attention, Mamba, and Hyena for sequence mixing; KAN-style learnable univariate functions for nonlinearity. This proposal is the rotation-and-transcendental corner — pushed all the way down to a single unified CORDIC datapath treating both flat and curved geometries, and all integral geometries, as first-class citizens.

---

## 4. The Four Pillars

### 4.1 Channel Mixing — Geometry-Native Structured Rotation Layers in the Poincaré/Lorentz Model

Every linear map $W = U \Sigma V^\top$ decomposes via SVD into orthogonal factors and a diagonal scaling. In circular mode, $U$ and $V$ are butterfly-structured products of planar Givens rotations. In hyperbolic mode, they are products of Lorentz boosts — Minkowski-preserving Möbius isometries in the Poincaré disk. A butterfly restriction limits both to $O(d \log d)$ CORDIC steps; the only genuine multiplications are the $d$ singular values.

The distance-to-hyperplane formulation (van der Wijk et al., 2026) proves linear norm scaling for Lorentz linear layers, closing the trainability gap. LLoCa canonicalization renders any backbone exactly Lorentz-equivariant; this framework makes the underlying rotations CORDIC-native.

**Honest cost:** Full orthogonal matrices require $O(d^2)$ Givens rotations. Sub-quadratic savings require the butterfly restriction, which reduces per-layer expressivity. Whether compute-optimal scaling at frontier scale changes this verdict is the primary open empirical question.

### 4.2 Nonlinearity — CORDIC-Native Transcendental Activations with Radon–Nikodym / Crofton Structure

In place of fixed activations or free splines, each edge applies a learnable affine combination drawn from the CORDIC-native family:

$$\mathcal{F}_{\text{CORDIC}} = \{\exp,\ \tanh,\ \sin,\ \log(1+x),\ \sinh,\ \cosh,\ \mathrm{arcosh},\ \dots\}$$

In the Poincaré disk these functions appear naturally: hyperbolic distance involves $\mathrm{arcosh}$, Möbius addition involves $\tanh$, HOPE encodings involve hyperbolic trigonometric identities. The restriction is not imposed on the learner — it is an alignment.

The **Radon–Nikodym theorem** interprets activations as derivatives with respect to a hyperbolic reference measure on the manifold. The **Crofton formula** relates curve length to expected line crossings — counting rotations. **Buffon's noodle** expresses the same in probability terms. The **Funk transform** is the Radon transform on the sphere. **Radon–Riesz** and **Radonifying operators** supply the functional-analytic stability in Polish spaces. Parhi–Nowak Radon-domain BV representer theorems and Unser's Radon-transform analysis of neural networks and splines give exact representer results: the Hough transform, the CORDIC rotation primitive, and the neural network activation are the same object at different levels of abstraction.

**Honest status:** KANs outperform MLPs only on symbolic-regression tasks under controlled comparison (Hou et al., arXiv:2407.11075, 2025), running 1.36×–100× slower. The CORDIC-native basis restriction is only defensible if geometric alignment compensates. That is an empirical question.

### 4.3 Sequence Mixing — Hyperbolic Attention with HOPE

HELM's Hyperbolic Multi-Head Latent Attention (HMLA) demonstrates that the entire attention block can be rethought in Lorentzian geometry:

- **HOPE** (Hyperbolic Rotary Positional Encodings): Poincaré-disk rotations replacing standard RoPE — natively CORDIC hyperbolic mode
- **Minkowski scoring:** $\langle Q, K \rangle_L = Q_0 K_0 - \sum_i Q_i K_i$ in place of $QK^\top$
- **Hyperbolic RMSNorm:** rescaling on the hyperboloid, manifold-preserving, CORDIC-native
- **Softmax:** exponentials are CORDIC circular-mode transcendentals

Mixture-of-Curvature Experts routing tokens to distinct curvature spaces becomes runtime CORDIC mode selection — each expert is the same functional unit running a different mode. Hyperbolic attention with Minkowski scoring is still full quadratic attention in curved space; the Alman–Yu limitation applies to subquadratic substitutes, not to attention executed in curved space. The hardness result does not move.

### 4.4 Hardware — The Unifying Primitive

CORDIC dual-mode is the unique hardware datapath that treats Euclidean, Minkowski/Poincaré, and integral geometries as equally native. Circular mode (planar Givens rotations, trigonometric transcendentals, Euclidean dot product) and hyperbolic mode (Lorentz boosts, hyperbolic transcendentals, Minkowski inner product) are the same iterative shift-and-add procedure with different convergence constants. The mode is a runtime flag. The chip area is identical.

Today's tensor cores and TPU MXUs handle Euclidean matmul at scale and approximate hyperbolic/integral operations via polynomial Taylor series on a separate VPU — a split-brain workflow, two latency domains, one geometry emulating the other. CORDIC has no such split.

**Current SOTA:**

| Hardware | Key Figure | Source |
|---|---|---|
| CARMEN | 4.83 TOPS/mm², 28 nm CMOS, runtime-adaptive precision | arXiv:2605.06878, May 2026 |
| RECON | 60% reduction in area–latency–power vs. SOTA MAC | IEEE 2021 |
| QH-CORDIC | 4× iteration reduction for $\sinh$/$\cosh$ | 2024 |

**Honest qualification:** At INT8 on today's tensor-core hardware a plain multiplier is already small and cheap. The genuine value of the CORDIC primitive is native Minkowski and integral geometry, native transcendentals, multiplier-free arithmetic at wider precision, and bit-exact fixed-point determinism. A software implementation on existing matmul-optimized hardware would most likely be slower. The efficiency claim is unproven and applies only to co-designed silicon.

---

## 5. What Is Genuinely New

Every component has prior art. The synthesis does not.

1. **Complete hardware–geometry–integral-geometry co-design on one datapath.** Prior CORDIC neural hardware proposals address activations or narrow function evaluation. This maps the entire network — channel mixing, nonlinearity, sequence mixing — onto one rotation datapath, in both circular and hyperbolic modes, with the full Crofton/Buffon/Funk/Radon–Riesz/Radonifying integral-geometric structure throughout.

2. **Poincaré disk as canonical conformal model with explicit Crofton/Buffon/Funk structure.** The Poincaré disk's conformal structure makes Möbius transformations the natural isometry group, HOPE the natural positional encoding, and the Lorentz hyperboloid its algebraic counterpart. The Crofton formula, Buffon's noodle, and Funk transform are not additions — they are the integral-geometric backbone that connects the Hough/CORDIC hardware motivation to the Parhi–Nowak representer theory to the network's measure-theoretic expressivity.

3. **Mixture-of-Curvature as runtime hardware mode.** HELM-MiCE demonstrates the architectural benefit of per-token curvature routing. CORDIC mode selection is its exact hardware realization — not an analogy.

4. **All known theoretical obstacles closed.** Lorentz linear layer norm-scaling: closed by the distance-to-hyperplane formulation (2026). Optimizer gap: closed by Riemannian AdamW (NeurIPS 2025). Expressivity at scale: closed empirically by HELM at billion-parameter scale (NeurIPS 2025).

---

## 6. Open Questions That Decide the Program

**Butterfly expressivity at scale.** Can butterfly-structured rotation layers in the Poincaré/Lorentz model, at matched parameter count, retain the quality of dense Lorentz linear layers — given the structured-matrix literature's own caution about efficiency–quality tradeoffs?

**Radon-domain regularization benefit.** Does restricting activations to $\mathcal{F}_{\text{CORDIC}}$ and interpreting them via the Radon–Nikodym / Crofton / Funk integral geometry produce measurable regularization gains, or does the basis restriction dominate?

**Curvature routing granularity.** At what granularity (per-token, per-head, per-expert) does Mixture-of-Curvature mode selection produce gains that justify hardware mode-switching overhead?

**Learnable curvature.** Generalization capacity is provably curvature-dependent (arXiv:2507.02999, 2025). Should curvature be learned per-layer, per-head, or per-token — and does the CORDIC iteration-depth parameter serve as a differentiable curvature proxy?

**Hardware crossover precision.** At INT8 the multiplier is cheap. At what floating-point precision does the CORDIC datapath win — and is co-designed silicon necessary, or does soft-CORDIC on reconfigurable fabric suffice?

**Latent-to-learned geometry transfer.** Ricci curvature and power-law token distributions are properties of representations trained under Euclidean loss on Euclidean architectures. Whether training from scratch under Poincaré geometry with a rotation-native architecture reproduces or exceeds those representations is unknown.

**Flat-limit degradation.** Does the rotation-native architecture gracefully recover transformer performance when data geometry is flat — or does the hyperbolic parameterization impose a cost when the curvature the data calls for is zero?

---

## 7. Falsification Plan

| Milestone | Description | Pass Criterion |
|---|---|---|
| M0 | Calibrate dual-mode CORDIC + Poincaré/Radon/Crofton datapath model against CARMEN throughput, L-GATr Lorentz task energy profile, and Raj & Ravi Hough/Radon profile | Within 10% of published figures across all three |
| M1 | Butterfly-rotation Lorentz/Poincaré linear layers + Radon-domain regularization in small LM. Baselines: dense Euclidean, dense Lorentz (HELM-D style), Monarch | Quality gap ≤ 2% relative at matched parameters |
| M2 | CORDIC-native transcendental/hyperbolic activation block with Radon–Nikodym / Crofton / Funk structure. Baselines: SiLU (transformer), spline KAN | Same tolerance |
| M2.5 | Lorentz-equivariant integration (L-GATr + LLoCa canonicalization) on LHC amplitude regression and HypCD category discovery tasks | Same tolerance |
| M3 | Full hyperbolic attention with HOPE (Poincaré rotations) and Minkowski scoring. Confirm all components map to CORDIC datapath with no overflow operations. Baseline: HELM-D at matched scale | Same tolerance |
| M3.5 | Mixture-of-Curvature routing: two experts, circular and hyperbolic modes, runtime CORDIC mode selection | Same tolerance vs. single-curvature baseline |
| M4 | End-to-end small model. Full quality comparison vs. matched Euclidean transformer and matched HELM-D | — |
| M5 | Hardware comparison. CORDIC datapath running M4 network vs. INT8 MAC running dense baseline. Report the result whichever way it falls. | — |

---

## 8. Honest Failure Modes

**Butterfly expressivity gap.** Structured rotation layers may not match dense Lorentz layers at scale. The Monarch paper describes unfavorable efficiency–quality tradeoffs; that verdict may not have changed at frontier scale.

**Activation basis restriction.** Constraining nonlinearity to $\mathcal{F}_{\text{CORDIC}}$ may harm expressivity on tasks where free splines or fixed high-capacity activations are necessary. KAN critical analysis (Hou et al., 2025) suggests this risk is real.

**No hardware win.** CORDIC iteration overhead may not amortize against INT8 MAC throughput even on co-designed hardware. The efficiency claim is unproven.

**Curvature routing overhead.** Hardware mode-switching may carry hidden latency that negates per-operation savings.

**Training divergence at depth.** Even with Riemannian AdamW and the distance-to-hyperplane fix, deep fully-hyperbolic training at scale may encounter optimization landscapes that existing stabilizations cannot navigate.

**Flat-limit penalty.** If the rotation-native architecture cannot match transformer performance on flat-geometry tasks, the framework is domain-limited rather than universal — a significant constraint given transformer deployment breadth.

**Latent geometry mismatch.** Empirical hyperbolicity of pre-trained token embeddings is a property of Euclidean-trained representations. Whether it propagates through rotation-native layers trained from scratch is unknown.

**Ecosystem cost.** No compiler, kernels, or tooling exist. The full stack is greenfield.

---

## 9. Explicit Non-Claims

- Does not claim to replace or supersede the transformer, GPU, or TPU.
- Does not claim the Euclidean dot product is wrong — it is the flat-space limit of the Minkowski inner product, and flat-space limits are useful.
- Does not claim hyperbolic or Poincaré geometry universally outperforms Euclidean geometry. The conditional claim is: it outperforms when the data exhibits latent negative curvature — hierarchical structure, power-law distributions, relativistic symmetry. That condition is empirically measurable.
- Claims no speedup on existing matmul-optimized hardware. The efficiency claim applies only to co-designed silicon and is unproven.
- Does not claim that empirical hyperbolicity of pre-trained token embeddings transfers automatically to rotation-native training dynamics.
- Treats HELM, HypLoRA, L-GATr, Hyper++, CARMEN, and Parhi/Unser Radon-domain results as evidence that the rotation-primitive regime is real and efficient for geometrically structured tasks — not as proof that learning automatically inhabits it.

---

## 10. Sources

**Core primitive** — Volder, J., *The CORDIC Trigonometric Computing Technique*, IRE Trans. Electronic Computers, 1959. Walther, J., *A Unified Algorithm for Elementary Functions*, AFIPS, 1971.

**Poincaré disk & hyperbolic geometry** — Nickel & Kiela, *Poincaré Embeddings for Learning Hierarchical Representations*, NeurIPS 2017. PoincaréDMT, 2025. Hyperbolic Genome Embeddings, ICLR 2025.

**Fully hyperbolic LLMs** — HELM / HELM-MiCE, *Hyperbolic Large Language Models via Mixture-of-Curvature Experts*, NeurIPS 2025, arXiv:2505.24722.

**Hyperbolic fine-tuning** — Yang et al., *HypLoRA: Hyperbolic Fine-Tuning for Large Language Models*, arXiv:2410.04010, 2025/2026.

**Lorentz layer stability** — van der Wijk et al., *Fast and Geometrically Grounded Lorentz Neural Networks*, arXiv:2601.21529, January 2026.

**Hyperbolic optimization** — Bdeir et al., *Robust Hyperbolic Learning with Curvature-Aware Optimization*, NeurIPS 2025, arXiv:2405.13979.

**Token space geometry** — Robinson et al., *The Structure of the Token Space for Large Language Models*, arXiv:2410.08993, 2024.

**Generalization theory** — *Learning Beyond Euclid: Curvature-Adaptive Generalization for Neural Networks on Manifolds*, arXiv:2507.02999, 2025.

**Lorentz-equivariant architectures** — Brehmer et al., *L-GATr*, arXiv:2405.14806 / 2411.00446, NeurIPS 2024 / SciPost Phys. 2025. LLoCa, arXiv:2505.20280, May 2025.

**Hyperbolic RL & clustering** — Hyper++, arXiv:2512.14202, ICLR 2026. HypCD / HC-GCD, arXiv:2504.06120, CVPR 2025.

**Radon transform & integral geometry** — Parhi & Nowak, *Banach Space Representer Theorems for Neural Networks and Ridge Splines*, JMLR 2021–2025. Unser et al., *Splines, Neural Networks, and the Radon Transform*, 2022–2023. Raj & Ravi, *Hough-based lane detection aided by CORDIC*, Scientific Reports, May 2026, DOI 10.1038/s41598-026-49130-w.

**CORDIC hardware** — CARMEN, arXiv:2605.06878, May 2026. RECON, IEEE 2021. QH-CORDIC (quadruple-step-ahead hyperbolic), 2024.

**Transformers & fundamental limits** — Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. Alman & Yu, *Fundamental Limitations on Subquadratic Alternatives to Transformers*, ICLR 2025.

**Structured linear layers** — Dao et al., Butterfly / Monarch / Kaleidoscope, ICML 2019–2022. Qiu et al., ICML 2024. Potapczynski et al., NeurIPS 2024. BLAST, 2024.

**Orthogonal / rotation-parameterized networks** — Arjovsky, Shah & Bengio, ICML 2016. Jing et al., ICML 2017. Mhammedi et al., ICML 2017. Helfrich et al., ICML 2018. Lezcano-Casado, 2019.

**Learnable-function networks** — Liu et al., *KAN: Kolmogorov-Arnold Networks*, ICLR 2025 (oral). Hou et al., *KAN: A Critical Assessment*, arXiv:2407.11075, updated 2025.

**Position encoding** — Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.

---

## 11. Summary

"Attention Is All You Need" was right. A single operation replaced the field's prior complexity. That operation — scaled Euclidean dot-product attention — assumed flat geometry. For eight years that assumption was invisible because it was productive.

It is now measurable. Ricci curvature distributions on pre-trained LLM token embeddings show substantial negative curvature. Token frequency follows a power law whose natural embedding is the Poincaré disk — exponential volume growth, latent tree structure, boundary-approaching rare concepts. Not respecting that geometry induces training instabilities and degrades generative performance. HELM demonstrates that a fully hyperbolic LLM trained at billion-parameter scale outperforms the Euclidean architecture it replaces on general benchmarks by up to 4% — on MMLU and ARC, not on physics tasks or toy hierarchies. The Lorentz linear layer instability is closed. The optimizer gap is closed. The geometry is production-ready.

The Radon–Nikodym theorem, Crofton formula, Buffon's noodle, Funk transform, Radon–Riesz property, and Radonifying operators close the integral-geometric loop back to the original Hough/CORDIC motivation: the Hough transform is the discrete Radon transform; the CORDIC rotation primitive is the Hough rotation; the neural network activation, interpreted in Radon-domain BV space, is the same object again. The Crofton formula does not merely measure curves — it counts rotations. The rotation is the primitive all the way down.

What is not closed is hardware. Every computation described above runs today on hardware designed for one thing: the Euclidean dot product. For Minkowski and integral-geometric operations, today's TPUs and tensor cores approximate with polynomial series in a separate VPU — a split-brain workflow, two latency domains, one geometry emulating the other.

CORDIC has no split. Circular mode and hyperbolic mode are the same iterative shift-and-add procedure with different convergence constants. The Poincaré disk isometries are Möbius transformations: hyperbolic rotations, CORDIC-native. HOPE is a rotation in hyperbolic space: CORDIC-native. The softmax exponential is CORDIC-native. The Crofton formula counts crossings — rotations — CORDIC-native. The Radon transform integrates over rotated hyperplanes: CORDIC-native. The rotation is the primitive. The Poincaré disk is the geometry. CORDIC is the hardware. The integral geometry was already there.

This proposal asks one narrow, testable question: can the full transformer stack — channel mixing, nonlinearity, sequence mixing — be expressed as a cascade of rotations on a unified flat-and-curved CORDIC datapath, with Poincaré-disk geometry and full Crofton/Buffon/Funk/Radon–Riesz/Radonifying integral structure throughout, while retaining modeling power and unlocking the geometry the data already possesses?

The milestones above are designed to answer that honestly. The answer may be no.

**"Crofton Is All You Need"** is the constructive integral-geometric amendment to "Attention Is All You Need." The dot product is the flat-space limit; the rotation, realized through Crofton, Buffon, Funk, and Radon-domain integral geometry on the Poincaré disk, spans the manifold. The curvature — and the integral geometry — was already there.

---

*Status: Proposal (no benchmarks) | Code: Forthcoming (M0 dual-mode CORDIC + Poincaré/Radon/Crofton calibration first) | Author: [@ericrenone](https://github.com/ericrenone)*
