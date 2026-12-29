# C_113a Lower Bound: Capped-Eriksson + 3-Disc + 3rd-Order Bonferroni + SL3 Edmonds 3-Blossoms

Self-contained, zero-float, zero-assert exact integer certificate proving a new lower bound on the planar random Euclidean minimum matching constant `C_113a` (`teorth/optimizationproblems`, `constants/113a.md`):

```
C_113a >= 0.27641072045034558830 > 2764 / 10000 = 0.2764
```

This strictly improves the live `teorth/optimizationproblems` lower bound `0.27357*` (`[Eri2026-MM]`, exact fraction `68848456021124329303/251658240000000000000 = 0.2735791...`, continuum `0.27381`) by more than `+0.00283`.

## Method Overview

At rational parameters `a = 17/20` and `b0 = 1/2` (satisfying `0 < b0 < a < 1` and `b0 <= 2*a - 1`), the proof combines four exact additive geometric layers without floating-point arithmetic:

1. **Capped vertex dual** (`0.2737052876`): `y_v = min((a*r_v + h_v)/2, ((1 + b0)/2)*r_v)` preserves the full Eriksson integral on `[0, b0]` while lowering worst-case outside vertex charges from `0.925*r_q` to `0.750*r_q`, unlocking substantial blossom slack.
2. **Multi-slab 3-disc overlap sharpening** (`+0.0003842521`, `113,569` positive boxes): circular-arc monotonicity in `u = cos(theta)`, zero-inflation ball nesting in `s`, coupled monotonicity of `U(x, s)`, and disjoint multi-slab Cauchy-Schwarz tangent-half-plane inscribed trapezoids.
3. **Deterministic angular packing cap + finite-support 3rd-order Boros-Prekopa / Bonferroni** (`+0.0015633011`, `36/36` slices upgraded, `K in [5, 14]`): pairwise angular separation `>= 2*arcsin(b/2)` forces `N <= K(b) = floor(pi/arcsin(b/2)) - 1` deterministically on every realization, certifying `1 - N + c2*N*(N-1) - c3*N*(N-1)*(N-2) <= 1_{N=0}` (`c2, c3 >= 0`) on all integers `0 <= N <= K_hi`. `M2_lo` uses zero-inflation nested-ball `V_cut` shells (`m_vcut = 9`) and shrunk-circumference angular bands; `M3_hi` uses a 6-ordering `S^1`-wrap-guarded gap-split simplex with inclusion-exclusion and concentric disjoint sub-balls.
4. **Pairwise-disjoint single-linkage 3-vertex Edmonds odd-cut blossoms (`T_SL3`)** (`+0.0007578795`, `82,328` hot 3D cells + `5,632` tail 2D cells): separable odd-cut duals `z_T >= 0` satisfying all pairwise edge constraints (including two-blossom crossing edges) without modifying `y_v`, evaluated via a provably monotone 2D/3D union-area envelope.

Full self-contained mathematical proofs are in [`proof.tex`](proof.tex) and [`proof.pdf`](proof.pdf).

## Reproduce

Requires Python 3 (standard library only; zero third-party packages; verified on Python 3.12.13, Apple Silicon `arm64`, macOS 26.6.2).

```bash
python3 -B -O -I -S -W error certify_113a_blossom.py
python3 -B -W error audit_113a_blossom.py
```

### Verified Run Output (Apple Silicon `arm64`, single thread)

- Runtime: `143.65 s` real (`141.00 s` user, `1.50 s` sys; `141.04 s` certification + `2/2` positive controls + `15/15` label-matched negative controls under `-B -O -I -S -W error`)
- Peak RSS: `37.31 MB` (`37,306,368` bytes; `28.51 MB` peak memory footprint)
- Certified bound: `C_113a >= 0.27641072045034558830 > 2764/10000` (48,000-vertex 2D torus dual MC check: `0.2776617 +/- 0.000716`)
- Positive controls: `2/2` passed (`empty_geometry_guards`, `coarse_baseline_pass` non-vacuity baseline)
- Negative controls: `15/15` fault-isolated, label-matched planted-error controls rejected (`raise_target`, `two_blossom_crossing`, `overlapping_blossom`, `bad_a`, `bad_b0`, `neg_grid`, `flip_cut_sign`, `corrupt_f52_table`, `corrupt_f72_table`, `corrupt_f92_table`, `corrupt_asin_table`, `corrupt_cos_table`, `corrupt_packing_cap`, `corrupt_bonf3_poly`, `cos_sin_exact_gt_pi`)
- Independent adversarial audit (`audit_113a_blossom.py`): `0` violations under both `-B -W error` (`17.11 s`) and `-B -O -W error` (`16.90 s`) across `561` finite 2D clouds (`17,723` edges, `3,672` active both-positive two-blossom crossing edges), exact zero-slack integer half-power checks, exact witness rational SHA-256 verification, all `36` witness Bonferroni polynomials, and `48,000`-vertex 2D torus MC

## SHA-256 Digests

- `certify_113a_blossom.py`: `020739f4fc6f4a462926bc9cb21e6f796ea789716987713b916a0fd9c4347d60`
- `audit_113a_blossom.py`: `60e92cd2cc95359e0707c6b7cffbacc636e3386066add8d804d67945a976a557`
- `witness_113a_blossom.json`: `52aae26afdfe7422b682a488c2e30e1ae309f1765eb6d8b74ba243d1bb20d4ef`
- Exact rational `C_total_lo` string (`1111`-digit num / `1112`-digit den): `f68ab63fad802578d8a5d105207cfd646f79d3809c5c901a4fc4802d8effd1ba`

## Citation

BibTeX key: `[Tir2026-113a]`

```bibtex
@misc{Tir2026-113a,
  author = {Tiruviluamala, Nakul},
  title  = {A Zero-Float Third-Order Bonferroni and Edmonds 3-Vertex Blossom Lower Bound for the Planar Random Euclidean Minimum Matching Constant ($C_{113a} \ge 0.2764107204$)},
  year   = {2026},
  month  = dec,
  note   = {Self-contained zero-float certificate and proof, unrefereed}
}
```

## License

MIT License (see [`LICENSE`](LICENSE)).
