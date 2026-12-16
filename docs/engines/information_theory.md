# Engine 27 — Information Theory Engine (`information_theory`)

## Problem solved
Quantify uncertainty, dependence and directed information flow in data: entropies, (conditional)
mutual information, divergences, information gain, transfer entropy with significance testing,
information-transfer networks and partial information decomposition — with explicit warnings about
estimator bias and sample size.

## Scientific & mathematical foundations
- Shannon entropy `H(X) = −Σ p log p`; joint and conditional entropies; `I(X;Y) = H(X) + H(Y) − H(X,Y)`;
  `I(X;Y|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z)`; variation of information.
- Estimators: plug-in (maximum likelihood, biased low for entropy) and Miller–Madow
  `Ĥ + (K̂ − 1)/(2N)`; Kraskov–Stögbauer–Grassberger kNN estimator (algorithm 1, max-norm) for
  continuous variables: `I = ψ(k) + ψ(N) − ⟨ψ(n_x+1) + ψ(n_y+1)⟩`.
- KL divergence, Jensen–Shannon divergence/distance, total variation and Hellinger distance.
- Information gain `IG = I(feature; target)` and gain ratio `IG / H(feature)`.
- Transfer entropy (Schreiber 2000): `TE_{X→Y} = I(Y_{t+1}; X^{(l)}_{t+1−u} | Y^{(k)}_t)` with target
  history `k`, source history `l` and delay `u`, plug-in estimation; significance by surrogate
  sources (random shuffle or circular shift), `p = (1 + #{TE_null ≥ TE})/(1 + n_perm)`; effective TE
  subtracts the surrogate mean.
- Networks: all ordered pairs, permutation p-values, Benjamini–Hochberg FDR control.
- Partial information decomposition (Williams & Beer 2010): redundancy
  `I_min = Σ_t p(t) min_i I_spec(t; S_i)`, unique and synergistic information for two sources.

## Algorithms
| id | backend | status |
|---|---|---|
| `entropy` | numpy (plug-in / Miller–Madow) | implemented |
| `information_measures` | numpy | implemented |
| `divergence` | numpy | implemented |
| `information_gain` | numpy | implemented |
| `mutual_information_ksg` | scipy cKDTree | implemented |
| `transfer_entropy` | numpy + surrogates | implemented |
| `transfer_entropy_network` | numpy + BH | implemented |
| `partial_information_decomposition` | numpy (I_min) | implemented |

## Package integrations
numpy and scipy only. dit, IDTxl, pyinform and JIDT are planned/optional adapters.

## Inputs
Samples as lists of labels or numbers. Numeric non-integer data must be discretized with
`discretize="uniform"` (equal-width) or `"quantile"` (equal-frequency) and `bins`. `base` selects bits
(2), nats (`"e"`) or hartleys (10). TE inputs: `source`, `target`, `k`, `source_history`, `delay`,
`n_permutations`, `surrogate`.

## Output interpretation
All information quantities are reported in the chosen `unit`. A warning and a failed `warning`-level
check appear when `n < 10 × (number of joint states)`. TE p-values have resolution `1/(1+n_perm)`: with
BH correction over many pairs, use enough permutations (≥ 200 for ~6 pairs). TE and MI are measures of
statistical dependence / predictive information, not causation.

## Assumptions
i.i.d. samples (entropy/MI) or stationarity (TE); discretization choices matter and are reported;
KSG assumes continuous densities (ties are broken with tiny seeded jitter).

## Computational complexity
Plug-in measures O(n log n); KSG O(n log n) with KD-trees; TE O(n_perm · n log n); network
O(m² · n_perm · n log n) for m series (≤ 20).

## Known limitations
Plug-in estimators are biased for undersampled state spaces; TE is discrete only (no KSG-TE);
bivariate TE networks include indirect and common-driver links; I_min can overstate redundancy.

## Example use cases
- Rank features by information gain for a categorical outcome.
- Test whether one neuron's spike train carries predictive information about another.
- Separate synergistic from redundant encoding of a stimulus by two sources.

```json
{"engine_id": "information_theory", "algorithm_id": "transfer_entropy", "seed": 0,
 "inputs": {"source": [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
            "target": [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0]},
 "parameters": {"k": 1, "source_history": 1, "delay": 1, "n_permutations": 200}}
```

## Validation benchmark
Fair-coin entropy = 1 bit exactly (probabilities) and within 0.01 from 20 000 samples; MI of independent
4-state variables < 0.01 bits, MI of a copy = 2 bits; KSG MI of a bivariate Gaussian with ρ = 0.8 within
0.05 nats of `−½ ln(1−ρ²)`; TE detects `y_t = x_{t−1}` (with 10% flips) with p < 0.02 and not the reverse;
the TE network recovers only x→y; PID of XOR = 1 bit synergy and of a copied source = 1 bit redundancy
(`tests/engines/test_information_theory.py`).

## Implementation status
Implemented: all algorithms above. Planned: KSG transfer entropy, multivariate/conditional TE network
inference (IDTxl), alternative PID measures (BROJA, I_ccs), NSB/Chao–Shen estimators, dit adapter.
