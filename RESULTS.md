# Results

235 Shorts, 1 channel. Dev 145 (10×10 nested CV). Held out: H1 n=40, H2 n=50, extreme groups of length-residual hold, one look each, pre-registered.
Spearman ρ on length-residualised targets unless noted. Holm-adjusted. Predictions only, not review quality.

## Held out

| Target | Estimator | H1 | H2 |
|---|---|---|---|
| Drop moment, loss percentile (null 0.50) | LLM judge, 0-shot, text timeline | 0.65 | 0.66 |
| Hold 25→75 | LLM judge, mean of 2 | 0.56 | 0.63 |
| Hold 75→95 | RF, 9 features | 0.48 | 0.60 |
| Hold 0→25 | RF, 9 features | – | 0.56 |
| Rewatch tier | LLM judge, k-NN ≥ 0.75 | 0.43 | 0.27 |

H2: 5/5 pass, p ≤ 5e-4. Li et al. (ECCV 2024): 0.70 at n = 72,000, general test set, not one-to-one.

## Hazard ridge, within-video ρ (CV)

| Covariates | ρ |
|---|---|
| position, length | 0.28 |
| + payoff timeline | 0.43 |

| + simulated exits (21 agents), n=142 | base | with | Δ, 3 repeats | p |
|---|---|---|---|---|
| **curve shape** | 0.428 | **0.456** | +.025 +.028 +.029 | 6e-4 |
| drop moment | 0.642 | 0.647 | +.031 −.016 +.001 | 0.38 |
| hold 25→75 | 0.409 | 0.458 | +.110 −.021 +.056 | 1.6e-3, rejected (2/3) |

Permuted crowds: Δ −.003, max +.004 (300×). Deployed, n=235, mean-imputed, chosen post hoc: 0.448 → 0.476, 95 % CI of Δ [.015, .044]. Not held out.

## Null

| | |
|---|---|
| Overall hold | 0/19 recipes |
| Direct LLM verdict, strong/weak | 10/20 |
| Assembled curve vs length-only, MAE | −2 % H1, −4 % CV, −13 % H2 |
| Similar vs random exemplars, retention | Δ ≈ 0 |
| Raw video, larger LLM, model hints | Δ ≈ 0 |
| Likes, comments, shares | dropped |

## Case

`xlwjtSiVr5A`, own outcome withheld: predicted 18.8 s, 5.5 s. Observed loss percentile 1.00 (argmax 18.9 s), 0.84. n = 1.
