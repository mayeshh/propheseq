# PropheSeq

**Model-free detection-ceiling analysis for sequencing.** How reliably can a per-site
measurement (per-CpG methylation rate, hemimethylation rate, a strand asymmetry) be recovered
from noisy per-read observations — and how does that ceiling scale with coverage?

PropheSeq answers one question that saves months of wasted modeling:

> Is my model underperforming because the **model** is wrong, or because the **data** at this
> coverage simply can't support a better answer?

- **`r` low and flat across coverage** → *signal/information ceiling*. No model and no extra reads help.
- **`r` low but rising with coverage** → *data-limited*. Don't tune the model; sequence deeper.
- **`r` high** → the signal is there; a mediocre score is a *modeling shortfall*.

## Not a novel method — this is classical test theory, applied to sequencing

PropheSeq makes no claim to a new statistical method. It ports well-established
**Classical Test Theory (CTT)** to sequencing, treating each read at a site as one noisy "item"
measuring that site's latent state:

- **Split-half reliability** — split a site's reads into two halves, compute the statistic on each,
  correlate across sites → reliability `r`. (Classical split-half; Spearman 1910, Brown 1910.)
- **Attenuation / disattenuation bound** — a measurement of reliability `r` can correlate with the
  true value at most `√r`. This is a *hard ceiling on any model*. (Spearman 1904.)
- **Spearman-Brown prophecy formula** — convert half-coverage reliability to full coverage and
  extrapolate to any depth: `r_m = m·r / (1 + (m−1)·r)`. (Spearman 1910; Brown 1910.)

Optional extras, also standard:

- **Prevalence-from-noisy-calls correction** — recover a true rate from miscalled binary reads:
  `r_obs = q + π(1 − 2q)`, `q = 2ε(1 − ε)`. (Rogan & Gladen 1978, misclassification correction.)
- **Hui-Walter latent-class estimation** — combine two imperfect assays across populations with
  differing prevalence to estimate sensitivity/specificity without a gold standard. (Hui & Walter 1980.)

## Install

```bash
conda env create -f environment.yml
conda activate propheseq
pip install -e .
```

Runtime core depends only on **numpy / pandas / scipy**; plotting adds **matplotlib**
(seaborn styling used if present, not required); the CLI reads Parquet via **pyarrow**.

## Quickstart — Python

```python
import pandas as pd
from propheseq import calculate_ceiling, plot_ceiling_curve

# tidy per-read table: one row per (site, read) with a measured value
df = pd.read_parquet("preds.parquet")

result = calculate_ceiling(
    df,
    site_cols=["chromosome", "cpg_ref_pos"],
    read_col="read_name",
    value_col="p_hemi",                 # or: fwd_col=..., rev_col=... for an asymmetry
    coverages=[2, 5, 10, 20, 50],
)

print(result.sweep)                     # coverage, n_sites, r_half, r_full, ceiling [, ci_lo, ci_hi]
print("single-read reliability r1 =", result.r1)
print("reads/site for a 0.8 ceiling:", result.coverage_for_target(0.8))
print("reads are exchangeable:", result.fit.is_exchangeable())   # extrapolation trustworthy?

plot_ceiling_curve(result, target=0.8, save_path="ceiling_curve.png")
```

## Quickstart — CLI

```bash
propheseq --predictions preds.parquet --value-col p_hemi \
          --coverages 2 5 10 20 50 --plot ceiling_curve.png --target 0.8
```

## How to read the curve

The y-axis is the **reliability ceiling** `√r` — the maximum correlation *any* model can reach with
the true per-site value at that depth. The Spearman-Brown line extrapolates it; the annotation marks
how many reads/site you'd need for a target ceiling. Always check `result.fit.is_exchangeable()`:
if reads within a site aren't exchangeable, the extrapolation is not trustworthy (see below).

## Assumptions & limitations

- **Within-site read exchangeability.** CTT treats reads at a site as interchangeable noisy items.
  PropheSeq *tests* this: the Spearman-Brown model linearizes to a line through the origin, and a
  non-zero fitted intercept (`fit.is_exchangeable()` → `False`) flags a violation — e.g. strand or
  read-length structure — under which extrapolation should not be trusted.
- **Pearson reliability** assumes an approximately linear signal; heavy-tailed or saturating
  statistics may need care.
- **The bootstrap CI** covers site-sampling variance (which sites you observed), not systematic
  bias or model mis-specification.

## Development

```bash
pip install -e ".[all]"
pytest
```

Tests include a synthetic where reliability rises predictably with coverage and the Spearman-Brown
extrapolation from half-depth matches the measured value at 2× depth.

## References

- Spearman, C. (1904). The proof and measurement of association between two things. *Am. J. Psychol.*
- Spearman, C. (1910); Brown, W. (1910). Correlational/prophecy formulae (Spearman-Brown).
- Rogan, W. J., & Gladen, B. (1978). Estimating prevalence from the results of a screening test.
- Hui, S. L., & Walter, S. D. (1980). Estimating the error rates of diagnostic tests. *Biometrics.*
