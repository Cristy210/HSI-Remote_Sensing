# Julia K-Affine spaces (KAS)

This page documents the Julia implementation of the **K-Affine Spaces (KAS)** algorithm.

Source code lives in `KAS_Julia/kas.jl`

- **Module:** `KSS`
- **Exports:** `fit`, `fit_predict`, `fit!`, `predict`, `KASResult`

## Quickstart

### Fit + get labels

```julia
# From the repository root:
include("KAS_Julia/kas.jl")
using .KAS

# X is D×N (each column is a point)
# d is a length-K vector of affine space dimensions
labels = fit_predict(X, d; maxiters=100)
```

## Example usage

The following Pluto notebook shows an example of running the KAS algorithm on the Pavia dataset.

👉 [KSS Implementation - Julia (HTML)](KAS_Julia/KAS_Pavia.html)