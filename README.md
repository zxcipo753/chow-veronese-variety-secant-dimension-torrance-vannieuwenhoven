# Secant dimensions of Chow–Veronese varieties

Qian Peng and Peiwei Wu · December 30, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Exact verifier](verify.py) · [Checksums](SHA256SUMS.txt)

## Classification

Let $\lambda=(\lambda_1,\ldots,\lambda_s)$ be a partition of $d$ and let $X_\lambda\subset\mathbb P(S^d\mathbb C^n)$ consist of the classes of products $\prod_i L_i^{\lambda_i}$ of powers of linear forms. For all positive $n,d,r$, Theorem 1.1 gives

$$
\dim\sigma_r(X_\lambda)=\min\left\{r(1+s(n-1)),\binom{n+d-1}{d}\right\}-1
$$

with exactly the following exceptions.

| Partition | Conditions | Projective dimension |
|---|---|---|
| $(2)$ or $(1,1)$ | $r\ge2$ and $h=sr<n$ | $h(2n-h+1)/2-1$ |
| $(3)$ | $(n,r)=(5,7)$ | $33$ |
| $(4)$ | $(n,r)=(3,5),(4,9),(5,14)$ | $13,33,68$ in that order |
| $(2,1)$ | $(n,r)=(3,2),(4,3),(5,4)$ | $8,18,33$ in that order |

Here $n$ counts variables. This is [Torrance and Vannieuwenhoven, Conjecture 1.1 and Table 1](https://doi.org/10.1090/tran/8340), with their projective parameter equal to $n-1$. The companion preprint [Secants of Chow varieties of split forms and the quadratic exception](https://doi.org/10.5281/zenodo.25801263) treats $\lambda=(1^d)$. The paper includes the split argument and proves the classification for arbitrary multiplicities. Section 2 identifies the published base cases. No unrefereed preprint is a proof premise.

## A worked example

For $n=10$ and $\lambda=(2,2,2)$, a general tangent has affine dimension 28. At order 178 an ordinary restriction through a repeated factor loses 387 dimensions. Sections 1.1 and 14.4 recover the target $4984=3000+1624+360$ by differentiating twice to measure the space available for cofactors. At order 179 a cyclic group of order 59 certifies the first derivative image. The affine span fills all 5,005 dimensions.

## Reproduction

Use Python 3.9 or later with the standard library. From the repository directory run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

Assertions must be enabled. The program uses up to four worker processes. It needs no network access or external data. A successful run ends with

```text
REMAINING_OPEN_FORMATS = 0
PASS
```

Each fixed `seed` selects deterministic witness coordinates and hence explicit matrices. Rank is certified by exact modular elimination using integer arithmetic. One calculation uses an eight-element extension field. A nonzero minor gives a lower bound over the complex numbers by lifting its entries. Different characters may use different witnesses because finitely many nonempty open conditions on the same irreducible parameter space hold simultaneously. No probabilistic or Monte Carlo inference is involved.

The verifier checks finite rank witnesses, integer inequalities and coverage. The paper proves the specialization lemmas, the passage to characteristic zero and the estimates on infinite ranges. The program checks selected boundary examples of those estimates. It does not formalize the geometric proofs.

| Finite calculation | Result |
|---|---:|
| Mixed formats after the first reductions | 285 |
| Settled by the one-square recursion and by direct line tests | 100 and 5 |
| Formats in the last induction, including 22 smaller cases | 180 |
| Formats in the final group | 158 |
| Critical orders for those formats | 287 |
| Pairs and critical orders counted by partition | 458 and 817 |
| Cyclic jet certificates and character spaces | 90 and 9,180 |
| Largest jet block | 295 × 294 |
| Largest elimination | 2,925 rows |
| Unresolved formats | 0 |

To verify the distributed files, run `shasum -a 256 -c SHA256SUMS.txt` before rebuilding. To compile a separate copy of the paper, run

```sh
mkdir -p build
tectonic -X compile main.tex --outdir build
```

The paper and verification code are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
