# Secant dimensions of Chow–Veronese varieties

Qian Peng and Peiwei Wu · December 30, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

Version 1.0.3 · [Zenodo record for all versions](https://doi.org/10.5281/zenodo.25808505)

[LaTeX source](main.tex) · [Exact verifier](verify.py) · [Releases](https://github.com/zxcipo753/chow-veronese-variety-secant-dimension-torrance-vannieuwenhoven/releases)

The complete release archive includes `main.pdf` and `SHA256SUMS.txt`. A source-only checkout may omit both files. The verifier runs independently of them.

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

Here $n$ counts variables. This is [Torrance and Vannieuwenhoven, Conjecture 1.1 and Table 1](https://doi.org/10.1090/tran/8340), with their projective parameter equal to $n-1$. For a list containing at least two distinct partitions of the same degree and length, Corollary 15.1 gives the same expected dimension for the join.

## Relation to the split case

The companion [Secants of Chow varieties of split forms and the quadratic exception](https://doi.org/10.5281/zenodo.25801263) treats $\lambda=(1^d)$. Its [archived text on Zenodo (v1.0.0)](https://doi.org/10.5281/zenodo.25801264) contains the full linear group insertion bounds and the twelve cuts used here in Section 11. The [GitHub revision (v1.0.1)](https://github.com/zxcipo753/chow-variety-secant-dimension-arrondo-bernardi/blob/9a49e92cb281478abac717d04243cdf93f810990/main.tex) uses ten cuts. Its Lemma 2.1 allows prescribed multiplicities and its Lemma 2.3 sharpens the insertion estimate in terms of the intersection dimension.

Here Section 6 also treats the hyperplane stabilizer under a surjectivity hypothesis. The paper proves the results it uses from the companion and includes the finite split verification. Section 2 identifies the published base cases. No unrefereed preprint is a proof premise.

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

Each fixed `seed` selects deterministic witness coordinates and hence explicit matrices. Rank is certified by exact modular elimination using integer arithmetic. One calculation uses an eight-element extension field. A nonzero minor gives a lower bound over the complex numbers by lifting the polynomial generators. For the extension field, the lift uses an indeterminate followed by a complex specialization. Different characters may use different witnesses because finitely many nonempty open conditions on the same irreducible parameter space hold simultaneously. No probabilistic or Monte Carlo inference is involved.

The verifier checks finite rank witnesses, integer inequalities and coverage. The paper proves the specialization lemmas, the passage to characteristic zero and the estimates on infinite ranges. The program checks selected boundary examples of those estimates. For joins, it checks the common line certificates needed in the three four-variable formats with more than one partition among the direct tests. The proof explains why the bounds apply to every list of partitions of the prescribed length.

| Finite calculation | Result |
|---|---:|
| Mixed formats after the first reductions | 285 |
| Settled by the one-square recursion and by direct line tests | 100 and 5 |
| Formats in the last induction, including 22 smaller cases | 180 |
| Formats in the final group | 158 |
| Critical orders for those formats | 287 |
| Pairs and critical orders counted by partition | 458 and 817 |
| Cyclic jet certificates and character spaces | 90 and 9,180 |
| Largest cyclic character block in the jet tests | 295 × 294 |
| Auxiliary jet test without characters | 462 × 460 |
| Rows per character in the two split product tests | 1,456 |
| Largest elimination | 2,925 rows |
| Unresolved formats | 0 |

In the complete release archive, verify the distributed files with `shasum -a 256 -c SHA256SUMS.txt` before rebuilding. Skip the checksum step in a source-only checkout without the manifest. To compile a separate copy of the paper, run

```sh
mkdir -p build
tectonic -X compile main.tex --outdir build
```

## Formalization

A companion Lean 4 archive (`chow-veronese-variety-secant-dimension-torrance-vannieuwenhoven-lean4-v103.tar.gz`, namespace `CV`) is distributed with release `v1.0.3` under Lean `4.35.0` and Mathlib revision `56a00585` (`56a005855ea17e0b0958f73ec801ae140b0a1679`). It comprises 255 proof modules, 2,127 named declarations, 1,292 named theorems, and 121 kernel-checked evaluation minors, with 33,065 declarations checked via `lean4export 3.1.0`, `nanoda`, and Lean kernel replay.

The archive proves 8 of the 13 numbered results (`lem:critical`, `thm:plane`, `lem:rays`, `cor:ternary`, `lem:cofactor`, `lem:insert`, `cor:room`, and `prop:finalcut`) and 2 of the 3 unnumbered lemmas (interpolation for prescribed types and combining the two images). The remaining five numbered results and *Tangents with a common product* remain open in full generality; across restricted ranges the library covers all nonsplit lengths $s<d$ for $d\ge 5$ and $n\ge 44$, all joins of at least two distinct types for $n\ge 98$, and multiple quartic, cubic, and four-variable critical regimes, leaving 166 critical two-part quartic pairs ($s=2$, $14\le n\le 97$), 329 critical mixed quartic pairs of type $(2,1,1)$ ($14\le n\le 179$), critical cubic powers for $n\ge 12$, $(n,d,s,r)=(4,11,4,28)$ and its mixed join, and split forms outside the verified low-dimensional formats. Both `affineDim` and `projDim` use transcendence degree, and the parameter spaces of Lemma 6.1 and Corollary 6.2 use the rank-open family interface of `CV/Families.lean`; see `SCOPE.md` inside the archive for the full theorem-by-theorem inventory.

Because the Lean archive unpacks directly into its target directory, extract it into a dedicated subdirectory before verifying its checksums and running all 14 offline Python audit scripts:

```sh
mkdir -p lean4 && tar -xzf chow-veronese-variety-secant-dimension-torrance-vannieuwenhoven-lean4-v103.tar.gz -C lean4 && (cd lean4 && sha256sum -c SHA256SUMS && for s in *.py; do python3 -W error -IB "$s" && python3 -W error -IBO "$s"; done)
```

Note that `verify.py` in this repository checks assertions and must be run with `OMP_NUM_THREADS=1 python3 -I -B -W error verify.py` (without `-O`).

## Changes in 1.0.1

- Section 1.2 gives the invariant-cone bounds for arbitrary multiplicities. Sections 4, 6 and 11 identify which arguments come from the split companion.
- Section 6 shows that the uniform propagation test from four variables applies from degree 378.
- Section 14.4 separates the floor and ceiling counts at $(11,14,12)$. The verifier checks both allocations and the codimension before the last insertion.
- The proof gives the dimension of joins with different partitions of a common length. The classification and defect table of Theorem 1.1 are unchanged.

The paper and verification code are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Version note

Version `1.0.2` (preserving the original first-release date December 30, 2026) unifies the common-factor specialization and residual-subspace arguments and polishes the exposition while leaving every formal theorem statement and `verify.py` unchanged.

Version `1.0.3` (preserving the original first-release date December 30, 2026) adds the companion Lean 4 archive (`chow-veronese-variety-secant-dimension-torrance-vannieuwenhoven-lean4-v103.tar.gz`) and documents its verified scope and verification commands while leaving all formal theorem statements and `verify.py` unchanged.
