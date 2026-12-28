# Implementing IVC for iterated SHA-256

[Read the supplement](supplement.pdf) to *Incrementally Verifiable Computation in the Random Oracle Model*. The section and theorem numbers cited from the paper refer to the version that accompanies this release.

| Where to look | Contents |
| --- | --- |
| [Appendix A](measurements.tex) | Experimental setup, comparisons, measurements, assumptions and limitations |
| [Appendix B](protocol.tex) | Schedule, circuit, commitment, opening, parameter sets and soundness statement |
| [Proof and profile A1](proof.tex) | Proof of Theorem B.4 and the alternative parameters in Theorem B.33 |

The experiments use two SNARGs for iteration, our own and Flock. Both use space linear in the interval length. Section A.1 estimates the memory needed for the batching construction in Theorem 6.1 of the paper. The [cost model](../checks/README.md#protocol-calculations) gives 199 GiB at 65,536 steps both for `A-opt` and with the common message length of Section 6.

Theorem B.4 covers our SNARG in the IVC configurations in Table 15, up to 262,144 hashes, under the stated random oracle model and query budget. The runs at 1,048,576 hashes and the Flock comparisons are outside its scope.

## Build the PDF

From the repository root, run the following command with a TeX installation that includes latexmk, pdfLaTeX, biblatex and BibTeX.

```sh
(cd supplement && latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex)
```

The two figure PDFs and the [bibliography](references.bib) are included. The build uses no files from the paper's source tree.

## Match the paper to the experiments

The supplement tables and figures use the [original measurements](../results/README.md). Table numbers in the first column refer to the paper. See the [data guide](../results/README.md#reproducing-the-papers-tables) to regenerate the paper's tables.

| Paper | Data and interpretation |
| --- | --- |
| Tables 1 and 4 | Use the `suite` and `systems` runs. The paper includes the low-clock runs that the supplement excludes from Figure 2. Table 3 of the supplement explains the uncompressed Nova estimate. |
| Table 3 | Use the `compiler` runs in Table 8 of the supplement. Flock uses the cutoff of 4,096 hashes. Only our provers cap intervals at 8,192 hashes. |
| Tables 2 and 5–8 | Use the [follow-up experiments](../results/followup/README.md). They include direct proofs with our SNARG, recursive Flock and complete Flock publications. In particular, Table 8 of the paper and Table 8 of the supplement use different runs. |
| Table 9 | Use the `tradeoff` runs. See the cached rows of Table 4 in the supplement. |

In Table 2 of the supplement, our provers produce all 164 publications. Tables 5 and 6 of the paper instead time a single proof of the entire interval.

Run `python3 results/reproduce.py --pdf` from the repository root to regenerate both plots in `results/out/`. The [reference checks](../checks/README.md) cover both parameter profiles. The [circuit tests](../prover/hashchain/src/sha256_circuit/native/tests.rs) and [semantic checks](../prover/hashchain/src/sha256_circuit/native/tests/semantics.rs) check the identities in Lemma B.17.
