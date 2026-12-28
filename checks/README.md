# Reference checks

## Saved final proofs

From the repository root, run `python3 -IB scripts/run.py --fixtures` after [building the driver](../README.md#build-and-verify). The two binary files are data. Each is the final publication from a recorded run with 16,384 steps.

| Profile | File | Bytes |
| --- | --- | ---: |
| Main | [native-paired-bcgm-g20-16384.bin](native-paired-bcgm-g20-16384.bin) | 284,175 |
| A1 | [native-t128-16384.bin](native-t128-16384.bin) | 269,072 |

Both certify the same state. The final publication starts with a 32-byte state, then certificates for the first 8,192 hashes and the next 4,096. The verifier evaluates the last 4,096 hashes directly. At publication 61 the verifier still evaluates the whole prefix. The first certificate appears at publication 62.

[expected.json](expected.json) contains the reference values for all 20 combinations of profile and length accepted by `scripts/run.py`. For the 262,144-step runs, only the lengths were computed in advance. Their final and concatenated proof digests are observed regression targets, checked for agreement between cached and low-memory runs. The separate [1,048,576-step experiments](../results/followup/README.md) have no entry in this file.

- `presentation_sha256` hashes the final serialized publication.
- `publications_sha256` hashes the concatenation of all serialized publications in increasing order, without extra framing.
- `chain_hash`, where present, hashes the concatenation of the 32-byte states after each individual hash. It excludes the initial state.
- `negative_checks` counts the driver's final checks on altered inputs and proofs.

For an independent check of the last state, the following Python code should print `cff6a055443c520f3fe3b25c4a2e2bea7f1a5277cde9c99c8a91ad3325bf269f`.

```python
from hashlib import sha256

state = bytes(32)
for _ in range(16384):
    state = sha256(state).digest()
print(state.hex())
```

## Protocol calculations

Run these from `checks/` with Python 3.9 or later. The scripts use the standard library. Keep assertions enabled.

```sh
python3 -IB limb.py
python3 -IB limb_ext.py
python3 -IB limb_rabin.py
python3 -IB lengths.py
python3 -IB losses.py
python3 -IB cost_model.py
```

The limb scripts check the finite-field identities for the four-bit representation and the carry constraints. The lengths script computes certificate sizes from the plan tables. The losses script evaluates the formulas in the implemented argument's analysis using rational arithmetic. These are checks of individual calculations. They do not establish the soundness theorem.

The cost model estimates the resources needed for the batching construction in Section 6. The [experiments](../results/README.md) use different SNARGs. For the estimate of about 200 GiB in Section 8, the model assumes 22,573 AND gates per SHA-256 compression. The `A-opt` prover incorporates XOR and negation into affine forms.

At 65,536 steps the model estimates a peak of 199 GiB. It repeats the calculation using the common padded length of Section 6, with zero padding stored implicitly. The peak is unchanged. This check isolates the memory estimate from the unproved extension of Lemma 6.5 to unequal message lengths in `A-opt`. Run `python3 -IB cost_model.py --json FILE` for the gate counts and the result in bytes under `common_padding_check`.

## Circuit and serialization tests

The [native circuit tests](../prover/hashchain/src/sha256_circuit/native/tests.rs) cover row layout, dependencies, honest trace evaluation, changes to individual cells and consistency of the compiled machine. The [semantic checks](../prover/hashchain/src/sha256_circuit/native/tests/semantics.rs) compare the compiled word equations with a SHA-256 reference.

The C++ source under `parity/` is used only for the optional cross-language comparison of small protocol fixtures. The reference implements the quartic field. Run `PARITY=1 sh scripts/test.sh` from the root to build this reference with a C++17 compiler and execute the corresponding Rust test.
