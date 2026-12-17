# TSP benchmark records

The reported method uses beam width 2,000 and five starts: `round(i*N/5)`, for `i = 0,...,4`.
Partial paths accumulate edge log-probabilities. Final selection adds the closing edge and maximises the model score across starts.
Coordinates enter only the tour-length calculation. Each model forward pass uses an ordered batch of 128 graphs.

`config.json` gives the settings and the original freeze hashes.
`tspN-test.json` contains the primary method's per-instance ratios and seed means.
`tspN-val.json` contains its validation seed means; the source records omit validation arrays.
The SD uses the seed means and the sample denominator (`ddof=1`).
`manifests/` records the checkpoint, split and prediction-cache hashes, with the original cache parity checks.
`SHA256SUMS.json` checks every exported JSON file. The export keeps the source hashes of the authors' research code.

Run `python experiments/tsp_decoder.py verify-records` to check the arrays, means, SDs and file hashes.
This command verifies stored records. Run `cache` and `evaluate --verify-paper` to test predictions from a checkpoint.

## Assets

The trained checkpoints, the prediction caches and the original TSP-30 and TSP-50 split files are not in this repository.
They are available from the authors on request until the archive DOI exists.
The manifests give their expected names and SHA-256 hashes.

These commands need the trained checkpoints:

| Command | What it needs |
|---|---|
| `tsp_decoder.py cache --checkpoint <file>`, then `evaluate --verify-paper` | a paper checkpoint, to replay a recorded seed |
| `run_tsp.py --eval-checkpoint <file>` | a checkpoint; one you train with `run_tsp.py` also works |
| `run_readout_task.py --checkpoints <dir>` | the three TSP-5 checkpoints of Supp. Table 10; without the flag the script trains them (3.7 h) |
| `run_qm9.py --eval-checkpoint <file>`, `check_equivariance.py --checkpoint <file>` | a checkpoint; one you train yourself also works |

A hash-matched replay at TSP-30 or TSP-50 also needs the original split file.
Use `cache --reference-manifest paper_results/tsp_decoder/manifests/tsp50/seed43-test.json` to check supplied assets before inference.
`verify-records` and every other command need none of these files.

`experiments/generate_tsp.py` generates the same seeded coordinate sequence.
It writes the requested prefix of each split, so its file hash can differ from the larger source file.
`experiments/run_tsp.py` can train from these splits. Retraining need not reproduce the exact recorded checkpoint.

The TSP-50 seed-43 record has mean ratio `1.131254191189407`.
Its cache manifest records a single-start parity mean of `1.2045705917882892`.
These values document the cluster run. They do not certify a fresh replay in this checkout.
