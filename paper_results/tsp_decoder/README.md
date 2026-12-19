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

The prediction caches are not in this repository; `tsp_decoder.py cache` rebuilds them from a checkpoint.
The trained checkpoints are in `paper_results/checkpoints/tsp_benchmark/`.
The manifests give their names and SHA-256 hashes.

These commands need the trained checkpoints:

| Command | What it needs |
|---|---|
| `tsp_decoder.py cache --checkpoint <file>`, then `evaluate --verify-paper` | a paper checkpoint, to replay a recorded seed |
| `run_tsp.py --eval-checkpoint <file>` | a checkpoint; one you train with `run_tsp.py` also works |
| `run_readout_task.py --checkpoints paper_results/checkpoints/readout_tsp5` | the three TSP-5 checkpoints of Supp. Table 10; without the flag the script trains them (3.7 h) |
| `run_qm9.py --eval-checkpoint <file>`, `check_equivariance.py --checkpoint <file>` | a checkpoint; one you train yourself also works |

A hash-matched replay also needs the original split file.
`python experiments/generate_tsp.py --paper-sizes --splits val test` rebuilds the val and test files of all five N, TSP-30 and TSP-50 included.
It compares each file with the `split_file_sha256` of the manifests and prints PASS or FAIL.
A PASS means that the file equals the original file byte for byte.
The command needs elkai 2.0.1 and numpy 2. It takes about an hour on one laptop core, most of it at N = 50.
Use `cache --reference-manifest paper_results/tsp_decoder/manifests/tsp50/seed43-test.json` to check supplied assets before inference.
`verify-records` and every other command need none of these files.

The original files hold 2,000 val instances at N = 5 and 10, 5,000 at N = 20, 30 and 50, and 10,000 test instances at every N.
The decoder scores the first 2,000 instances of each file.
Without `--paper-sizes`, `generate_tsp.py` writes 2,000 val and 2,000 test instances.
These are the first instances of the original files, but the files are shorter, so their hashes differ.
`experiments/check_tsp_splits.py` checks the test files against the manifests.
At N ≤ 10 it also compares the reference lengths with an exact Held-Karp solver.
Its PASS or FAIL covers the 2,000 scored instances; a note reports the whole file.
At N = 5 and 10 every scored reference tour is optimal.
In the whole TSP-10 test file, one reference tour (instance 6545, not scored) is 0.15% longer than the optimum.
`experiments/run_tsp.py` can train from these splits. Retraining need not reproduce the exact recorded checkpoint.

The TSP-50 seed-43 record has mean ratio `1.131254191189407`.
Its cache manifest records a single-start parity mean of `1.2045705917882892`.
These values document the cluster run. They do not certify a fresh replay in this checkout.
