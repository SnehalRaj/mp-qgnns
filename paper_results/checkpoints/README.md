# Trained models of the paper

Each file is a PyTorch checkpoint that the public models load as it is. `SHA256SUMS` lists the hash of
every file; check them with `shasum -a 256 -c SHA256SUMS` in this folder.

| Folder | Files | Paper | Use |
|---|---|---|---|
| `tsp_benchmark/` | `tsp{N}_bench_seed{s}.pt`, 33 files: N = 5 and 10 (seeds 42-51), 20 and 30 (42-46), 50 (43-45) | Fig. 2(c), Supp. Table 5, Supp. Note 5 | `run_tsp.py --eval-checkpoint`, `tsp_decoder.py cache --checkpoint`, `tsp_skolik_instances.py`. The decoder manifests in `../tsp_decoder/manifests/` give the same hashes. |
| `transfer_tsp5/` | `source_tsp5_s42.pt`, `source_tsp5_s43.pt` | Fig. 4(b), Supp. Note 6: the TSP-5 models that start the transfer regime | Load into `run_transfer.build(5)`. At N = 5 they give the recorded quantum gradient variance of the transferred arm. |
| `readout_tsp5/` | `qgnn_tsp5_seed{42,456,1024}.pt` | Supp. Table 10: the three TSP-5 models of the readout study | `run_readout_task.py --checkpoints paper_results/checkpoints/readout_tsp5` |
