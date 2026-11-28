# 100k Iterations, Canonical Mixture

Run completed 2026-09-09 15:25 (16h50m wall clock, RTX 5070 Ti, ~575 ms/iter, 27.9% MFU).

## Configuration

Trained from scratch on the Sep 8 corpus rebuild (commit `f3cf42d`), work-level split,
`canonical` mixture at `--max-weight 10`.

```bash
python src/train_latin.py --init scratch --n_loops 3 --max_iters 100000
```

| | |
|---|---|
| Parameters | 31.78M — 8 layers, 8 heads (4 KV), 512 embd, `n_loops=3` (effective depth 24) |
| Data | 142.9M train / 15.5M val tokens, 16k vocab |
| Batch | 12 × 512 ctx × 4 grad-accum = 24,576 tokens/iter (2.458B total) |
| Optimizer | Muon (23.6M params) + fused AdamW (8.2M), WSD schedule |
| `loop_loss_weighting` | `linear` (the June run used `uniform`) |

Final training-loop report at iter 100,000: train 3.7994, val 4.0926 final-readout.

## Evaluation

Both checkpoints scored by `evaluate.py` on the **same** validation set
(`src/gpt_data_latin`, seed 1337, 200 batches, 1,638,400 tokens):

| Checkpoint | Final-readout CE | 95% CI | PPL | bits/byte |
|---|---|---|---|---|
| `eval_new_100k.json` — this run, iter 100,000 | **4.1065** | 4.0865–4.1264 | 60.73 | 1.3539 |
| `eval_june_98500.json` — prior run, iter 98,500 | 4.1401 | 4.1072–4.1736 | 62.81 | 1.3649 |

The README's headline 3.68 for the June checkpoint was measured against the *previous*
corpus build's validation set and is not comparable to either number above — the Sep 8
rebuild regenerated `val.bin`. Measured against today's validation set, the June
checkpoint scores 4.1401.

Caveat in the older model's favour: the Sep 8 rebuild redrew the work-level split, so
works now in validation may have been in the June run's training data. That would flatter
`june-98.5k`, and it still scores worse.

## Samples

`samples_caesar.txt`, `samples_virgil.txt`, `samples_biblical.txt`, `samples_spqr.txt` —
three samples each, generated from `ckpt_best.pt`. The exact command is in each file header.

All four use `--repetition_penalty 1.15`. At the default of 1.0 the model reliably falls
into repetition loops (`species eorum quattuor.` ×20, `et benedixit ea.` ×15). The same
failure is visible in the older `samples_caesar.txt` under
`Larger Corpus, 75k Iterations Results/`, so it is a standing property of the model rather
than something this run introduced.
