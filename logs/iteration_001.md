# Iteration 001 — Cell B 60-ep run died after 4 epochs (cifar10_baseline)
Date: 2026-04-27 17:39 → 17:57 (driver-reported finish; actual training stopped ~17:41) | GPU: 0 | Duration: ~2 min of training, then ~16 min of silent idle before driver gave up

## 1. Hypothesis
Promote iter 000's 1-epoch smoketest to a real Cell B run: same config
(`configs/cifar10_resnet34.yaml`, `data.augmentation=standard`, sgd 0.1,
cosine, wd=5e-4, seed=42) trained for the full 60 epochs, expected to land
near the program.md baseline target acc ≥ 0.94 and provide the first
legitimate Cell B number for the ablation matrix.

## 2. Falsification criterion
Falsified if test_acc < 0.92 after 60 epochs (would imply config or pipeline
regression vs the well-known ResNet-34 + standard-aug CIFAR-10 baseline), or
if training crashes / produces no usable `final.pth`.

## 3. Changes made
None to code or YAML. Only delta vs iter 000 was the launcher path:
`EPOCHS_OVERRIDE=1` removed (no longer the smoketest), so the YAML's
`training.epochs: 60` took effect. No git diff associated with this iter.

## 4. Results
| Metric | Cell A (baseline) | Best so far | This run | Δ vs best | Δ vs A |
|---|---|---|---|---|---|
| test_acc       | — (TBD)  | — | **0.5956** (partial, ep 3/60) | n/a | n/a |
| test_loss      | — (TBD)  | — | 1.1391 (ep 3/60) | n/a | n/a |
| train_acc      | — | — | 0.5403 (ep 3/60) | — | — |
| train_loss     | — | — | 1.2628 (ep 3/60) | — | — |
| epochs run     | — | — | **4 / 60** (ep 0–3 logged, then process died silently) | — | — |
| ckpt best_acc  | — | — | **0.2663** (stale — `final.pth` still holds iter 000's 1-epoch checkpoint; iter 001 never overwrote it) | — | — |

run_dir: `runs/cifar10_baseline/` (shared with iter 000; iter 001 did NOT
produce a new `final.pth`).
checkpoint: `runs/cifar10_baseline/final.pth` (mtime 17:28 — iter 000's
artifact, `best_acc=0.2663 @ epoch 0`).
`runs/cifar10_baseline/best.pth`: zero-byte placeholder created by iter 001
at 17:41 and never written to.
wandb: https://wandb.ai/xiaxueshan1003-nagoya-univ-/agentic-research-cifar10-demo/runs/w6ugfrry
(local `.wandb` file is only 7 bytes — wandb sync was never called either,
matching the partial-run hypothesis).

The four epochs that did run show the expected early-CIFAR trajectory:
ep 0 test_acc 0.2683 → ep 1 0.3919 → ep 2 0.4889 → ep 3 0.5956. Slope is
healthy and on-pace for ≥ 0.94 by epoch 60 — the run was on track when it
died.

## 5. Visualization evidence

Artifacts: `figs/iter_001/{tsne.png, cam.png, per_class.csv}` — generated
from `runs/cifar10_baseline/final.pth`, but that checkpoint is **iter 000's**
1-epoch model (iter 001 produced no new checkpoint). The viz output is
therefore a duplicate of `figs/iter_000/` and tells us nothing about iter
001's partial 4-epoch state. They are kept only to satisfy the mandatory-viz
contract; do not interpret them as iter-001 evidence.

Per-class accuracy from `figs/iter_001/per_class.csv` (overall 0.2663 — same
as iter 000 by construction): vehicles dominate (automobile ≈ 0.56), bird/cat
collapse (≈ 0.00). t-SNE: minimal class separation. Grad-CAM: diffuse
attention. All identical to iter 000 because the underlying weights are
identical — this is the bug signal, not a finding.

## 6. Verdict
**Bug** — training process died silently after epoch 3 / 60 (last log line
in `logs/exp_001_cifar10_baseline.log` is the ep 3 epoch summary at ~17:41).
The driver/launcher did not detect the dead trainer and waited ~16 min
before marking the iter `completed` at 17:57:14 with the assumption that
`final.pth` was iter 001's. It was not. No usable iter-001 metric exists,
and `0.2663` in `state/iterations.tsv`'s `best_metric` column would be a
false attribution to Cell B if recorded — the cell remains empty in the
matrix.

Likely root causes to investigate next loop tick:
- OOM / process kill: there were `No GPU with free mem >= 24000 MB` and
  `>= 15000 MB` messages in `logs/driver.log` at 17:52 and 17:56, suggesting
  GPU 0 was busy with *something* during iter 001's window (possibly a
  competing process or this very training before it died, but no torch error
  was logged).
- Disk / output-path race: `best.pth` got truncated to 0 bytes at 17:41,
  consistent with an `open(... "wb")` happening just before the process
  exited without writing anything.
- The training script's stdout buffering may have hidden a late traceback —
  the log ends mid-training with no exit message. Recommend re-running with
  `python -u` or PYTHONUNBUFFERED=1 wrapper in `run_experiment.sh`, and
  checking `dmesg` / kernel OOM killer logs.

## 7. Decision
- **Discard** iter 001's metric. Do **not** fill Cell B with 0.2663 or with
  the partial 0.5956 — neither represents a 60-epoch training.
- **Preserve** the dead run dir for forensics; do not delete `final.pth`
  (still iter 000's witness) or the empty `best.pth`.
- **Re-launch** Cell B (same YAML, 60 epochs) at the next loop tick. Before
  re-launching, verify GPU 0 is free (`nvidia-smi`) and ensure the launcher
  fails loudly when training exits non-zero.
- Cell A (bare baseline, augmentation=none) still has no number → still owed
  by a future iter using `configs/ablation/no_aug.yaml`.

## 8. Next hypothesis
Single-axis delta: re-run **the same** Cell B config with no YAML changes,
hypothesizing that iter 001's failure was infrastructure (GPU contention or
silent process kill), not a config bug. Falsified if the second attempt also
dies before epoch 60 — at that point investigate the train script
itself rather than the environment. Once Cell B is anchored, iter 003 should
flip `data.augmentation: standard → none` to fill Cell A.
