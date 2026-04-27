# Iteration 000 — onboarding smoketest (cifar10_baseline, 1 epoch)
Date: 2026-04-27 17:27 | GPU: 0 | Duration: ~1m21s (1 epoch, 36.7s train + setup)

## 1. Hypothesis
This iter is the onboarding smoketest that the framework auto-runs to verify
the train→checkpoint→analyze pipeline end-to-end. It was launched with
`EPOCHS_OVERRIDE=1` against `configs/cifar10_resnet34.yaml` (standard aug, SGD
0.1, cosine, wd=5e-4, seed=42). The intended ablation cell for this config is
**Cell B (+std aug)**, but with epochs=1 it cannot represent that cell.
Hypothesis: the pipeline runs cleanly and records metrics, history, and a
checkpoint that downstream viz scripts can consume.

## 2. Falsification criterion
Falsified if any of: training crashed, no `final.pth` produced, history.json
empty, viz scripts can't load the checkpoint, or test_acc at epoch 0 is at
chance (≈0.10) — which would indicate a broken data pipeline. Note: this run
is **not** a falsification target for any ablation cell — its 1-epoch metric
is uninformative for verdicts about A vs B vs C.

## 3. Changes made
None. First training launched after `first_launch_setup.sh` non-interactive
onboarding:
- `state/.env` written (PYTHON=/usr/bin/python3, AUTORES_DATA_ROOT=./data,
  WANDB_PROJECT=agentic-research-cifar10-demo, AUTORES_GIT_AUTOPUSH=1)
- CIFAR-10 downloaded to `./data/cifar-10-python.tar.gz` (170 MB)
- `EPOCHS_OVERRIDE=1` applied by the launcher (smoketest path)

Config used (verbatim from baseline YAML):
```yaml
data: {augmentation: standard, batch_size: 128, num_workers: 4}
model: {arch: resnet34, num_classes: 10}
training: {optimizer: sgd, lr: 0.1, momentum: 0.9, weight_decay: 5.0e-4,
           nesterov: true, scheduler: cosine, epochs: 60 → 1 (override)}
seed: 42
```

## 4. Results
| Metric | Cell A (baseline) | Best so far | This run | Δ vs best | Δ vs A |
|---|---|---|---|---|---|
| test_acc  | — (TBD)  | — | 0.2663  | n/a | n/a |
| test_loss | — (TBD)  | — | 1.9188  | n/a | n/a |
| train_acc | — | — | 0.1926  | — | — |
| train_loss| — | — | 2.3419  | — | — |
| epochs run| — | — | 1 / 60   | — | — |

run_dir: `runs/cifar10_baseline/`
checkpoint: `runs/cifar10_baseline/final.pth` (best_acc=0.2663 @ epoch 0)
wandb: https://wandb.ai/xiaxueshan1003-nagoya-univ-/agentic-research-cifar10-demo/runs/zf52zlw9

The 0.27 acc after 1 epoch is roughly what an undertrained ResNet-34 produces
on CIFAR-10 — well above chance (0.10), well below baseline target (0.94).
This says the data + model + loss + optimizer wiring is correct, nothing
more.

## 5. Visualization evidence

Artifacts: `figs/iter_000/{tsne.png, cam.png, per_class.csv}` — generated from
`runs/cifar10_baseline/final.pth` (1-epoch checkpoint). `best.pth` was a
zero-byte placeholder at viz time because iter 001's training had already
re-opened that path; final.pth is the authoritative iter-0 checkpoint.

**Per-class accuracy (1000 test images / class)** — overall 0.2663:

| class | acc | class | acc |
|---|---|---|---|
| automobile | **0.558** | dog        | 0.262 |
| deer       | 0.423      | ship       | 0.159 |
| frog       | 0.402      | truck      | 0.179 |
| horse      | 0.388      | bird       | **0.004** |
| airplane   | 0.288      | cat        | **0.000** |

The expectation that "no class at 0.0" was falsified: after 1 epoch the model
collapses on `cat` (0/1000) and nearly collapses on `bird` (4/1000) while
already discriminating vehicles (auto/truck/ship) and ungulates (deer/horse)
— the textbook "1-epoch CIFAR" pattern. Vehicles win because their
backgrounds (sky, road) are more uniform than the noisy natural-scene
backgrounds of bird/cat.

**t-SNE (`tsne.png`, 1000 samples, perplexity=30)**: classes are barely
separable. Vehicle classes (automobile/truck/ship) form a loose cluster
distinct from animal classes, but bird/cat/dog/deer overlap heavily — matches
the per-class collapse on bird and cat.

**Grad-CAM (`cam.png`, 8 random test images)**: attention maps are diffuse
and frequently centered on background patches rather than the object — the
model has not yet learned object-localized features. This is expected at
1 epoch and not a bug signal.

Net signal from viz: pipeline is working (features extract, CAM hooks fire,
data labels match indices); model is severely undertrained, as designed for
a smoketest. The bird/cat collapse is the single concrete artifact worth
remembering — it is the canonical hard pair for early CIFAR-10 training and
a sanity beacon for future iterations: any properly trained model should
push both classes well above 0.5.

## 6. Verdict
**Noise** — the run is a 1-epoch smoketest (EPOCHS_OVERRIDE=1), not a
representative training of the standard-aug baseline. Pipeline validated
end-to-end (data download, training loop, checkpoint, history, wandb). The
0.2663 metric is uninformative for the ablation matrix and must NOT be
treated as Cell B's number. The real Cell B run is iter 001 (currently
running, 60 epochs, same config).

## 7. Decision
- Discard this metric for matrix purposes (do NOT fill Cell B with 0.2663).
- Keep the run dir / checkpoint as a viz-pipeline witness.
- Cell A (bare baseline, augmentation=none) still has no number → must be
  scheduled by a future iter using `configs/ablation/no_aug.yaml`.
- Cell B (standard aug) will be filled by iter 001's 60-epoch run.

## 8. Next hypothesis
Already in flight as iter 001: same config (`cifar10_resnet34.yaml`, Cell B
+std aug), full 60 epochs. Single delta vs this iter is `epochs: 1 → 60`,
which is not a real ablation move — it just promotes the smoketest to a real
training. The true single-axis ablation against Cell B begins at iter 002,
where `data.augmentation: standard → none` will fill Cell A (the bare floor
that program.md §Required ablation strategy demands first).
