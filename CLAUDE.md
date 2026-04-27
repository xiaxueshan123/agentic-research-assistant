# Working Memory · template

> Long-term scratchpad the framework reloads on every iteration. The agent
> appends here as it learns; you (human) edit it whenever you want to inject
> guidance, lock a finding, or correct a mistake.
>
> Read `program.md` first — that's the immutable contract.

---

## Baseline numbers (LOCKED — don't edit after they're recorded)

Fill in after the first run finishes. For the CIFAR-10 demo:

```
Pure baseline (cell A — augmentation=none, sgd 0.1, cosine, 60 ep, seed=42):
- test_acc:   <fill in>
- test_loss:  <fill in>
- run_dir:    runs/cifar10_iter001_no_aug/
```

Reference: cell A is the floor. Anything in cells B-F should beat this.

---

## Module catalog (mirror of program.md — DO NOT edit, reference only)

| Symbol | Axis | Values |
|---|---|---|
| A1 | data augmentation       | none / standard / autoaugment |
| A2 | optimizer               | sgd / adamw / adam |
| A3 | LR schedule             | cosine / multistep / none |
| A4 | base learning rate      | sweep |
| A5 | weight decay            | sweep |
| A6 | epochs                  | 30 / 60 / 100 |

---

## Ablation matrix progress (UPDATE as cells fill)

| Cell | A1 | A2 | A3 | Best iter# | acc | Verdict | 2-seed mean |
|---|---|---|---|---|---|---|---|
| **A** bare | none      | sgd   | cosine    | — | — | — | — |
| **B** +std | standard  | sgd   | cosine    | — | — | — | — |
| **C** +AA  | autoaug   | sgd   | cosine    | — | — | — | — |
| **D** AdamW| standard  | adamw | cosine    | — | — | — | — |
| **E** ms   | standard  | sgd   | multistep | — | — | — | — |
| **F** long | standard  | sgd   | cosine    | — | — | — | — |

## Current best (UPDATE only after 2-seed evidence)
- None yet — phase 1 in progress.

---

## Documented findings (agent appends here per iter)

<!-- The agent will add `### Iteration NNN — {cell} {short_name}` blocks
     below per `program.md` §5. Do NOT touch this section yourself unless
     you're correcting a mistake; the agent reads back its own past notes
     to build context for the next iteration. -->

### Iteration 001 — Cell B 60-ep run died at epoch 3, infrastructure bug

The full Cell B run launched at 17:39 logged 4 epochs (final ep 3 test_acc=0.5956 — healthy slope, on pace for ≥0.94 by epoch 60) and then the training process died silently at ~17:41 without writing a new `final.pth`, without touching its 0-byte `best.pth`, and without flushing wandb (the `.wandb` file is 7 bytes). The driver did not notice and waited until 17:57:14 before marking the iter "completed", causing it to invoke analysis against `runs/cifar10_baseline/final.pth` — which is still **iter 000's** 1-epoch checkpoint (mtime 17:28). Net: Cell B has no real number; my viz for iter 001 is a duplicate of iter 000's; verdict is **Bug**, not Failure or Noise. Lessons: (1) the launcher needs to fail loudly when the trainer exits non-zero or when `final.pth` mtime didn't move past iter-start — silent dead trainers must not be marked "completed"; (2) before trusting a `final.pth`-derived metric in any future iter, sanity-check that the file's mtime is later than that iter's `started_at`; (3) GPU 0 was contended around the iter-001 window (driver log shows `No GPU with free mem` warnings at 17:52 / 17:56) — a possible OOM/kill cause to investigate. Re-run Cell B at the next tick with the same YAML; the partial 4-epoch trajectory was on track, so this is an env issue, not a config issue.

---

## Operating rules per iteration (framework-supplied; keep as-is)

1. Read `state/iterations.tsv` first — what cell are we on, what's pending
2. Read the 3 most recent `logs/iteration_*.md` for context
3. Pick ONE change — single-axis delta, no bundling
4. Use `run_experiment.sh` to launch — never invoke `python3 train.py` directly
5. Don't skip the mandatory visualizations (program.md §Mandatory)
6. Update this file's matrix + findings after each iteration

---

## Tools cheat-sheet

```bash
# Launch one experiment manually:
bash run_experiment.sh configs/ablation/no_aug.yaml 1

# After it finishes — visualize:
python3 scripts/visualize_tsne.py --ckpt runs/cifar10_iter001_no_aug/best.pth \
        --out figs/iter_001/tsne.png
python3 scripts/visualize_cam.py  --ckpt runs/cifar10_iter001_no_aug/best.pth \
        --out figs/iter_001/cam.png

# Regenerate the dashboard webpage:
bash scripts/generate_experiment_tree_web.sh
```
