# CIFAR-10 CLIP Optimization Journey

**Final Result: 0.5634 recall@1** (+36.7% over baseline 0.4121)
**Constraints:** CPU-only, NumPy-only, 5-minute wall-clock, single file (`clip.py`)

33 experiments across 5 phases. This document records every attempt, including failures.

---

## Baseline

**Run:** `run_20260302_171407_baseline.txt` | **Recall@1: 0.4121**

Config: Linear(768->64), batch=4096, lr=0.03, temp=0.07, no data cache.

Critical finding: **data loading took 257s (88.6% of the 290s budget)**. Only 33s left for training, yielding just 2,420 steps. The model barely trained.

---

## Phase 1: Infrastructure & Linear Optimization (0.4121 -> 0.4213)

### Successful Changes

| # | Experiment | Change | Recall@1 | Delta | Why it worked |
|---|-----------|--------|----------|-------|---------------|
| 2 | `cached_data` | Cache preprocessed data to `.npz` | 0.4158 | +0.0037 | 257s->0.7s data load (367x). Freed 88% of budget for training |
| 4 | `cosine_lr` | Cosine LR decay (1.0x->0.1x) | 0.4161 | +0.0012 | Prevented late-stage instability where recall degraded after peak |
| 5 | `temp01` | Temperature 0.07->0.1 | 0.4173 | +0.0012 | Softer contrastive loss improved generalization |
| 7 | `batch1024` | Batch 4096->1024 | 0.4179 | +0.0006 | 2.4x more gradient updates (164 vs 68 steps/sec) |
| 11 | `dim192_b1024` | Embed dim 64->192 | **0.4213** | +0.0034 | More capacity; quality > quantity of steps |

### Failed / Neutral Changes

| # | Experiment | Change | Recall@1 | Why it failed |
|---|-----------|--------|----------|---------------|
| 3 | `eval100` | Eval every 100 (was 20) | 0.4149 | Eval wasn't the bottleneck |
| 6 | `batch2048` | Batch=2048 | 0.4174 | Marginal; batch=1024 was better |
| 9 | `dim96_b1024` | d=96 | 0.4183 | Insufficient capacity |
| 10 | `dim128_b2048` | d=128, batch=2048 | 0.4187 | Suboptimal batch/dim combo |
| 12 | `dim192_wd1e4` | wd=1e-4 with linear | 0.4189 | Overfit with linear architecture |
| 13 | `dim256_b1024` | d=256 | 0.4183 | 42% slower throughput killed it; fewer steps, no benefit |

**Conclusion:** Linear architecture ceiling at ~0.421. Hyperparameter tuning exhausted. Need architectural change.

---

## Phase 2: MLP Architecture (0.4213 -> 0.5339)

Added a hidden layer with ReLU: `X @ W1 -> ReLU -> @ W2 -> L2norm`. This was the single biggest improvement.

| # | Experiment | Change | Recall@1 | Delta | Notes |
|---|-----------|--------|----------|-------|-------|
| 14 | `mlp256_b1024` | **MLP hidden=256** | **0.5289** | **+0.1076** | 25% slower but massively better representations |
| 15 | `mlp384_b1024` | MLP hidden=384 | 0.5262 | -0.0027 | 21% slower, no capacity benefit |
| 16 | `mlp256_lr004` | lr=0.04 | 0.5208 | -0.0081 | Too aggressive, unstable |
| 17 | `mlp256_lr0025` | lr=0.025 | 0.5285 | -0.0004 | Marginally slower convergence |
| 18 | `mlp256_wd1e4` | **wd 2e-4->1e-4** | **0.5339** | **+0.0050** | MLP has more capacity, needs less regularization |

**Key insight:** One architectural change (adding ReLU nonlinearity) gave 11.7x more improvement than all Phase 1 hyperparameter tuning combined.

---

## Phase 3: Architecture Refinements (All Failed)

6 experiments, 0 improvements. Every change either killed throughput or introduced instability.

| # | Experiment | Change | Recall@1 | Delta | Why it failed |
|---|-----------|--------|----------|-------|---------------|
| 20 | `phase3_gelu` | GELU activation | 0.5310 | -0.0029 | `erf()` is 62% slower than `max(0,x)` in NumPy; only ~7800 steps |
| 21 | `phase3_warmup500` | LR warmup 500 steps | 0.5312 | -0.0027 | Adam has built-in bias correction; 500 wasted steps = 2.5% tax |
| 22 | `phase3_bidir` | Bidirectional InfoNCE | 0.5329 | -0.0010 | 7% overhead; 10-class text tower too small to benefit |
| 23 | `phase3_he_init` | He initialization | 0.5275 | -0.0064 | std=0.051 (vs 0.02) made early training unstable |
| 24 | `phase3_d256_h384` | Larger model (d=256,h=384) | 0.5310 | -0.0029 | 32% slower; capacity/throughput past sweet spot |
| 25 | `phase3_batch512` | batch=512 | 0.5261 | -0.0078 | Too noisy; fewer negatives hurts contrastive learning |

---

## Phase 4: Training Refinements (All Failed)

3 experiments, 0 improvements. The model was overfitting on fixed training images -- a problem training tricks can't solve.

| # | Experiment | Change | Recall@1 | Delta | Why it failed |
|---|-----------|--------|----------|-------|---------------|
| 26 | `phase4_lr_sched_fix` | Better step count estimate | 0.5340 | +0.0001 | Noise-level; cosine is smooth enough to tolerate estimation error |
| 27 | `phase4_label_smooth` | Label smoothing eps=0.1 | 0.5306 | -0.0033 | Weakened alignment signal to correct class embedding |
| 28 | `phase4_temp007` | Temperature back to 0.07 | 0.5267 | -0.0072 | Sharper softmax amplified outlier similarities -> overfitting |

**Root cause of ceiling:** The model memorizes training images by step ~9000. Loss keeps dropping (1.0->0.5) but recall degrades. The fix is data diversity, not training tricks.

---

## Phase 5: Data Augmentation (0.5339 -> 0.5634)

| # | Experiment | Change | Recall@1 | Delta | Notes |
|---|-----------|--------|----------|-------|-------|
| 29 | `phase5_hflip` | **Random horizontal flip** | **0.5614** | **+0.0275** | Overfitting delayed from step 8.9K to 13K |
| 30 | `phase5_hflip_bc` | + brightness/contrast jitter | 0.5549 | -0.0065 | Color jitter destructive at 16x16 resolution |
| 31 | `phase5_hflip_fast` | `np.random.choice` sampling | 0.5308 | -0.0306 | Duplicate images in batch degrades contrastive signal |
| 32 | `phase5_epoch_hflip` | Epoch-based sampling | 0.5600 | -0.0014 | Shuffle already approximates epochs well |
| 33 | `phase5_hflip_rcrop` | **+ random crop (pad 1)** | **0.5634** | **+0.0020** | Peak delayed to step 20.9K; near-zero overfitting |

Augmentation addressed the root cause: each image now appears in ~18 variants (2 flips x 9 crop positions). Overfitting gap (best - final recall) shrank from 0.032 to 0.002.

---

## Final Configuration

```
Architecture:   MLP (768 -> 256 -> ReLU -> 192 -> L2norm) + 10 learned class embeddings
Augmentation:   Random horizontal flip + random crop (pad 1, reflect)
Hyperparams:    lr=0.03, cosine schedule, wd=1e-4, batch=1024, temp=0.1, Adam
Parameters:     247,680 total
Performance:    0.5634 recall@1, 290.7s total, ~77 steps/sec, ~22,400 steps
```

---

## Key Lessons

1. **Profile first:** Data caching (367x speedup) enabled everything else.
2. **Architecture > hyperparameters:** MLP gave 11.7x more gain than all tuning combined.
3. **Throughput is king under time constraints:** GELU, larger models, bidirectional loss all failed because they were too slow.
4. **Augmentation fixes overfitting at the root:** 9 failed Phase 3-4 experiments couldn't solve what 1 augmentation experiment did.
5. **Know when to stop:** After 9 consecutive failures, we correctly shifted strategy instead of persisting.
