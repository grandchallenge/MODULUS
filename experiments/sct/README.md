# Spectral Credit Transport (SCT)

Research custody: MODULUS issue #40. This is a new response-adaptive investigation, not a reopening of the stopped PS-DUST static-estimator campaign. Source: [Noise](https://github.com/qlabs-eng/noise/tree/4ff75316901c3d5c81795b8283b31bcce2bbb2fe).

## Mathematical mechanism

Let g denote a local loss derivative for analysis only. A unit probe u measures the central forward loss difference s(u) = (L(h+epsilon u)-L(h-epsilon u))/(2 epsilon). In the small-step limit this is the inner product of u and g. No derivative is evaluated by the algorithm.

For a randomized rank-k orthogonal frame U with E[U^T U]=(k/d)I, the rescaled sketch z=(d/k) U^T s has expectation g in the directional-linear limit. Two conditionally independent sketches z1,z2 of the same response satisfy E[(z1 z2^T+z2 z1^T)/2 | g] = gg^T in that limit. This avoids the same-sketch self-noise term. Finite-radius bias and finite-sample indefinite covariance remain; negative eigenvalues are retained in evidence, not interpreted as negative physical energy.

SCT learns the top 24 directions of the symmetrized cross moment on calibration documents; eight orthogonal exploratory directions complete each rank-32 frame. Compare randomized Hadamard rank 32 and the source weight-Gram top 24 plus eight exploratory directions, with identical evaluation budgets. The weight-Gram comparator uses the source formula, not the complete champion training recipe. Reference is a full 512-direction finite-difference readout, not an exact gradient. The metric 1-relative squared error is an approximate captured-energy metric; it can be negative and is not a speedup.

## Executed result

On CHAD RTX 2080, three source-initialization model seeds, 128 calibration and 128 disjoint held-out next-token examples drawn from FineWeb dataset-server rows, source tokenizer hash verified. FP32 diagnostic explicitly selected on pre-Ampere hardware; source initialized weights and rotary buffers cast to FP32 after source initialization. All writers are zero at this checkpoint; the identity path was checked against the source forward with equivalent short-context causal SDPA. The factored forward scorer was checked against literal perturbed RMS/linear/softcap/cross-entropy on each seed: max difference 7.63e-6 in directional scores. No autograd and no parameter update.

| Seed | Hadamard | Weight-Gram | SCT |
|---|---:|---:|---:|
| 0 | 0.060875 | 0.061546 | 0.076065 |
| 1 | 0.063279 | 0.063449 | 0.078247 |
| 2 | 0.062781 | 0.063390 | 0.075201 |

Mean SCT metric 0.07650 versus weight-Gram 0.06279, approximately 21.8% relative improvement. Same holdout documents across seeds; this is not independent corpus replication.

## Cost and limitation

Per seed: 16,384 calibration token-direction forwards; 8,192 held-out token-direction forwards per method; 131,072 reference token-direction forwards used only for measurement, plus separate diagnostic checks. These are logical token-direction evaluations, not full-model calls or elapsed training time. The acquisition cost is twice one evaluation block. Assuming unchanged gain and equal per-probe cost, more than nine equivalent evaluation blocks would be needed to break even by this metric; this is an illustrative arithmetic threshold, not evidence of actual amortization. No official Noise split, epoch, training loss or competition score was produced.

Next substantive test: freeze the basis construction and measure per-block and cumulative concentration on at least 12 fresh disjoint evaluation groups, including all calibration costs. Then test persistence at independently frozen post-initialization checkpoints, under the official Noise train split and no validation tuning. Only proceed to a training candidate if the gain survives cost accounting and changes in checkpoint and layer. Do not alter the prior PS-DUST disposition.

## Replay

Use PyTorch 2.11.0+cu130 and tokenizers 0.22.2 in a CUDA environment. Run from repository root:
```bash
SCT_FP32_DIAGNOSTIC=1 python experiments/sct/credit_screen.py
```
Native BF16 accelerator mode omits the environment override. The script checks source/tokenizer identity, records document and token hashes, caches source/rows locally, and writes per-seed and final JSON. Only the evidence subset is checked in; raw token excerpts remain local. Exact source commit, script identity, execution capture and failure recovery are in SCT_WP00_RESULT.json. This is internal research evidence, not independent certification.

## Follow-up: acquisition amortization at initialization

Freeze the WP00 acquisition recipe and reuse each acquired frame across 12 new groups (96 disjoint documents, 1,536 predictions per seed). None of the previous calibration or holdout documents were reused as new evaluation documents. Across three seeds, all 36 group/seed comparisons favor SCT over the weight-Gram comparator before cost accounting. Mean metric: Hadamard 0.062524; weight-Gram 0.063129; SCT 0.075770. Charge the two calibration blocks by multiplying SCT's metric by 12/14: 0.064946, or +2.88% versus weight-Gram. This is an acquisition-count-normalized proxy, not elapsed-time, training-loss or throughput evidence. Basis computation, the full reference and diagnostic checks are not included in the proxy; the reference is for research only and contributes no learning signal. Three model seeds share the same documents. No checkpoint drift was tested.

Replay from repository root with the same CUDA dependency environment:
```bash
python experiments/sct/amortization_screen.py
```

See SCT_WP00_AMORTIZATION_RESULT.json for every group, source hashes and exact executed script hash. The prior result remains immutable. The next test is persistence under actual forward-only checkpoint evolution.

## Post-initialization: actual readout learning, then credit geometry

Three independently initialized source models learn only the output head for 32 one-pass updates on 128 new real FineWeb documents (16,384 token predictions per seed). The actual forward score perturbs pre-softcap logit coordinates and measures the exact resulting loss differences; the vectorized denominator identity is checked against literal forward evaluation (maximum discrepancy 7.63e-6). The head is updated through its linear feature outer product. No autograd, no contextual writer training, no Noise official split. Held-out loss falls from 8.31787 to 8.22966 (mean); the head-only model remains an identity-path/bigram diagnostic.

Acquire the original basis before training, freeze it, and compare with a basis refreshed after training on the same disjoint calibration documents; 12 entirely new held-out groups. Mean credit metric: Hadamard 0.062348, weight-Gram 0.062943, original SCT 0.068870, refreshed SCT 0.255856. All 36 group/seed comparisons favor refreshed SCT over weight-Gram. Mean normalized projector overlap between original and refreshed rank-24 bases: 0.156330. Charge the acquisition of each alternative (two calibration blocks): refreshed SCT 0.219305 versus weight-Gram 0.062943, 3.484x. Charging both initial and refreshed acquisition to the latter gives 0.191892, 3.049x. The old basis alone gives 0.059031 after its acquisition charge. These are probe-count-normalized reconstruction proxies; they do not establish downstream training gains, wall-clock speedup, or competition eligibility. Both calibrations are research diagnostics, not repeated training updates.

The immediate scientific obligation is to use actual SCT-selected credit to update a residual writer under equal logical forward-evaluation budgets, with acquisition charged inside the training stream rather than from repeated calibration rows. Only then assess the official Noise split and multi-H100 eligibility.

Replay: python experiments/sct/postinit_screen.py. All document identities, seed results, script hash and execution receipt are retained in SCT_POSTINIT_RESULT.json.

### WP02: in-stream residual-writer training

Three seeded source-size models with forward-only learned readout; final MLP output writer is the sole additional trainable parameter. On 4,096 new FineWeb token predictions per seed, all arms use 16 updates, 32 two-sided directions/token, 262,144 logical learning evaluations. SCT learns a rank-24 basis from two independently randomized rank-16 sketches (not necessarily disjoint) every fourth update, uses their credit on refresh steps, and uses rank-24 plus eight exploration directions on other steps. Independent sketches here means independent random draws, not independent execution attestation. No extra calibration budget. Shared SGD rule and learning rate; actual update RMS varies by estimator. Holdout is 1,536 predictions, disjoint document indices and text hashes. Source-forward loss parity checked after each arm on one sequence. Mean loss before writer training 8.2258337074; Hadamard 8.2098241912; Weight-Gram 8.2116370201; SCT 8.1908097797. Loss reduction ratios 2.19x and 2.47x, not speedup. Mean measured writer-arm seconds 0.40165, 0.37531, 0.47770 respectively on local RTX 2080. These timings exclude common head reconstruction and feature preparation; not official timing. FP32, nonofficial corpus excerpts, no autograd, no full-model training, no independent attestation, no Noise competition claim. See exact executed script and receipt-bound JSON.

