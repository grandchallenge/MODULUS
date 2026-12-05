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


## WP03: causal transport, matched update RMS, and continuous acquisition

Source lock and prior script hashes checked. The experiments use FP32 on CHAD RTX 2080, nonofficial FineWeb snippets, the original readout reconstruction and a separately trained final attention output writer. All other writers remain zero except the penultimate MLP output writer being compared. A single source position is perturbed per sequence copy, and the entire final-block causal suffix is evaluated. Sum all downstream loss differences, including future tokens; no chain of nonlinear credit estimates or autodiff. All arms use the same sampled source positions, logical suffix-forward budget and fixed batch residual update RMS. Verify no response before the perturbed position to 1e-5, nonzero future response in WP03A, and final full-model/source-suffix mean loss parity to 2e-5 (observed zero on one checked sequence per arm). Nonzero later-token response establishes the causal path is active; magnitude is small, and contextual usefulness is not independently isolated.

WP03A: 16 updates, 8192 suffix sequence forwards/arm/seed, RMS 0.015. Mean held-out losses: Hadamard 8.2213848233, Weight-Gram 8.2210949659, original SCT 8.2210998933. No superiority. The anchor attention writer is weak, and eight source positions per refresh imply the symmetric cross moment has rank at most sixteen; forcing 24 basis directions includes unsupported directions.

WP02 mechanistic replay (same previously observed data; not fresh evidence): RMS 0.02, 262144 token-direction evaluations/arm. Mean held-out loss reductions: Hadamard 0.0192024178, Weight-Gram 0.0127724806, frozen SCT 0.0199991862, refreshed SCT 0.0205269390. Earlier unnormalized SCT mean residual RMS 0.0348803 vs Hadamard 0.0166785. The earlier loss-reduction ratio was confounded by update magnitude; a smaller directional advantage remains in this ablation. No convincing refresh advantage established.

WP03B: freeze continuous acquisition recipe before observing the new cohort. Retain Q from the preceding step, and measure its orthonormal rows together with two conditionally independent randomized orthonormal frames of the complement. In the directional-linear limit, if Q has rank r and each complement frame rank k_i, z_i=P_Q g+(d-r)/k_i P_i g is conditionally unbiased. Conditional independence gives E[sym(z_1 z_2^T)|g,Q]=gg^T. Actual finite-radius scores only approximate this limit. Accumulate the symmetric cross moment with EMA 0.8. Keep at most 16 positive eigenvectors exceeding 5% of the maximum positive eigenvalue; no assertion of statistical significance from this heuristic. Use the minimum-norm linear reconstruction of all 32 measured directional scores via the Gram solve. Acquisition is part of each ordinary learning update, not extra forward calls.

New disjoint cohort: 4096 anchor and 2048 writer-training predictions per seed, 1024 held-out predictions, shared documents across model seeds. 32 updates, 16384 full suffix sequence forwards/arm, fixed RMS 0.015. Mean loss reductions relative to common anchor 8.2122743428: Hadamard 0.0071340601, Weight-Gram 0.0069202681, periodic SCT 0.0074656606, continuous SCT 0.0110239287. Continuous SCT beats Hadamard and periodic SCT in all three seeds, Weight-Gram in two. Mean arm training seconds 1.58756, 1.64830, 1.79961, 2.53320, respectively. Loss-reduction/mean-time proxy 0.004494, 0.004198, 0.004148, 0.004352; no wall-clock superiority over Hadamard. Eigensolver/QR overhead needs optimization, and a larger causal effect and full-stack source training remain untested. No official Noise score, no independent execution attestation, no certification.

Replay from root with established CUDA environment:
```bash
for seed in 0 1 2; do python experiments/sct/contextual_screen.py --seed "$seed"; done
python experiments/sct/rms_ablation.py
for seed in 0 1 2; do python experiments/sct/continuous_screen.py --seed "$seed"; done
```
The corresponding JSON files retain all seeds, per-step measurements, source/data identities and capture receipts. Future work: low-rank incremental signed-moment factorization, component timing, stronger contextual checkpoints, layer and corpus replication, then official split and accelerator validation; no promotion beyond bounded research.

## WP04: incremental signed low-rank spectral transport

Let C=V diag(lambda) V^T retain signed eigenvalues of the empirical symmetric response moment. For paired row sketches A,B with m rows, the dense EMA update is beta C+(1-beta)(A^T B+B^T A)/(2m). Form the reduced QR [V,A^T,B^T]=Q[R0,Ra,Rb]. The update of the retained moment is exactly Q H Q^T in exact arithmetic, H=beta R0 diag(lambda) R0^T+(1-beta)(Ra Rb^T+Rb Ra^T)/(2m). Diagonalize H and retain the 64 eigenpairs largest in absolute value, including negative eigenvalues. The selected probe directions are the positive spectrum only (same WP03 16-direction cap and 5% relative cutoff). First step uses beta=0. No assumption of positive semidefiniteness.

For a rank-r retained moment, m=8 and d=512, the core dimension is at most r+2m=80, instead of 512. Storage for V and lambda is 32,832 scalars vs 262,144 for the dense moment (approximately 8x less persistent state; excludes transient workspace). In exact arithmetic the operator-norm error to the dense EMA on identical inputs obeys E_t <= beta E_(t-1)+tau_t, where tau_t is the largest discarded absolute eigenvalue. This follows by triangle inequality and orthogonal invariance; no guarantee of preserved positive eigenspace without separation. This truncation bound excludes floating-point roundoff, and is not a rigorous bound on the FP32 training path.

The audit uses actual measured sketches from the compressed training trajectory, replays an untruncated FP64 signed factorization, dense FP64 recurrence and truncated FP64/FP32 versions outside the timing interval. Maximum observed relative Frobenius errors: untruncated 5.862e-15, rank-64 FP64 truncation 0.050895, FP32 vs truncated FP64 9.253e-5; all observed FP64 operator errors within the accumulated truncation bound plus numerical tolerance. Maximum normalized positive-basis projector distance 0.208643; not exact subspace equivalence. Separate adaptive trajectories can diverge, so compare held-out learning independently.

Fresh FineWeb cohort: 8192 common attention-anchor predictions (twice WP03B), 2048 writer training predictions, 1024 held-out predictions, disjoint indices and text hashes from earlier cohorts; common head reconstruction reused from WP01. Three seeds, three randomized-order repeats per seed (timing repeats, not independent model seeds), 32 updates, 16384 causal suffix sequence forwards per arm, same sampled positions and RMS 0.015. Full source parity checked on one held-out sequence per arm. Direct causal scores reused without chaining nonlinear signals. Dense64 uses the WP03 FP32 moment with FP64 eigensolver; dense32 uses FP32 eigensolver; signed64 means capacity 64 with FP32 factorization, not FP64. All arms are restricted writer training on FP32 CHAD RTX 2080; shared features and anchor are outside arm timing, as are held-out evaluation and offline moment audit. One traced arm includes sketch capture overhead. Random arm order reduces but does not eliminate timing confounds; no official benchmark.

Mean loss and mean seconds across repeats (one deterministic loss per seed):
Hadamard 8.2273672620 / 1.6537074; dense64 8.2233152191 / 2.5194161; dense32 8.2233098944 / 2.5312520; signed64 8.2233204246 / 1.8854776. Common anchor loss 8.2338234385. Signed64 preserves 99.9505% of dense64 loss reduction, reduces mean arm time by 25.16%, improves loss reduction per mean second by 42.68% over Hadamard. All three compressed arms beat Hadamard in loss; not a full-model speedup or proof of superiority over the actual Noise champion. Attention remains restricted; stronger anchor does not isolate the cross-token contribution. Repeated local timings are exploratory and not independent hardware replication.

Replay: from root, established CUDA dependency environment, run python experiments/sct/incremental_screen.py --seed N for N=0,1,2. See SCT_INCREMENTAL_RESULT.json for each execution, data hashes, audit trajectory, arm order and exact script hashes. No independent attestation or competition claim.

## WP05A: source-compatible full-parameter trainer and probabilistic acquisition

Official Noise source pinned at 4ff75316901c3d5c81795b8283b31bcce2bbb2fe. Both upstream token hashes verified: train 2a92b8e9c3bc418c39880d337951775b9d29d0389bf1059cc826c412c44def37 (14648 x 2049), val 5fdb9242ce8ab83e519ab5dd5cf8d64f4d8a99f6e74c137f4ca0f723da5f7437 (544 x 2049). Recovered transfer timeouts with cached byte ranges and batched tokenization of first parquet shard groups 200..244, preserving original document boundaries and exact hashes. The canonical reproducibility route remains unmodified upstream utils/prepare_data.py, then --verify. The trainer refuses mismatched train data, never loads validation, and reserves 32 train rows for diagnostic holdout. Earlier research sampled FineWeb independently; no assertion of disjointness from official corpus or external competition eligibility.

Every trainable tensor is addressed: 60 tensors / 37,749,776 parameters. One row, one site update, single-position output perturbation per sequence copy; literal downstream forward loss differences then linear outer product or embedding scatter, scalar mix coefficients by direct coordinate perturbation. No backward, autograd or chained nonlinear credit. Common 32-row readout warmup uses exact factored coordinate loss measurements (WP01); the one-update-per-row schedule is disjoint. FP32 SDPA preserves causal window semantics; independent explicit attention reference across the 1024 boundary max error 7.15e-7. Strict state-dict reload into fresh FP32 source model (same SDPA substitution) reproduces logits exactly; full context inference finite. Not native BF16 official eval.

P-SCT samples up to four retained positive directions from a pool of up to eight using fixed-size systematic probability-proportional-to-size sampling, capped square-root eigenvalue weights plus exploration floor. The selected basis is reorthogonalized, and the two randomized complementary sketches are conditionally independent given that basis. In the directional-linear limit the cross-moment estimator remains conditionally unbiased by rescaling complementary projections; the actual minimum-norm credit estimate is not generally unbiased. Positive empirical eigenvalues are noisy proxy energies, not an established optimal sampling law. Fixed-size allocation and cutoff are heuristics; P-SCT is a policy alternative, not a theorem of downstream learning improvement.

Short-prefix diagnostic: 3 seeds, 32 prediction tokens/row, 32 common warmup rows and 240 site-training rows, four sweeps, 28,800 perturbation sequence forwards and 240 baseline forwards per arm; common warmup 8,388,608 factored coordinate loss evaluations and 32 model forwards. Same row and sampled-position schedules, caps and LR ceilings; realized RMS is not exactly matched. Mean loss: Hadamard 8.1725730896; SCT 8.1727070808; P-SCT 8.1726595163. Mean main-phase seconds 23.0366, 24.1446, 24.4655 respectively. P-SCT exercised on 191 updates across 3 seeds; neither adaptive method demonstrated advantage over Hadamard. Shared readout warmup is included in loss reduction, excluded from main-phase timing; no claims of isolated contribution, statistical significance, or speedup.

Full-context mechanics: four sweeps, two directions at one position, no spectral exploitation, seed 0, 272 distinct official rows, 557056 training predictions, 1056 perturbed full-length sequence forwards, 240 baseline forwards and 32 common warmup model forwards. Held-out reserved train rows (65536 predictions), initial 8.3186879158, final 8.1396667957. Main-phase 52.9602s. Every tensor has nonzero net change. One-sweep attempt left eight tensors unchanged (failure retained); increased sweeps recovered. Wrapper reuses trainer result schema, whose generic short-prefix boundary string is inaccurate for this full-length run; seq=2048 is authoritative, and wrapper identity and settings are separately retained. No matched full-context comparison or SCT spectral benefit claim.

Replay from root with established CUDA environment: python experiments/sct/fullstack.py --method METHOD --seed N (METHOD=hadamard,sct,psct; N=0,1,2), python experiments/sct/fullcontext_smoke.py. Official data path ../official-data (or --data). Local checkpoint files retained outside git; canonical tensor byte hashes recorded. Evidence SCT_FULLSTACK_RESULT.json. WP05A integration only: no full epoch, no official validation score, no native BF16 or 8-H100, no independent attestation. WP05B must improve scalable credit acquisition and run a matched full-context comparison before WP06.
