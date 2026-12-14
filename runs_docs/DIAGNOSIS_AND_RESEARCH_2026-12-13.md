# Draft–Verifier Interface Bottleneck

## Diagnosis, full experiment ledger, and research plan

**Date:** 2026-12-13  
**Repo:** `/home/tripathiji/projects/all_work`  
**Branch / HEAD:** `fix/013-bc-noise` / `7a2aea3`  
**Status:** v7 gate **FAIL** (`rd_a = 2.436689% < 5%`). No B/C quality claim. No 60-utterance evaluation.  
**Related records:** `CONSOLIDATED_CONTEXT.md`, `plans/014-real-data-duration.md`, `plans/013-bc-noise-status.md`, `CodeSwitch_TextResidual_Kaggle.ipynb`.

---

## 0. Bottom line

1. The gate is not blocked by residual capacity, learning rate, token corruption, or a single bad hyperparameter. Those have been tested and rejected.
2. The binding quantity is `rd_a = p·c + (1−p)·w`. At v7, `p=8.14%`, `c=13.36%`, `w=1.46%`, so `rd_a=2.44%`. Passing at the same `c/w` requires `p=29.7%`.
3. The draft is a **non-autoregressive text→CB0 classifier**. CB0 is an acoustic code with strong temporal correlation and speaker/style identity; the draft never sees the previous CB0 token. A 180-shard n-gram using `(previous CB0, current char)` gets **11.37%** held-out; the 23.8M draft gets **5.84%**.
4. The residual is not broken. It passes with teacher CB0 (`rt_a=8.393%`), but with draft CB0 it learns to ignore the CB0 channel entirely: `cb_top1_draft=1.214%` vs text-only `1.209%` — a **+0.005pp** contribution. With 92% of draft CB0 tokens wrong, ignoring CB0 is the Bayes-optimal policy.
5. The confidence gate is the proximate mechanism, not an independent lever. True CB0 + draft confidence = **2.55%**; true CB0 + confidence 1.0 = **8.39%**; draft CB0 + confidence 1.0 = **1.46%**, worse than the deployed **2.44%**. The gate is protecting itself from a bad draft.
6. The deeper cause is **acoustic underdetermination**: CB0 encodes speaker/style/timbre that text does not specify. On the 4 gate shards, the teacher's per-shard CB0 mode is 568 / 530 / 530 / 568 at 15.1% / 17.4% / 11.6% / 22.1%, while the draft collapses to 568 (or 698) and mismatches the shard mode in 3 of 4 shards. A per-shard mode oracle averages **16.57%**, about 2× the draft.
7. There is a publishable paper here, but the honest thesis is **not** “the gate is impossible.” It is: *the draft–verifier interface and the text-only factorization, not model capacity, are the bottleneck; exact-token gates conflate acoustic identity with text fidelity.*
8. The actual fix is a **stateful/conditioned draft + residual retrained on that draft**. Expected pass region: `p≈14–20%`, `c≈18–20%`, `w≈2.5–3%`. My honest odds: roughly **1 in 3** for the 4-shard gate, lower for the 60-utterance evaluation. Nothing guarantees a pass; a gate re-scope with explicit sign-off is the only guaranteed outcome, and it must be recorded as a failure, not a pass.

---

## 1. The gate and the non-negotiables

The paper-quality code gate is unchanged:

```text
rt_a >= 5%   residual CB1–8 top-1 with teacher CB0, argmax
rd_a >= 5%   residual CB1–8 top-1 with draft CB0, argmax
```

Rules that remain in force:

- Do not lower, reinterpret, or hide a failed gate.
- A gate re-scope or a new acceptance metric requires explicit user sign-off and must be reported as a scope change, not a pass.
- Change one variable at a time; use a new `CKPT_DIR` per experiment.
- Do not run the 60-utterance evaluation until the gate passes.
- The user runs the Kaggle cells/commands; do not start training or change the gate without their choice.

The gate is measured by `diagnose_audio_bug.py` on the same 4-shard diagnostic with a real DAC backend. The decomposition is measured by `diagnose_gate_ceiling.py`.

---

## 2. System and data

### 2.1 Data

| Item | Value |
|---|---|
| Corpus | Rasa Tamil, 6 h cache |
| Shards | 4,015 |
| Rows seen / written | 4,024 / 4,015 |
| Hours | 6.0001366 |
| Duration coverage | 0.9724745706 |
| Errors | 0 |
| Speakers | Female-only (first ~4,015 rows) |
| Styles | Multi-style; WIKI ≈22% of first 5,000 rows |
| `speaker_id` | Absent |
| `style` stored in `SpeechShard` | No |
| Gate shards | 0, 1338, 2676, 4014 — all in the draft's training split (`i % 10 != 9`) |

The cache is **not a random sample** of Rasa Tamil. It is the first rows: female-only, style-skewed, and missing speaker/style metadata. This limits external validity and makes speaker/style conditioning impossible without a re-prep.

### 2.2 Codec

DAC-style RVQ: 8 codebooks × 1,024 entries at ~86.13 frames/s. CB0 is the coarsest codebook; CB1–8 are residual codebooks.

### 2.3 Draft

| Item | Value |
|---|---|
| Architecture | `DraftTransformer`, 4 layers, `d_model=512`, 23.83M params |
| Decoder | `FrameDecoder`, **non-autoregressive** (frame queries + self-attention + text cross-attention) |
| CB0 input | None; text only |
| Duration | FastSpeech-2-style relative duration head, `duration_loss_weight=0.1` |
| Best epoch | 20 / 150 |
| Held-out `val_top1` | **5.84%** |
| Held-out `val_top5` | 17.95% |
| Oracle-duration `val_top1` | **9.83%** |
| Oracle-duration `val_top5` | 27.32% |
| `val_argmax_unique` | 28.8 |
| `val_argmax_top_frac` | 28.2% |
| `val_argmax_longest_run` | 23.4 |
| `val_argmax_entropy_nats` | 2.43 |
| Training time | 2,433.75 s |

The draft was **reused from v6**, not trained in v7.

### 2.4 Residual

| Item | Value |
|---|---|
| Architecture | Dilated conv backbone, `d_model=512`, 6 layers, 15.50M params |
| Conditioning | CB0 embedding + draft frame features + confidence embedding (16 bins), learned fusion gate |
| Training | v7 residual-only; `sched_target=1.0`, `ramp_epochs=100` |
| Best epoch | **100** (the first full-draft epoch) |
| Epochs run | 139 |
| `cb_top1_teacher_mean` | 2.600% |
| `cb_top1_draft_mean` | **1.214%** |
| `cb_top1_text_mean` | **1.209%** |
| Training time | 5,425.14 s |

The residual's CB0 channel contributes **0.005 percentage points** over text-only at inference. It is functionally dead.

**Important caveat:** the `cb_top1_*` rows above are the residual's **held-out** validation means (`i % 10 == 9`), while the gate's `rt_a=8.393%` is measured on gate shards `0, 1338, 2676, 4014`, which are in the residual's **training** split. The held-out teacher-CB0 mean is 2.60%, far below the 8.39% gate `rt_a`. Both gate halves are therefore optimistic; the 4-shard gate is not a generalization test.

---

## 3. Experiment ledger

### 3.1 Gate runs

| Run | `rt_a` | `rd_a` | Verdict | Notes |
|---|---:|---:|---|---|
| v3 | 5.594% | 1.834% | FAIL | Residual-only retrain |
| Pilot | — | 1.7593% | FAIL | 200-shard pilot |
| 6 h base | **8.872568%** | **2.248714%** | FAIL | Base cache; `p=8.1395`, `c=12.5000`, `w=1.3671` |
| LR floor `1e-5` | 10.6244% | 2.2340% | FAIL | Teacher accuracy up, draft accuracy flat |
| v7 text/confidence | **8.393197%** | **2.436689%** | FAIL | `p=8.1395`, `c=13.3571`, `w=1.4620` |
| v7 20-shard recheck | 6.513365% | **1.557440%** | FAIL | 4-shard result remains the verdict |

### 3.2 v7 exact gate

| Metric | Value |
|---|---:|
| `cb0_s` | 3.583408% |
| `cb0_a` | 7.938283% |
| `rt_s` | 3.095651% |
| `rt_a` | **8.393197% — PASS** |
| `rd_s` | 0.315155% |
| `rd_a` | **2.436689% — FAIL** |
| W&B | `16aklys4` |

### 3.3 v7 decomposition

| Term | Base | v7 |
|---|---:|---:|
| `p` | 8.139535% | 8.139535% |
| `c` | 12.500000% | 13.357143% |
| `w` | 1.367088% | 1.462025% |
| frame-weighted `rd_a` | 2.273256% | 2.430233% |
| official `rd_a_gate_style` | 2.248714% | 2.436689% |
| text-only `w` | — | 1.405063% |
| `rd_a_if_text_only` | — | 2.377907% |
| required `p` at current `c/w` | 32.63% | **29.74%** |
| required `w` at current `p/c` | 4.34% | **4.26%** |

The official gate averages per-shard window means; the frame-weighted identity is reported beside it. The decomposition error is small (`≈0.006pp`), so the identity is trustworthy for attribution.

### 3.4 Ad hoc 2×2: CB0 source × confidence input

This run swapped (CB0 source: teacher/draft) × (confidence: 1.0/draft) and measured the gate. It was run on Kaggle and is not persisted as a JSON in the repo.

| CB0 source | Confidence | Gate |
|---|---|---:|
| Teacher | 1.0 | **8.393%** |
| Teacher | Draft | **2.553%** |
| Draft | 1.0 | **1.458%** |
| Draft | Draft | **2.437%** |

Interpretation:

- True CB0 + true confidence passes (8.393%).
- True CB0 + draft confidence collapses to 2.553%. The confidence channel alone destroys the gate.
- Draft CB0 + confidence 1.0 is **worse** (1.458%) than the deployed draft + draft confidence (2.437%). Forcing the residual to trust wrong CB0 is harmful.
- The confidence gate is therefore a **protective mechanism**, not the bug. It is doing the right thing given a draft that is wrong 92% of the time.

### 3.5 Bounded reranker test

The reranker scored the draft's top-k CB0 candidates and tried to select the best one.

| Signal | Accuracy on the evaluated subset |
|---|---:|
| Draft baseline | 3.416% |
| Oracle@10 | 3.343% |
| Teacher NLL@10 | 3.307% |
| Self-confidence@10 | 3.343% |
| Selection accuracy: draft / teacher NLL / self-conf / oracle | 9.0% / 34.9% / 13.4% / 4.1% |

No usable selection signal. The oracle top-10 `rd_a` bound (5.40%) is a different quantity: perfect selection among top-10, not the reranker's output. The real selector would need roughly **90%** selection accuracy to pass; the best signal here is 34.9%.

### 3.6 Top-k coverage and oracle bounds (v7)

| k | Coverage | Oracle `rd_a` |
|---:|---:|---:|
| 1 | 8.14% | 2.43% |
| 3 | 19.81% | 3.82% |
| 5 | 24.98% | 4.43% |
| 10 | 33.07% | **5.40%** |
| 20 | 44.74% | 6.78% |
| 50 | 64.05% | 9.08% |

The oracle top-10 crosses 5%, but it assumes the selector always picks the true CB0 when it is in the top-10. The measured selector is nowhere near that. Realistic perfect-selection bounds are lower: top-10 4.05%, top-20 4.96%, top-50 6.47%; top-50 needs 70.6% selection accuracy.

### 3.7 N-gram baselines

Real-cache run: 180 train shards / 20 val shards, 82,083 train frames / 11,139 val frames. This is a **180-shard** n-gram (~0.27 h), not the full 6 h cache.

| Baseline | Mean CB1–8 top-1 | Coverage |
|---|---:|---:|
| Character/position text n-gram | 0.913% | 100% |
| Character trigram text n-gram | 0.651% | 100% |
| CB0-only n-gram (CB1–8 target) | 1.104% | 100% |
| Text + CB0 n-gram (CB1–8 target) | 0.924% | 100% |
| **CB0 AR n-gram (CB0 target)** | **11.365%** | 100% |

The CB0 AR n-gram uses the backoff chain `(prev CB0, char) → prev CB0 → char → global`. It beats the 23.8M NAR draft (5.84%) by ~2×. The contribution of each level is not yet isolated; that is the first new experiment (§8.1).

### 3.8 Duration experiments

| Run | `val_top1` | `val_top5` |
|---|---:|---:|
| Base draft, learned durations | 5.8416% | 17.9546% |
| Base draft, oracle durations | **9.8324%** | **27.3165%** |
| Duration-loss weight 0.5 | 5.6959% | 16.8193% |

Oracle durations are a real lever (+3.99pp top-1), but weight 0.5 made things worse. The duration retrain is a diagnostic, not a gate fix: at `p=9.83%`, `c=13.36%`, `w=1.46%`, `rd_a=2.63%`.

### 3.9 Rejected levers

| Lever | Result | Why rejected |
|---|---|---|
| LR floor `1e-5` | `rt_a 8.8726 → 10.6244`; `rd_a 2.2487 → 2.2340` | Teacher accuracy up, draft accuracy flat |
| Duration weight 0.5 | top1 `5.8416 → 5.6959` | Lower duration loss, worse token accuracy |
| WIKI-only data | top1 `4.5702%` | Better loss/diversity, lower argmax top-1 |
| 20 h + residual | projected `2.60 / 3.33 / 4.24%` at `p=12 / 20 / 30%` | Still fails; data is unfiltered and style-skewed |
| Token corruption / soft / top-k | no setting reaches 5% | Cannot reach 5% by perturbation |
| v7 text/confidence | `rd_a 2.2487 → 2.4367`; `w 1.3671 → 1.4620` | Text-only fallback is almost the whole `w`; 20-shard worse |
| Candidate reranking | oracle top-10 5.40%, selector 34.9% | Selector is far from the ~90% needed |

---

## 4. Gate arithmetic

### 4.1 Identity

```text
rd_a = p * c + (1 - p) * w
```

- `p`: draft CB0 top-1 on the same windows.
- `c`: residual CB1–8 top-1 on frames where draft CB0 is correct (teacher CB0 input; identical to draft CB0 on those frames).
- `w`: residual CB1–8 top-1 on frames where draft CB0 is wrong (draft CB0 input).

### 4.2 Required terms at v7

```text
p_required = (5 - 1.4620) / (13.3571 - 1.4620) = 29.74%
w_required = (5 - 8.1395*13.3571/100) / (1 - 0.081395) = 4.26%
```

### 4.3 Projection at v7 `c/w`

| Draft `p` | Projected `rd_a` |
|---:|---:|
| 8.14% (now) | 2.44% |
| 9.83% (oracle duration) | 2.63% |
| 11.37% (n-gram floor) | 2.81% |
| 15% | 3.25% |
| 20% | 3.84% |
| 29.74% | **5.00%** |

### 4.4 Why each single lever fails

- **`w` alone:** needs 4.26%, but the text-only ceiling is 1.41%. A 3× improvement in the text fallback is not available from the current text features.
- **`c` alone:** at `p=8.14`, `w=1.46`, even `c=30%` gives 3.79%; `c` would need ~45% to pass. The residual's teacher-CB0 ceiling is 13.36%, so this is not the cheap path.
- **`p` alone:** needs 29.74% at current `c/w`. The draft is at 5.84–8.14%; the n-gram floor is 11.37%; the per-shard mode oracle is 16.57%. Even a perfect speaker-aware constant predictor is short of 29.74%.
- **`p` + residual retrain:** at `p=20%`, `c=18%`, `w=2.5%`, `rd_a=5.6%`; at `p=15%`, `c=20%`, `w=2.5%`, `rd_a=5.13%`. The pass region requires both.

---

## 5. The diagnosis

### 5.1 Layer 1 — acoustic identity is not in the text

CB0 is the coarsest RVQ codebook. It carries speaker timbre, recording condition, and coarse prosody. Text specifies content, not identity. The draft is text-only, so it cannot know which CB0 mode the utterance should use.

Gate diagnostic, per shard:

| Frames | Teacher mode token | Teacher mode % | Draft top token | Draft top % | Draft CB0 acc |
|---:|---:|---:|---:|---:|---:|
| 1,110 | 568 | 15.12% | 568 | 53.24% | 8.50% |
| 291 | 530 | 17.44% | 568 | 19.24% | 7.56% |
| 279 | 530 | 11.63% | 568 | 37.99% | 6.98% |
| 282 | 568 | 22.09% | 698 | 26.95% | 8.72% |

- The teacher's mode changes across shards (568 vs 530 vs 568), which is consistent with different speakers/styles.
- The draft collapses to 568 (or 698), mismatching the shard mode in 3 of 4 shards.
- A per-shard mode oracle average is **16.57%**, about **2.1×** the draft's 7.94%.
- The draft's `draft_argmax_top_frac=34.35%` is more than 2× the teacher's `top_frac=16.57%`; it overpredicts the global mode.

This is the deepest reason: **the gate is partly an acoustic-identity test.** A text-only model cannot identify the shard's CB0 mode. The residual cannot recover it from the text alone. This is not a hyperparameter bug; it is an information gap.

Caveat: the cache is female-only, so the mode variation is either multiple female speakers, style, or recording condition. The exact factor needs a speaker/style-conditioned experiment. But the conclusion is the same: the draft lacks the acoustic conditioning that CB0 carries.

### 5.2 Layer 2 — the NAR draft discards temporal context

`FrameDecoder` is explicitly “non-autoregressive” (`codeswitch_tts/models/draft_transformer.py:286-294`); `generate_sequence` says “each chunk is a normal NAR pass” (`:648-650`). The draft never sees the previous CB0 token.

CB0 is strongly autocorrelated. The n-gram with `(prev CB0, char)` gets 11.37%; the draft gets 5.84%. The n-gram can adapt to the speaker's mode after the first few frames; the NAR draft cannot adapt at all within an utterance.

The current evidence is consistent with two sub-hypotheses:

- **H2a (temporal):** the missing previous-CB0 context is the main gap.
- **H2b (text/alignment):** the character-level text encoder and predicted duration layout are too weak, and the draft is below even the text-only n-gram.

The CB0 n-gram ablation (§8.1) separates them. This is the single most important cheap experiment before committing to an AR build.

### 5.3 Layer 3 — the residual rationally ignores CB0

At inference, the residual sees draft CB0 + draft frame features + draft confidence. With 92% of CB0 tokens wrong, the Bayes-optimal policy is to ignore CB0 and use text. The residual does exactly that:

```text
cb_top1_draft_mean = 1.214%
cb_top1_text_mean  = 1.209%
delta              = +0.005pp
```

The confidence gate is the mechanism:

- True CB0 + confidence 1.0 → 8.393% (pass).
- True CB0 + draft confidence → 2.553% (fail).
- Draft CB0 + confidence 1.0 → 1.458% (worse than deployed 2.437%).
- Draft CB0 + draft confidence → 2.437% (deployed).

The gate is not “broken.” It is protecting the residual from a draft that is mostly wrong. Forcing confidence to 1.0 makes the deployed gate *worse*. The confidence channel is the messenger; `p` is the message.

This is a **co-adaptation collapse**: two modules trained separately, with a hard argmax and a scalar confidence, cannot learn to correct each other. The residual's optimal response to a mostly-wrong draft is to ignore it.

### 5.4 The training schedule amplifies the collapse

- The residual ramps to draft CB0 over 100 epochs.
- The selected checkpoint is **epoch 100 — the first full-draft epoch**.
- It runs 139 epochs, but the best full-draft validation loss barely improves after epoch 100.
- Confidence is trained at `1.0` (teacher CB0) or `0.0` (dropout/corruption), but evaluated at `0.03–0.39` (draft confidence deciles).
- Only the top confidence decile is usable: `conf≈0.386`, `p=21.86%`, `rd_a=5.64%`. That decile is 10% of frames.

The residual never converges on the inference distribution. A residual retrained on a *better* draft with a short ramp (10–20 epochs) and confidence sampled from the draft distribution would be a different experiment, not a repeat of v7.

### 5.5 Secondary factors

- **Duration:** oracle durations +3.99pp top-1; weight 0.5 worse. Real but secondary.
- **Text encoder:** character-level 4,096-vocab tokenizer, no phonemes, no pretrained language model. Plausible bottleneck; needs the n-gram ablation.
- **Data bias:** female-only, style-skewed, no speaker/style conditioning. Limits `p` and external validity.
- **Codec hierarchy:** residual per-codebook accuracy decays from 22.86% (CB1) to 7.43% (CB8). The gate's mean is dominated by the harder codebooks.
- **Gate sample:** 4 shards, all in the draft's and residual's training split; the 20-shard recheck is 1.56%. The residual's held-out teacher-CB0 mean is 2.60%, far below the 8.39% gate `rt_a`. The 4-shard gate is optimistic and is not a generalization test.

### 5.6 What is *not* the cause

| Hypothesis | Evidence against |
|---|---|
| Learning rate too low | LR floor improved `rt_a` but not `rd_a` |
| Residual capacity too small | Teacher-CB0 gate passes at 8.39%; v7 `c` improved |
| Duration loss weight | Weight 0.5 made top-1 worse |
| Token corruption / soft top-k | No setting reaches 5% |
| Data scale alone | 20 h projection still fails |
| 4-shard sample noise alone | 20-shard recheck is worse |
| Confidence calibration alone | Forcing confidence 1.0 on draft CB0 makes it worse |
| Residual-only tuning | v7 moved `rd_a` by +0.188pp, far short |

---

## 6. Is it fixable?

### 6.1 The pass region

At the gate identity, the pass region is approximately:

| `p` | `c` | `w` | `rd_a` |
|---:|---:|---:|---:|
| 20% | 18% | 2.5% | 5.60% |
| 15% | 20% | 2.5% | 5.13% |
| 14.3% | 20% | 2.5% | 5.00% |
| 20% | 20% | 3.0% | 6.40% |
| 29.7% | 13.36% | 1.46% | 5.00% |

The most plausible target is `p=15–20%`, `c=18–20%`, `w=2.5–3%`. All three must move; no single lever is enough.

### 6.2 Ranked options

| Option | What it changes | Expected | Odds | Latency |
|---|---|---|---|---|
| **A. Stateful/conditioned draft + residual retrain** | `p`, then `c/w` | `p=12–15%`, `c=18–20%`, `w=2.5–3%` → `rd_a=4.5–5.5%` | ~1 in 3 | Higher; measure |
| **B. Soft/top-k CB0 interface + joint fine-tune** | `c/w` | `w=2–3%`, `c=15–18%`; `p` unchanged 8% → 3.2–3.7% | Low alone | Low |
| **C. Candidate reranking top-10** | selection | oracle 5.40%, selector 34.9% | Very low | Medium |
| **D. Speaker/style conditioning** | `p` | per-shard mode oracle 16.6%; needs conditioning at inference | Medium if reference audio | Low |
| **E. Gate re-scope with sign-off** | metric | N/A | Guaranteed, but a scope change | None |

Option A is the only path with a real chance at the gate. Option D is the most promising *draft-side* lever if a speaker/style signal is available; it raises the ceiling to the per-shard mode oracle. Option B is complementary, not sufficient alone.

### 6.3 The actual fix, in order

1. **Run the CB0 n-gram ablation** (CPU, minutes). Decide whether the gap is temporal or text/alignment.
2. **If temporal dominates:** add a causal/block-parallel CB0 context to the draft (previous CB0 embedding + causal mask; teacher-forced training; block-parallel or two-pass inference). Residual frozen; measure `p`.
3. **If text/alignment dominates:** replace the character encoder with a phoneme/pretrained multilingual encoder; fix the duration alignment; measure `p`.
4. **If speaker/style dominates:** add a speaker embedding from reference audio or a style code; measure `p`.
5. **When `p≥14%`:** retrain the residual on the new draft with a 10–20 epoch ramp, confidence sampled from the draft distribution, and full-draft fine-tuning. Measure `c/w/gate`.
6. **If the gate passes:** run the 60-utterance evaluation. If it fails there, report the gap honestly.
7. **If `p` plateaus below ~14% or the gate stays below 5%:** stop and re-scope with explicit sign-off. Do not keep tuning the residual.

---

## 7. Publishable research

### 7.1 Thesis

> In cascaded codec TTS, the bottleneck is the draft–verifier interface and the text-only factorization, not model capacity. A text-only NAR draft produces CB0 tokens that are mostly wrong, and a CB0-conditioned residual learns to ignore them. Exact-token gates therefore measure acoustic identity and interface co-adaptation, not text fidelity.

### 7.2 Contributions

1. **Diagnostic decomposition** `rd_a = p·c + (1−p)·w`, separating draft accuracy, residual conditional accuracy, and text fallback.
2. **Dead-channel measurement:** residual accuracy with draft CB0 minus text-only accuracy (+0.005pp), a direct test of whether the draft is used.
3. **Confidence-gate 2×2:** true/draft CB0 × 1.0/draft confidence, isolating the interface effect (2.55% vs 8.39% vs 1.46%).
4. **Temporal-context gap:** a 180-shard n-gram with previous CB0 beats a 23.8M NAR draft (11.37% vs 5.84%).
5. **Acoustic-identity analysis:** per-shard CB0 mode varies (568/530), the draft collapses to the global mode, and a per-shard mode oracle is 2.1× the draft.
6. **Proposed fixes:** stateful/conditioned draft, soft/top-k interface, joint fine-tuning, with a latency-quality analysis.

### 7.3 Evidence needed to make it strong

1. **CB0 n-gram ablation:** `text` vs `cb0` vs `text_cb0` for CB0. Isolates temporal context from text/alignment.
2. **Oracle previous-CB0 draft:** feed the true previous CB0 to the draft; measure `p`. If `p` jumps to 11–15%, temporal context is confirmed.
3. **Speaker/style conditioning:** add a speaker embedding or reference-audio prompt; measure `p` against the per-shard mode oracle (16.57%).
4. **Soft/top-k residual input:** feed the draft distribution or top-k mixture; measure `w/c`. If `w` rises, the hard argmax is a bottleneck.
5. **Joint fine-tune:** straight-through/Gumbel interface between draft and residual; measure whether the residual learns to use CB0.
6. **Entropy / Bayes-error estimate:** a strong AR model or n-gram on CB0 given text + context. If it plateaus below the gate's required `p`, the exact-token gate is information-theoretically unreachable on this data.
7. **Perceptual/ASR evaluation:** does exact-token accuracy correlate with audio quality? If not, the gate is mis-specified for the product goal.

### 7.4 Venue and framing

- **Workshop / arXiv:** strong diagnostic + negative result, especially with the decomposition and the dead-channel measurement.
- **Top-tier:** needs a positive fix (stateful/conditioned draft + residual retrain) or a rigorous impossibility proof. The current evidence supports a strong diagnostic paper, not a SOTA claim.
- **Title candidates:**
  - “The Draft–Verifier Interface Bottleneck in Cascaded Codec TTS”
  - “Why Exact Codec-Token Gates Fail: A Factorization Analysis”
  - “Text Does Not Determine CB0: Acoustic Identity in Neural Codec TTS”

### 7.5 Risks to the claim

- The n-gram gap may be text/alignment, not temporal; the ablation is required.
- The 4-shard gate is optimistic; the 20-shard recheck is worse.
- The data is female-only and style-skewed; external validity is limited.
- The “exact-token gate is wrong” claim needs perceptual/ASR evidence.
- The per-shard mode oracle is not achievable without speaker/style conditioning; the paper must not present it as a text-only ceiling.

---

## 8. Next experiments

### 8.1 E1 — CB0 n-gram ablation (cheap, CPU)

`diagnose_gate_ceiling.py` now computes three additional CB0 contexts:

```text
cb0_text      character + position only
cb0_only      previous CB0 only  (context kind `cb0_prev`)
cb0_text_cb0  previous CB0 + current character  (identical to `cb0_ar`)
```

**Do not use the existing `cb0` context for this ablation.** It conditions on
the *current* CB0 and is self-leaking when the target is CB0 (it would report a
meaningless ~100%). `cb0_prev` is the legitimate temporal context.

Run the existing ceiling command on the real cache with the n-gram enabled. The new lines appear after `cb0_ar`:

```bash
python diagnose_gate_ceiling.py \
  --ckpt codeswitch_ckpt_v7_textres \
  --teacher-cache real_cache/rasa_ta \
  --shards 4 --ngram-shards 200 \
  --out eval_results_v7_textres_ceiling_ablation \
  --device cuda:0
```

```text
cb0_ar    accuracy=... coverage=...
cb0_text  accuracy=... coverage=...
cb0_only  accuracy=... coverage=...
```

`cb0_text_cb0` is in `ceiling_report.json` and equals `cb0_ar`; it is not
printed twice.

The notebook's E1 cell is resume-safe: after a session restart it loads
`eval_results_v7_textres_base_ceiling/ceiling_report.json` from disk and only
recomputes from the cache when the ablation keys are absent. It prints the
verdict before the W&B block, so a rejected key cannot hide the result.

**Measured 2026-12-14** (rebuilt 4,015-shard cache, 200 shards, 11,139 val frames):

| Context | Accuracy | Coverage |
|---|---:|---:|
| `cb0_text` (char + position) | **7.7027%** | 100% |
| `cb0_only` (previous CB0) | **12.2273%** | 100% |
| `cb0_text_cb0` (previous CB0 + char) | **11.3655%** | 100% |
| `cb0_ar` (alias of `cb0_text_cb0`) | 11.3655% | 100% |

**Verdict: TEMPORAL.** Previous-CB0 alone is 4.52 pp above text-only and above
the 8% threshold, so the pre-registered rule selects a stateful/autoregressive
CB0 draft. Two details sharpen it:

- Text-only is only 1.05 pp above the rebuilt NAR draft (`6.65%`), so the draft
  is already near the text-only information ceiling.
- Adding text to previous CB0 *lowers* accuracy (11.37% vs 12.23%), so the text
  context contributes nothing beyond the previous token at this sample size.

Caveats stand: these are teacher-forced count tables on 200 shards. A
free-running AR draft sees its own errors. E2 (teacher-forced oracle previous
CB0 into the neural draft) is still the clean neural test before the full AR
build.

If you run this command outside the notebook, the branch tip already contains
`diagnose_gate_ceiling.py` with `cb0_prev`; the notebook patch cell is a no-op on
current commits.

The three new entries are CPU-only count tables; the change does not affect the gate or the model. The local suite still passes (`180 passed, 3 warnings`).

The fresh-session notebook `CodeSwitch_TextResidual_Kaggle.ipynb` applies the
same patch to its Kaggle clone when the pushed branch predates it, pulls the
W&B artifacts, rebuilds the cache if needed, and runs this ablation
automatically.

Interpretation:

- If `cb0_only` ≈ 10–11% and `cb0_text` ≈ 5–6%, the temporal context is the main gap → AR/stateful draft.
- If `cb0_text` ≈ 10–11% and `cb0_only` ≈ 5–6%, the text encoder/alignment is the main gap → stronger text encoder.
- If both are ≈8%+ , the draft is below both; improve the text encoder first, then add state. Do not retrain the residual.
- If both are ≈5–6% and `cb0_text_cb0` ≈ 11%, the combination is needed → AR + text encoder.

Caveat: `cb0_only` and `cb0_text_cb0` are **teacher-forced** count tables — they
use the true previous CB0 at validation. A free-running AR draft sees its own
predictions, so its accuracy can be lower; a neural AR model can also generalize
beyond the count table. The ablation says whether the information exists, not
what a trained AR draft will score.

### 8.2 E2 — oracle previous-CB0 draft

E1 selected this as the next step. **Implemented 2026-12-14** as an opt-in,
teacher-forced diagnostic:

- `DraftModelConfig.prev_cb0_conditioning` (default `False`; existing
  checkpoints stay byte-compatible).
- `FrameDecoder` adds a `prev_cb0_embedding` (`codebook_size + 1` entries; the
  extra id is the null/start token) and adds it to every frame query.
- `DraftTrainer` builds `prev_cb0[:, t] = target[:, t-1]` after the targets are
  filled, uses the null id at frame 0 and padding, and passes it in training and
  validation. A regression test caught the original ordering bug (it built the
  shift before filling targets) and the padding leak.
- The frame decoder's self-attention becomes **causal** when this conditioning
  is enabled. Without that mask, query `t` could read query `t+1`, whose input is
  `target[t]` — the label. A dedicated regression test changes the next frame's
  input and asserts that the current frame's logits do not move. The causal mask
  is the minimal correct implementation and matches the eventual AR draft; it is
  a second architectural difference from the NAR baseline and must be stated in
  the comparison.
- CLI: `--draft-prev-cb0-oracle` (requires
  `--draft-frame-decoder-layers >= 1`). The free-running sanity render is
  skipped because this draft needs previous-CB0 tokens at inference.

The run changes **one variable** versus the rebuilt v6 draft: same 4,015-shard
cache, 90/10 split, seed 42, frame decoder, duration conditioning, batch 16 and
150 epochs (~40–45 min; 60-minute guard). Compare `val_top1` with the rebuilt baseline
**6.65%**, not the older 5.84% artifact.

```bash
python train_draft_distill.py \
  --skip-teacher --skip-residual \
  --teacher-cache real_cache/rasa_ta \
  --ckpt-dir codeswitch_ckpt_e2_prevcb0 \
  --device cuda:0 --dtype fp16 --seed 42 \
  --draft-frame-decoder-layers 1 \
  --draft-duration-conditioning --draft-duration-loss-weight 0.1 \
  --draft-prev-cb0-oracle \
  --draft-epochs 150 --draft-batch 16 \
  --min-epochs 150 --max-minutes 60
```

**Pre-registered decision rule:** E2 passes only if `val_top1 >= 9.44%`, i.e.
the oracle recovers at least half of E1's `6.65% → 12.23%` n-gram gap. Below
that, do **not** build the free-running AR draft yet; diagnose under-training or
alignment first. E2 is an oracle, not a deployable draft: it must not be
gate-evaluated and its number is not a quality claim.

The notebook's E2 cell is resume-safe: it refreshes the branch, reuses an
existing `codeswitch_ckpt_e2_prevcb0` checkpoint instead of retraining, prints
the verdict before W&B, and writes `runs_notes/e2_prevcb0.json`.

### 8.3 E3 — speaker/style conditioning

If the data can supply a speaker embedding or reference audio, add it to the draft and compare `p` to the per-shard mode oracle (16.57%). If `p` rises toward 15%, the acoustic-identity hypothesis is confirmed. If not, the draft's text encoder is the bottleneck.

### 8.4 E4 — soft/top-k interface

Feed the residual the draft's top-k CB0 distribution (expected embedding or mixture) instead of a hard argmax + scalar confidence. Measure `w` and `c`. If `w` rises above ~2.5%, the hard interface is a bottleneck and should be combined with the stateful draft.

### 8.5 E5 — entropy / perceptual

Train a strong AR CB0 model on the full 6 h. If its held-out top-1 plateaus below ~15%, the gate's `p=29.7%` is likely unreachable without acoustic conditioning. Pair with an ASR/perceptual evaluation to test whether exact-token accuracy is the right metric.

### 8.6 Stop rules

- If `p` after the stateful/conditioned draft is `<14%`, do not retrain the residual; the gate cannot pass at the plausible `c/w`.
- If the residual retrain gives `c<18%` or `w<2.5%`, do not run the 60-utterance eval.
- If the gate is `<5%`, record the exact failure and stop; do not tune the residual further.
- Any gate re-scope requires explicit sign-off and must be recorded as a scope change, not a pass.

---

## 9. Artifact index

### 9.1 Reports

| Artifact | Path |
|---|---|
| v7 gate | `runs_docs/codeswitch_v7_textres_rasa_ta/eval_results_v7_textres_gate/diagnostic_report.json` |
| v7 decomposition | `runs_docs/codeswitch_v7_textres_rasa_ta/eval_results_v7_textres_ceiling/ceiling_report.json` |
| v7 base gate | `runs_docs/codeswitch_v7_textres_rasa_ta/eval_results_v7_textres_base_gate/diagnostic_report.json` |
| v7 base ceiling / n-gram | `runs_docs/codeswitch_v7_textres_rasa_ta/eval_results_v7_textres_base_ceiling/ceiling_report.json` |
| Checkpoint meta | `runs_docs/codeswitch_v7_textres_rasa_ta/codeswitch_ckpt_v7_textres/meta.json` |
| Main truth record | `CONSOLIDATED_CONTEXT.md` |
| v7 runbook | `plans/014-real-data-duration.md` |
| Notebook | `CodeSwitch_TextResidual_Kaggle.ipynb` |
| E1 ablation output (created by the notebook) | `runs_notes/e1_cb0_ablation.json` |

### 9.2 Checkpoints

- `codeswitch_ckpt_v6_6h` — 6 h draft/residual/meta.
- `codeswitch_ckpt_v6_lrfix` — LR-floor checkpoint/meta.
- `codeswitch_ckpt_v6_dur05` — duration-weight checkpoint/meta.
- `codeswitch_ckpt_v6_wiki` — WIKI draft checkpoint/meta.
- `codeswitch_ckpt_v7_textres` — v7 text/confidence residual (15.50M), FAIL.

### 9.3 W&B

| Run | ID |
|---|---|
| v7 diagnostics | `728w3ok9` |
| v7 train | `4e0k60z2` |
| v7 gate | `16aklys4` |
| Pilot data | `gd4ea2go` |
| Pilot train | `ucsyx8e0` |
| Pilot gate | `qg3pnhk5` |
| 6 h prep | `ck8i90t6` |
| 6 h draft | `92gb8bnm` |
| 6 h gate | `c3w0vxxy` |

The stored W&B key used on Kaggle returned `401` on 2026-12-13. The notebook now
verifies the key with an `Api().viewer` probe at login and flips to offline mode
on any auth error; the checkpoint/cache chain then falls through to Hugging Face
or the local rebuild instead of aborting. Every `wandb.init` also passes
`mode="offline"` explicitly, because setting `WANDB_MODE` after the wandb session
has started is ignored and otherwise retries the rejected key. A rejected key
only costs the artifact pull and the online run record, not the run. Rotate the
key before relying on W&B pulls.

---

## 10. Change log — what I got wrong, and what changed

This record is intentionally explicit about the evolution of the diagnosis.

1. **“The draft-CB0 source is the bottleneck.”** The 2×2 rejected the simple version: true CB0 + draft confidence still fails (2.553%). The confidence channel is the proximate cause.
2. **“Confidence calibration is the lever.”** False. Forcing confidence to 1.0 on draft CB0 makes the gate worse (1.458% vs 2.437%). The confidence gate is protective, not the bug.
3. **“Run the duration retrain.”** It cannot pass: the oracle-duration ceiling is `p=9.83%` → `rd_a=2.63%`. The prior weight-0.5 run also made top-1 worse. It is a diagnostic only.
4. **“Freeze the residual and fix the draft.”** Draft-only cannot pass at the current `c/w` unless `p=29.7%`. A realistic draft gets 15–20% → 3.3–3.8%. The residual must be retrained on the better draft.
5. **“The NAR draft is the whole story.”** The per-shard mode analysis adds a deeper layer: CB0 carries speaker/style identity, and the text-only draft cannot know it. The n-gram and the mode oracle are the evidence. The full story is **acoustic underdetermination + temporal context + interface co-adaptation**.
6. **“A two-pass refiner is enough.”** Unlikely. The refiner sees the draft's predicted previous CB0, not the true one; it captures maybe half the n-gram signal. Expected `p=10–12%`, gate ~4.0–4.4% after a residual retrain. Full AR or speaker/style conditioning has a better chance.
7. **“The `cb0` n-gram context measures temporal context.”** False. The `cb0` and `text_cb0` contexts use the *current* CB0, so for a CB0 target they are self-leaking and would report a meaningless ~100%. The E1 ablation uses `cb0_prev` (previous CB0 only) and compares it with text-only and previous-CB0+text. The fresh-session notebook applies this patch to its Kaggle clone because the pushed branch predates it.

The consistent conclusion: **the next experiment must be a draft-side information change, not another residual hyperparameter.**

---

## 11. One-paragraph answer to “why is this happening?”

The system factorizes codec-token generation into a text-only NAR draft for CB0 and a CB0-conditioned residual for CB1–8. That factorization assumes CB0 is a text-predictable semantic variable. It is not: CB0 is an acoustic code carrying speaker/style identity and strong temporal correlation. The draft cannot see the previous CB0 token, so it collapses to the global mode; it cannot see the speaker/style, so it mismatches the per-shard mode. The residual, trained on teacher CB0, sees a draft that is wrong 92% of the time and rationally learns to ignore it; the confidence gate suppresses CB0 even when the true CB0 is supplied. The gate is therefore measuring an information gap and a co-adaptation collapse, not a missing hyperparameter. The fix is a stateful/conditioned draft plus a residual retrained on that draft; the research contribution is the diagnostic decomposition and the demonstration that exact-token gates conflate acoustic identity with text fidelity.

---

*End of record. The gate remains `rt_a >= 5%` and `rd_a >= 5%`. No B/C quality claim is valid until it passes and the 60-utterance evaluation is run.*
