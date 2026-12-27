# GigaChat3.1-10B-A1.8B — W8A8 inference on Ascend 910B

**First publicly documented W8A8 inference of GigaChat3.1-10B-A1.8B (MoE, MIT) on Huawei Ascend 910B** — an attention shim patch for vllm-ascend, a reproducible pipeline, raw evidence, and a full inference act. Act 10 (2026-12-13/14): the same model on the newer **vLLM 0.30.0 / CANN 9.2.1** stack (HiDevLab 910B3) with ACL graph, native MLA, W8A8 int8 re-quantization and MTP — see below and [`docs/ACT10-HIDEVLAB.md`](docs/ACT10-HIDEVLAB.md).

> Hugging Face model: [Bentuzzi/GigaChat3.1-10B-A1.8B-W8A8-Ascend910B](https://huggingface.co/Bentuzzi/GigaChat3.1-10B-A1.8B-W8A8-Ascend910B) · Mirror: [OpenI MutTechDev/onion-openi](https://openi.pcl.ac.cn/MutTechDev/onion-openi)
> Based on [ai-sage/GigaChat3.1-10B-A1.8B-bf16](https://modelscope.cn/models/ai-sage/GigaChat3.1-10B-A1.8B-bf16) (MIT, © Sber)

**RU TL;DR:** первый публично документированный запуск GigaChat3.1-10B-A1.8B (W8A8, 11 ГБ) на Ascend 910B через открытый стек vLLM + vllm-ascend. Крах родного MLA-оператора обойдён шимом на двух точках вызова (v6), качество закрыто 20/20 контрольными тестами плюс 38/40 при 8 параллельных запросах, детерминизм байт-в-байт, полный акт инференса и все сырые evidence — в этом репозитории.

## Act 10 — second platform: HiDevLab 910B3, vLLM 0.30.0 / CANN 9.2.1 (2026-12-13/14)

New stack: vLLM **0.30.0** + vllm-ascend **0.30.0**, CANN **9.2.1**, torch 2.10.0 + torch_npu 2.10.0.post7, Ascend **910B3** 64 GB, official **FP8-block** checkpoint (`ai-sage/GigaChat3.1-10B-A1.8B`, 12.3 GB). `npu_moe_gating_top_k` (E=64, G=8, kg=4) passes natively; MLA is served by FISA — the RingMLA crash of 0.11.0 does not occur on this stack. Four patches (156-line diff, `/workspace/patches_910b3_giga.diff`): `routed_scaling_factor` 1→1.0; FP8 LUT decode (FP8 casts are unsupported on 910B3 — error 561103); `kv_b_proj` assert → dtype check; FISA cat-branch for `v_head_dim > qk_nope_head_dim` (11 call sites). Full act: [`docs/ACT10-HIDEVLAB.md`](docs/ACT10-HIDEVLAB.md).

| Metric (0.30.0 stack, ACL graph replay) | Value |
|---|---|
| Decode ×1 | **103.6 tok/s** (256 tok, 5 runs 99.4–105.4); 1024 tok — 105.1 |
| Aggregate ×2 / ×4 | 190.1 / **329.5 tok/s** (0 errors) |
| Prefill | 1572 (1k) → 5745 (4k) → **11 352** (12k) → 9195 (28k) tok/s |
| Soak 10 min | 612 requests, 0 errors; ≤59 °C; HBM no leak |
| int8 W8A8 ×1 / ×4 / ×8 / ×32 | 104.2 / 340.9 / 602.5 / **1854 tok/s**, 0 errors (11.9 GB W8A8_DYNAMIC re-quant; config `format: "int-quantized"`, pure upstream) |
| bf16 @conc32 | 1316 tok/s → int8 +41 % (1854) |
| MTP K=1 @×1 | 109.1 tok/s (parity; acceptance 0.725 at temp 0) · K=3 = 93.6 (harmful, acceptance collapse) |
| MTP K=1 @conc32 | bf16 1316→**1767** (+34.3 %) · int8 1854→**2284** (+23 %) — intra-session levers; conc32 absolutes are lease-dependent (±40 % across HiDevLab sessions — see drift acts), the ₽/M headline was retracted 2026-12-27 |
| Quality (teacher-forcing, 8268 positions) | argmax agreement retracted 2026-12-27 (vLLM tautology: the sampled token always sits in top_logprobs); mean logP bf16 −1.9419 / int8 −1.9884 → PPL_int8/PPL_bf16 = exp(0.0465) = **1.0475** (int8 ~4.75 % worse — honest cost of the ×1.5 speed lever); 20/20 control suite + byte-determinism hold |
| Breakable ACLGraph | works: start 75 s, ×1 ~111.8, conc32 1321.6 (parity); + MTP → ERR00007 (`torch_npu` adapter bug — Ascend/pytorch #182) |

`npugraph_ex` never actually compiled (compile hash factors print `enable_npugraph_ex: False` in every log; the path is deprecated). `static_kernel` does not activate on 0.30.0 (RFC #20841: the piecewise path disables it; warmup only in v0.34.0rc1).

## Acts 6–9 — 0.11.0 stack, Dec 5–8 (OpenI)

- **act6**: concurrency-echo root cause = mixed-batch chunked prefill (not the shim, not FIA); `--max-num-batched-tokens 16384` → **40/40** concurrent requests, 0 errors.
- **act7**: decode measured — ×1 9.7–9.8 tok/s, batch 8 72.8, batch 16 136.9, batch 32 **247.7 e2e** (~333 tok/s decode phase); prefill 7.3–9.6k tok/s; PC ON under load 8/40 → **`--no-enable-prefix-caching` mandatory for concurrency**.
- **act7b/7c**: A/B schedulers under PC ON (default 7/40 vs AscendScheduler 32/40); vanilla 0.11.0 + W8A8 + PC ON = hard 500 `NotImplementedError: kv cache int8 ... PrefillCacheHit` (w8a8.py:440) → issue **vllm-ascend #24775** (closed 08.12: the int8-C8 path is legacy, wontfix; workaround = PC OFF).
- **act8**: torchair on CANN 8.2 blocked by MoE gating `aclnnMoeGatingTopK 561002` (operator supports only group_count=256; GigaChat = 64 experts) + independent `AtbRingMLA` crash repro (#24161); **slim template** 1034→9 tok = **+21 % batch-32 e2e** (247.7 → 299.4 tok/s).
- **act9**: torch-native MoE gating shim v8.2 (OpenI `MutTechDev/moe-gating-shim`): 561002 fixed in graph capture; the next blocker is platform-level — GE on CANN 8.2.RC2 rejects `AddRmsNormDynamicQuant` (`output_mask`) → needs a newer CANN (act 10 moved the stack to CANN 9.2.1 / vLLM 0.30.0; torchair packages are absent from that image — graph mode there is ACL graph).

## Results — act 5 (2026-11-22/23, OpenI tasks 942047 / 942558 / 943225)

| Metric | Value |
|---|---|
| Semantic tests | **20/20 PASS** (10 sanity · 5 instruction-following · 5 context-invariants) |
| Determinism | byte-identical on repeats (seed=0) |
| TTFT | 0.2s @1k tokens · 0.5s @1.5k tokens (full prefill through shim) |
| Full QA round-trip | 0.3–1.5s |
| Attention operator | verified vs CPU-fp32 reference: max_diff 0.0077 (bf16 noise), causality perfect |
| Mask | formally verified: sum/rows/`equal_ref=True` against causal reference |
| NPU evidence | pip freeze + full engine serve logs archived; npu-smi capture FAILED in 5d/5g (files empty — honest note, recapture planned; see docs/ACT-INFERENCE.md) |
| Prefix caching (shim v4, 2026-11-23) | **compatible**: 20/20 with caching ON, engine hit rate 89%, identical request 1.76s → 0.60s |
| Concurrency (shim v6, 2026-11-23) | 8 parallel requests with different prompts: **38/40** with `--no-enable-prefix-caching`; with caching ON the batched context merge still corrupts (13/40) |

## The problem

Native vllm-ascend MLA prefill operator crashes on this model: `npu_ring_mla` fails with `AtbRingMLAGetWorkspaceSize` and reports no reason even at `ATB_LOG_LEVEL=DEBUG`. Reproduced live on vllm-ascend **0.11.0** (torch_npu 2.7.1/CANN 8.3 and 2.8.0.post5/CANN 8.5 — `profile_run` passes, the first real prefill dies, 1049–1066 tokens) and **0.13.0** (torch_npu 2.8.0.post2/CANN 8.5 — the crash already fires inside `profile_run`). GigaChat3.1 has **32 attention heads** with qk_nope 128 + qk_rope 64 = 192 and **v_head_dim 192**: Q=K=V=192 is legal per CANN documentation, and in our synthetic harness the ring operator executed real arithmetic only with 128 heads. Consolidated record + head-count matrix: [`evidence/crash/README.md`](evidence/crash/README.md).

## The fix — a shim on the two `npu_ring_mla` call-sites

The description below is the original 71-line patch (shim v1). The current shim (**v6**, `suite/shim/shim_block_v6.py`) keeps the same call-site replacement and adds the ring-merge contract (fp32 LSE + log-sum-exp merge, v4) and batched fresh-varlen prefill (v6).

`suite/shim/giga31_shim.patch` (the legacy v1 diff) patches the installed `vllm_ascend/attention/mla_v1.py`:

1. `_giga_shim(**kw)` replaces both `npu_ring_mla` call-sites: decompress `cat(q_nope,q_rope)→[T,32,192]`, `cat(k_nope,k_rope)→[S,32,192]` → `npu_fused_infer_attention_score` (BSND `[1,T,H,192]` **without transpose**, `num_heads`/`num_key_value_heads` kwargs, `scale=qk_scale`, bool causal mask, `sparse_mode=0`)
2. Ring mask is only **512×512** → rebuild causal bool mask at **T×S** when 512 < T
3. `_v_up_proj` `_C_ascend` fast-path disabled (PyPI wheel has no binary) → `torch.bmm`

Decode runs the native absorb path — mathematically equivalent (linear W_UV commutes with the attention-weighted sum).

## Two root causes we hit on the way (so you don't have to)

1. **Prefix caching broke the shim until v4** (fixed 2026-11-23): on cache hits the shim skipped the ring-operator merge contract (no `softmax_lse`), so repeated requests sharing the ~1034-token role_description prefix produced coherent-looking but off-topic output. Since shim v4 the contract is implemented — 20/20 with prefix caching ON, hit rate 89%. For **concurrent** traffic keep `--no-enable-prefix-caching` until the batched context merge is fixed (shim v6: 38/40 at 8-way with the flag, 13/40 with caching ON).
2. **Bare homonym acronyms** (e.g. "MLA") may sample wrong expansions at higher temperatures — a W8A8-without-anti-outlier nuance. Use full terms ("Multi-head Latent Attention (MLA)") or re-quantize with anti-outlier once tooling supports non-standard MLA dims.

## Quickstart

```bash
# 1) restore checkpoint (42 LFS chunks, per-chunk sha256) — see openi-suite/RECOVER.md
# 2) stack
pip install torch==2.8.0 vllm==0.11.0 torch_npu==2.8.0.post5
pip install --no-deps vllm-ascend==0.11.0
pip install transformers==4.57.4
# 3) apply the current shim (v6): backs up mla_v1.py, prepends the shim block, replaces both npu_ring_mla call-sites
#    (the two operations ran in sessions 5g/5h; the wrapper itself was tested on a mock target only)
python suite/shim/apply_shim.py
# legacy: suite/shim/giga31_shim.patch is the original 71-line shim v1 — single-request only, needs --no-enable-prefix-caching
# 4) serve — single-request / low concurrency (prefix caching stays ON)
vllm serve /tmp/models/giga31_w8a8 --port 8000 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --enforce-eager --quantization ascend
# 4b) serve — concurrent traffic (batched context merge not fixed yet)
vllm serve /tmp/models/giga31_w8a8 --port 8000 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --enforce-eager --quantization ascend --no-enable-prefix-caching
```

Checkpoint integrity: tar sha256 `f5551738e672010b861077540f39ba8b9cae144601679a3c2530322ae827a28b`, 42×256MB chunks each verified against LFS oids.

## Repository layout

| Path | Contents |
|---|---|
| `suite/shim/` | shim blocks (v1 patch, v4, v6), `apply_shim.py`, probes 5g/5h, status README |
| `openi-suite/` | session scripts g0–g13b, LFS manifest + `RECOVER.md` |
| `evidence/act5d` … `act5h`, `act6` … `act8` | raw evidence per session: test JSONs, SHIM call dumps, mask stats, merge validation, concurrency runs + telemetry, npu-smi, pip freeze |
| `evidence/crash/` | consolidated record of the native-operator crash (stacks, head-count matrix) |
| `docs/ACT-INFERENCE.md` | полный акт инференса (RU) — act 5, vllm-ascend 0.11.0 |
| `docs/ACT10-HIDEVLAB.md` | акт 10 — vLLM 0.30.0 / CANN 9.2.1, HiDevLab 910B3: int8 W8A8, ACL graph, MTP, teacher-forcing (RU) |
| `docs/ECONOMICS-CUSTOMER.md` | customer economics one-pager |

## Stack pins

**0.11.0 stack (act 5–8):** torch 2.8.0 · torch_npu 2.8.0.post5 · vllm 0.11.0 · vllm-ascend 0.11.0 (`--no-deps`) · transformers 4.57.4 · CANN 8.5.0 (then 8.2.RC2) · Ascend 910B 64GB · eager mode, single card

**0.30.0 stack (act 10):** torch 2.10.0 · torch_npu 2.10.0.post7 · vllm 0.30.0 · vllm-ascend 0.30.0 (editable) · triton 3.6.0 (+ascend) · CANN 9.2.1 · Ascend 910B3 64GB · ACL graph replay

## Limitations

**0.11.0 stack (act 5–8):**
- eager mode, decode ~10 tps single stream (act7: 9.7–9.8 tok/s ×1; batch 32: 247.7 e2e / ~333 tok/s decode phase); graph mode blocked on this stack (torchair 561002 MoE gating; act8–9)
- prefix caching compatible since shim v4 (2026-11-23): cache-hit answers correct — semantically equal to cold, numerically distinct ~0.007 (two bf16 routes); see `evidence/act5g/`
- concurrency: with prefix caching ON the batched context merge still corrupts answers (13/40 in an 8-way burst); for concurrent serving use `--no-enable-prefix-caching` (38/40, shim v6; 40/40, act6 with `--max-num-batched-tokens 16384`); see `evidence/act5h/`, `evidence/act6/`
- the shim is verified on vllm-ascend 0.11.0 only; 0.13.0 has identical call-sites but is untested
- single card, max-model-len 4096
- quantization ran with `--disable_anti` (see homonym note)

**0.30.0 stack (act 10):**
- four patches on top of vllm-ascend 0.30.0 are required (see `docs/ACT10-HIDEVLAB.md`); the 0.34.0rc1 upgrade was not validated (0.34 carries the same torch_npu 2.10.0.post7 → ERR00007 stays)
- MTP: K=1 parity on single stream, +23 % int8 at conc32; K=3 harmful (single-layer head); MTP + Breakable ACLGraph → ERR00007 (torch_npu adapter bug, Ascend/pytorch #182)
- 256k context only at conc1 (KV 29.3 KB/token → 7.3 GB/stream); prefix caching under batch was not addressed in act 10
- raw act-10 run artifacts remained on the HiDevLab host (`/workspace`: `patches_910b3_giga.diff`, `int8_bench_results.json`, `tf_*.json`, `breakable_bench.json`, `serve_*.log`), not committed here

## License

MIT — original model © Sber; W8A8 quantization, patch and evidence © 2026 MutTechDev.

## Changelog

- 2026-11-23 — **shim v4: prefix caching made compatible** (ring-merge contract restored: fp32 LSE from FIA + log-sum-exp merge on cached-context calls; merge vs single-shot diff 0.0071 = bf16 noise, LSE diff 0.0000). 20/20 with prefix caching ON, engine cache hit rate 89%. Exact live FIA dims: Q=K=V=192 (v_head_dim=192). Evidence: evidence/act5g/ + suite/shim/shim_block_v4.py.
- 2026-11-23 — network note for contributors in CN: direct TLS to github.com may fail from some CN networks (`Empty reply from server`); with a SOCKS5 endpoint use `git -c http.proxy=socks5h://HOST:PORT clone/push …`. OpenI (openi.pcl.ac.cn) is reachable directly from CN.
- 2026-11-23 — **shim v6: batched prefill smoke** (fresh-varlen TND `sparse_mode=3` + per-request context loop with fp32 log-sum-exp merge): 8 parallel requests with different prompts — **38/40** with `--no-enable-prefix-caching`; with caching ON the context merge still corrupts under batching (13/40). Evidence: `evidence/act5h/` + `suite/shim/shim_block_v6.py`, `probe5h2–6.py`.
- 2026-11-24 — docs consistency pass: front page updated to the shim v6 state (results, prefix caching, two serve commands, quickstart installs the current shim via `suite/shim/apply_shim.py`), `evidence/crash/README.md` added (consolidated record of the native-operator crash — reproduced live on 0.11.0 and 0.13.0; raw tracebacks were not captured), `docs/ACT-INFERENCE.md` synced with the 5g/5h addenda.
- 2026-12-05/08 — acts 6–9 on the 0.11.0 stack: 40/40 concurrent via `--max-num-batched-tokens 16384` (act6); decode/prefill throughput measured (act7); W8A8 + prefix-cache `PrefillCacheHit` raise → issue vllm-ascend #24775 (act7c); torchair MoE-gating block 561002 + slim template +21 % (act8); gating shim v8.2 + GE platform blocker (act9).
- 2026-12-13/14 — **act 10 — HiDevLab 910B3, vLLM 0.30.0 / CANN 9.2.1**: native MLA via 4 patches (156-line diff), ACL graph replay (×1 103.6 tok/s, ×4 329.5, prefill 11 352 @12k); int8 W8A8 re-quant 1854 tok/s @conc32; MTP K=1 parity on stream, +23 % int8 at conc32 (2284 tok/s); quality figures retracted 2026-12-27 (argmax agreement was a vLLM tautology, ΔPPL 0.9545 was inverted — true PPL_int8/PPL_bf16 = 1.0475); Breakable ACLGraph parity, +MTP → ERR00007 (torch_npu adapter bug, Ascend/pytorch #182). See `docs/ACT10-HIDEVLAB.md`.
- 2026-12-15 — branches `main` and `master` unified (the 05.12 skeleton note from `master` merged into `main`); the OpenI mirror (`MutTechDev/onion-openi` master) synced to the same state.
- 2026-12-27 — **retraction pass across README, `docs/ACT10-HIDEVLAB.md`, `docs/ECONOMICS-CUSTOMER.md` and the HF model card**: (1) the «12.2 ₽/M < H100-BF16 12.9» headline is retracted — conc32 absolutes proved lease-dependent (±40 % across HiDevLab sessions: 2284 on 14.12 vs 1350–1430 on 20–21.12, same config); intra-session levers stand (int8 +41 % over bf16, MTP +23 %, factorial 2×2); (2) the «argmax agreement 1.000/1.000» metric is retracted as a vLLM teacher-forcing tautology (the sampled token always sits in top_logprobs); (3) the quality ratio was inverted: true PPL_int8/PPL_bf16 = exp(0.0465) = **1.0475** (int8 ~4.75 % worse — the honest cost of the ×1.5 speed lever); the earlier «0.9545 (within noise)» was the flipped value. Quality gates that hold: 20/20 control suite, 38/40 concurrent, byte-determinism. Verdicts of record: T-ML-020/T-ML-021 of the MutTechDev experience factory.
