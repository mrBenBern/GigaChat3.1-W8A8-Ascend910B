# АКТ 10 — GigaChat3.1-10B-A1.8B на Ascend 910B3: vLLM 0.30.0 / CANN 9.2.1 (13–14.12.2026)

**Статус:** второй акт (первый — `docs/ACT-INFERENCE.md`, vllm-ascend 0.11.0 + шим). Все цифры ниже — собственные замеры на HiDevLab (昇腾社区), Ascend 910B3 64 ГБ.

## Площадка и стек

- **Железо:** 1× Ascend **910B3** 64 ГБ HBM, драйвер 26.2.rc1 (HiDevLab, карточные часы).
- **Образ vLLM-Ascend 0.30.0:** CANN **9.2.1**, torch 2.10.0 + torch_npu **2.10.0.post7**, triton 3.6.0 (+ascend), vllm **0.30.0** + vllm-ascend **0.30.0** (editable).
- **Модель:** `ai-sage/GigaChat3.1-10B-A1.8B` (main = FP8-block, 12.3 ГБ): 26 слоёв (`num_hidden_layers`), 64 routed + 1 shared экспертов, MLA (kv_lora 512, qk_nope 128, qk_rope 64, **v_head_dim 192**), MTP-голова 1 слой, контекст до 256k.
- **Env:** `source /usr/local/Ascend/ascend-toolkit/set_env.sh` + `source /usr/local/Ascend/nnal/atb/set_env.sh` (ATB обязателен); python 3.12.16.

## Что заработало нативно

- `npu_moe_gating_top_k` (профиль GigaChat: E=64, G=8, kg=4) — **PASS нативно**. Блокер 561002 из акта 9 снят обновлением CANN; шим v8 не нужен. Пакетов torchair/npugraph_ex в образе 0.30.0 нет — граф-режим здесь только ACL graph.
- MLA на 0.30.0 сервится FISA — краш `AtbRingMLAGetWorkspaceSize` из акта №1 на этом стеке не воспроизводится.

## Четыре патча (дифф 156 строк, `/workspace/patches_910b3_giga.diff` на среде)

1. `config.json`: `routed_scaling_factor` 1 → 1.0 (pydantic strict в 0.30.0).
2. `fp8_block.py`: **LUT-декод FP8** — FP8-касты на 910B3 не поддержаны вообще (561103): `uint8 → int64 → gather` по LUT-256 float32, побитово точен.
3. `mla_v1.py`: `assert` «kv_b_proj обязан быть Unquantized» ослаблен до проверки dtype (вес уже резолвится в bf16 веткой `_is_absorbed_by_attention`).
4. `mla_v1.py`: **cat-ветка FISA при `v_head_dim > qk_nope_head_dim`** (11 call-sites) — GigaChat v_head 192 против DeepSeek-овских 128 ломал инвариант D_q ≥ D_v у `aclnnFusedInferAttentionScoreV3`.

## Скорость (ACL graph replay active; старт 84–85 с)

| Метрика | Значение |
|---|---|
| Decode ×1 | **103.6 tok/s** (256 ток, 5 прогонов 99.4–105.4); 1024 ток — 105.1; стресс-стенд — 102.9 |
| Aggregate ×2 / ×4 | 190.1 / **329.5 tok/s** (масштаб 3.2×), ошибок 0 |
| Prefill | 1572 (1k) → 5745 (4k) → **11 352** (12k) → 9195 (28k) tok/s |
| Soak 603 с | 612 запросов, 0 ошибок; HBM без утечек (пики 61.2–63.0 ГБ), ≤59 °C |
| bf16 @conc32 | **1316 tok/s** |

## int8 W8A8 — реквант из FP8-block (11.9 ГБ)

Собственный конвертер: официальный FP8-block → compressed-tensors **W8A8_DYNAMIC** (per-channel weight, per-token act); чекпойнт 11.9 ГБ (`/workspace/giga31_int8`).

- **Корень 12 итераций — формат:** `quantization_config.format` должен быть **значением** enum с дефисом **`"int-quantized"`**, не именем `"int_quantized"` (helper сравнивает со значениями `CompressionFormat`, иначе extraction не читает `input_activations`). Фикс — 2 строки `config.json`; после него **чистый апстрим 0.30.0** поднимает чекпойнт как W8A8_DYNAMIC (PURE_UPSTREAM_OK), старт 70–80 с.
- **Бенч (0 ошибок):** decode ×1 = **104.2** (105.8/102.8/103.7/104.8/104.0) — паритет bf16; conc4 = **340.9**; conc8 = **602.5**; conc32 = **1854**.
- **int8 — батч-рычаг:** bf16@32 1316 → int8@32 1854 = **+41 %** на батче; на потоке 104.2 против 102.9 — в разбросе (неотличим).

## MTP (AscendMtpProposer, temp-0)

| Конфигурация | decode ×1 | acceptance |
|---|---|---|
| без MTP | ~111 | — |
| **K=1** | **109.1** (паритет) | **0.725**, mean length 1.72 |
| K=3 | 93.6 (−16 %) | коллапс 0.731 / 0.133 / 0.022 (однослойная голова) |

- **На батче-32 (K=1):** bf16 1316 → **1767** (+34.3 %); int8 1854 → **2284** (+23 %); 0 ошибок.
- **Экономика:** заголовок «12.2 ₽/M < H100-BF16 12.9» отозван 27.12 — абсолюты conc32 лизозависимы: та же конфигурация давала 2284 (14.12) и 1350–1430 (заезды 20–21.12) в разных сессиях HiDevLab (±40 %). Живые внутрисессионные рычаги: int8 +41 % к bf16 (1854 против 1316), MTP +23 % (факторная 2×2 заезда 20.12). Оценка владения ~100 ₽/карт-ч — параметр модели себестоимости, а не замер.
- **Вердикт:** MTP off на потоке (паритет), **ON на батче**.

## Качество кванта: teacher-forcing

Протокол: 30 последовательностей × ~256 ток (корпус — собственные bf16-генерации, temp 1.0), 8268 позиций; метод `echo:true + logprobs:1` в completion API 0.30.0.

- argmax agreement — метрика отозвана 27.12: в teacher-forcing vLLM сэмплированный токен всегда стоит в top_logprobs, «1.000 (8268/8268)» — таутология протокола, а не свойство кванта;
- mean logP: bf16 **−1.9419** / int8 **−1.9884** → **PPL_int8/PPL_bf16 = exp(0.0465) = 1.0475** — int8 на ~4,75 % хуже по перплексии (честная цена за ×1,5 скорости; прежнее «0.9545, в шуме» — перевёрнутая величина, исправлена);
- формулировка после ретракшна: «argmax-совпадение — таутология протокола; сдвиг уверенности замерен mean logP и составляет −4,65 % к bf16 — порядок величины честен для W8A8; корпус margin-смещён, эффективное N = 30 последовательностей»;
- `code.task`: оба кода исполняются (два корректных решения разных трактовок — не порча).

## Граф-режимы

- **ACLGraph** — рабочий дефолт (все цифры выше на нём).
- **npugraph_ex НЕ активировался:** hash-факторы компиляции печатают `enable_npugraph_ex: False` во всех логах (арбитров несколько: hardware-профиль A2 без NPUGRAPH_EX, `VLLM_USE_BREAKABLE_CUDAGRAPH`, CompilationMode); путь объявлен deprecated. Флаг в конфиге — не доказательство включения.
- **Breakable ACLGraph** (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`) — работает: старт 75 с, ×1 ~111.8, conc32 1321.6 (паритет с aclgraph).
- **Breakable + MTP → ERR00007** (torch_npu 2.10.0.post7: «Cannot register the state during capturing stage») — баг адаптера, не граница железа: Ascend/pytorch #182 (воспроизведён и на 950DT). MTP прод-путь остаётся aclgraph.
- **static_kernel на 0.30.0 не активируется** по построению: RFC #20841 (piecewise-путь Breakable гасит static); warmup для Breakable — только в v0.34.0rc1.

## Ограничения и открытые вопросы

- 0.34.0rc1 несёт тот же torch_npu 2.10.0.post7 — ERR00007 апгрейд плагина не двигает.
- 256k-контекст — только conc1: MLA KV = (512+64)×26×2 Б = 29.3 КБ/ток → 7.3 ГБ/поток.
- prefix cache под батчем в этом акте не трогали (для конкурентной подачи — `--no-enable-prefix-caching`).
- static_kernel/MRV2-эксперимент (`VLLM_USE_V2_MODEL_RUNNER=1 + Breakable + MTP K=1`) — гипотеза обхода ERR00007, не прогонялась.

## Артефакты на среде (`/workspace`)

`patches_910b3_giga.diff` · `int8_bench_results.json` · `tf_corpus.json`, `tf_int8.json`, `tf_bf16.json`, `tf_final.json` · `breakable_bench.json` · `int8_vs_bf16_diff.txt`, `int8_vs_bf16_report.json` · `serve_*.log`.

## Ссылки

- Issue `vllm-project/vllm-ascend` **#24161** (RingMLA-краш на 0.11/0.13; обновлено 14.12 матрицей 0.30.0/9.2.1 и предложением PR на dims-guard) · `vllm-project/vllm-ascend` **#24775** (int8 C8 legacy; закрыт 08.12) · `Ascend/pytorch` **#182** (ERR00007; наш 910B3-репро, комментарий 14.12).
