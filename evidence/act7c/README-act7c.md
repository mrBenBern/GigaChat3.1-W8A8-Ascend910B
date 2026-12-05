# act7c — верификация перед issue (06.12, задача 956107, CANN 8.2.RC2, vllm 0.11.0 + vllm-ascend 0.11.0, torch 2.8.0/torch_npu 2.8.0.post5, transformers 4.57.4)

Цель: добить доказательства до «жалоба не отбивается» (матрица без шима, официальный чекпойнт, детерминизм, версия апстрима).

## ГЛАВНАЯ НАХОДКА — курок воспроизведён дословно

Ванильный vllm-ascend 0.11.0 (без нашего шима) + W8A8 (int8 KV) + PC ON + повтор префикса → жёсткий 500 на каждом запросе с хитом:

```
vllm_ascend/quantization/w8a8.py:440
elif attn_metadata.attn_state == AscendAttentionState.PrefillCacheHit:
    raise NotImplementedError("kv cache int8 are not implemented for PrefillCacheHit")
```

Воспроизводится на ОБОИХ шедулерах:
- serve A: AscendScheduler (`ascend_scheduler_config enabled`) + PC ON + бюджет 65536 → SCORE 0/40, все 500
- serve B: дефолтный V1 + PC ON + бюджет 65536 → SCORE 0/40, все 500

Файлы: burst_giga-van-a.json, burst_giga-van-b.json, serveA_key.txt, serveB_key.txt.

## Криминалистика версии

- mla_v1.py установленного pip vllm-ascend 0.11.0 (59075 байт) = файлу тега v0.11.0: **0 упоминаний PrefillCacheHit**, нет и строки «Unexpected path» (другая генерация файла, до f286265).
- Состояние при этом активно ставится: model_runner_v1.py:1633 `attn_state = PrefillCacheHit`; обрабатывается в attention_v1.py:663, torchair, ms_split — но НЕ в mla_v1 и НЕ в w8a8 (там raise).
- Апстрим-фикс f286265 (#1498, 30.06.2025) добавляет PrefillCacheHit в ветки mla_v1 — есть на main, ОТСУТСТВУЕТ в релизной линии v0.11.0.
- ИСПРАВЛЕНИЕ моей прошлой ошибки: «фикс содержится в v0.11.0» было неверным чтением compare («behind» = тег ПОЗАДИ коммита). Подтверждено побайтовым сравнением.

## ИСПРАВЛЕНИЕ интерпретации act7b

«Порча в апстримной ветке PrefillCacheHit при 8-way» — неверно. На самом деле:
- шим v6/v6d ОБХОДИЛ raise w8a8 (маршрутизовал хиты в свой ctx-merge / fresh-путь);
- на дефолтном шедулере обход шима реально портил вывод (7/40, мусор настоящий — «французский поцелуй» на математику);
- на AscendScheduler шим обходил кэш ЦЕЛИКОМ (CTXINFO=0, FRESHVAR=130) → ответы фактически чистые (32/40 strict; BAD-выборка = артефакты регэкспов: «Да», «кот», «\.», «слово.» + 1 спорный «одиннадцать миллионов…»).
- апстримный PrefillCacheHit-путь в наших тестах ни разу не исполнялся — ваниль падает раньше (raise).

## Матрица (бурст 40, greedy, одинаковые промпты с общим шаблоном ~1034 ток)

| Конфиг | Счёт | Примечание |
|---|---|---|
| vanilla + AscendScheduler + PC ON | **0/40** (500) | raise w8a8:440, детерминировано |
| vanilla + default V1 + PC ON | **0/40** (500) | то же |
| + shim v6d + default + PC ON (act7b) | 7/40 | настоящая порча (ctx-merge шима) |
| + shim v6d + AscendScheduler + PC ON (act7b) | 32/40 strict (~39/40 вручную) | кэш обойдён шимом |
| PC OFF + бюджет 16384 (act6, дважды) | **40/40** | рабочий режим |

## Побочно: официальный MLA-чекпойнт не стартует на этом стеке

DeepSeek-R1-Distill-Qwen-1.5B (ModelScope, официальный, bf16) + eager + PC OFF → 0/40, все 500:
`E89999: When layout is TND, not support Page Attention [prompt_flash_attention_tiling.cpp] FusedInferAttentionScore do tiling failed` — ограничение кернела CANN 8.2.RC2; тумблер VLLM_ASCEND_MLA_PA существует, но активен только в torchair-пути. Отдельный факт для CANN-мэппинга, в issue vllm-ascend не идёт.

## Материал для issue (по слову TA)

Title (набросок): [Bug][v0.11.0] W8A8 int8 KV cache: prefix-cache hit (PrefillCacheHit) raises NotImplementedError; MLA fix #1498 missing from v0.11.0
Body: точный raise + repro (любая W8A8-модель с int8 KV, PC ON, повтор префикса, любой шедулер) + матрица + факт отсутствия f286265 в v0.11.0 (побайтово) + якоря #1498/#22944/#20827/#23545.
Просьба: обработать PrefillCacheHit для int8 KV (или явно документировать/ватьейтить PC ON при int8 KV) и/или бэкпорт фикс-ветки mla_v1.
