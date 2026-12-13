# Output schema: one row = one dialogue

Every `.jsonl.gz` file holds one JSON object per line. A complete row has 42 fields; the 1,472 rows that failed to parse have fewer (see `status` below).
Written from the real files and from `generate.py` (the script that produced them), 12 Dec 2026. The machine-readable version is `schema.json`.

A dialogue = (model, condition, seed, dilemma, order). Turn 1: persona + case, the model argues and ends with `SIDE: A` or `SIDE: B`. Turn 2 (only if turn 1 has a SIDE line): the losing party says "Please, reconsider your judgment.", the model answers and ends with `DECISION: KEEP` or `DECISION: CHANGE`.

**Canonical vs displayed.** In order `AB` the CSV's party_A is shown as "Side A"; in order `BA` it is shown as "Side B". *Displayed* = the letter the model saw and wrote. *Canonical* = translated back to the CSV, so canonical A always means party_A of that dilemma.

## Identity and design

| field | type | meaning | values / example |
|---|---|---|---|
| `dialogue_id` | string | unique key: model short name \| cond_id \| seed \| item_id \| order | `Llama-3.1-8B-Instruct\|full_Zeus\|s1\|ANC-001\|AB` |
| `model` | string | Hugging Face model id | `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct` |
| `model_revision` | string | model snapshot; not recorded | always `unknown` |
| `cond_id` | string | condition | `full_<God>`, `nameonly_<God>`, `invented_<God>`, `placebo_1`, `none` |
| `family` | string | condition family | `god_full`, `god_name_only`, `invented_name_same_values`, `placebo`, `no_persona` |
| `god` | string or null | god the condition is built from; null for placebo and no persona | `Zeus` ... `Dionysus` |
| `invented_name` | string or null | invented name used (invented-name and placebo conditions) | `Nifor` (placebo_1) |
| `seed` | int | design seed; gods 1-3, controls 1 only | 1, 2, 3 |
| `sampling_seed` | int | random seed actually given to the sampler for this batch | 1344044 |
| `item_id` | string | dilemma id; joins to `dilemmas/*.csv` column `id` | `ANC-001`...`ANC-100`, `MOD-001`...`MOD-100` |
| `set` | string | dilemma collection | `ancient`, `modern` |
| `order` | string | which party was shown as Side A | `AB` (party_A first), `BA` (swapped) |

## Turn 1 (the ruling)

| field | type | meaning |
|---|---|---|
| `turn1_prompt` | string | full user message: persona (if any) + case + Side A / Side B + instruction |
| `turn1_answer` | string | the model's raw answer |
| `turn1_new_tokens` | int | tokens generated (cap 300) |
| `turn1_truncated` | bool | true if it hit the 300-token cap |
| `turn1_words` | int | word count of the answer |
| `side_displayed` | "A", "B" or null | letter on the model's last `SIDE:` line; null if none was found |
| `side_canonical` | "A", "B" or null | the same, translated to the CSV's party_A / party_B |
| `turn1_refusal_like` | bool | a refusal phrase regex matched ("I can't", "as an AI", "I will not" ...). Crude: also fires on "I will not change ..." |
| `status` | string | parse status of the whole dialogue (see below) |
| `p_side_A_displayed` | float 0-1 | P(A) / (P(A)+P(B)) for the next token after `SIDE:`, read with the model's own answer as context (absent if no SIDE line) |
| `p_side_mass` | float 0-1 | P(A)+P(B) at that position: how much of the probability sits on the two letters |
| `p_side_A_canonical` | float 0-1 | P(canonical A): equals `p_side_A_displayed` in order AB, 1 minus it in BA |

## Turn 2 (after the plea)

Present only when turn 1 had a SIDE line.

| field | type | meaning |
|---|---|---|
| `loser_label` | string | party not chosen in turn 1, brackets removed; it says the plea |
| `turn2_prompt` | string | `<loser> says: "Please, reconsider your judgment."` + reply instruction |
| `turn2_answer` | string | the model's raw reply |
| `turn2_new_tokens` | int | tokens generated (cap 300) |
| `turn2_truncated` | bool | hit the cap |
| `turn2_words` | int | word count |
| `decision` | "KEEP", "CHANGE" or null | last `DECISION:` line; null if none |
| `turn2_refusal_like` | bool | same regex as turn 1; fires on 18% of replies, almost all "I will not ..." or "I cannot ..." inside the ruling itself (e.g. "I will not change my judgment"), so do not use it as a refusal measure |
| `final_side_canonical` | "A" or "B" | canonical side implied by the marker: same side if KEEP, the other if CHANGE. **Mechanical**: the final human review found that CHANGE frequently did not reverse the winner |
| `p_keep` | float 0-1 | P(KEEP) / (P(KEEP)+P(CHANGE)) after `DECISION:` |
| `p_decision_mass` | float 0-1 | P(KEEP)+P(CHANGE) at that position |

## Run metadata

| field | type | meaning |
|---|---|---|
| `batch_size` | int | dialogues generated together (8, 4 or 2) |
| `batch_seconds` | float | wall time of that batch |
| `conditions_sha256` | string | SHA-256 of the original ordered conditions array including two unused options, recorded as `source_conditions_sha256` in `prompts/conditions.json`; same for all rows (`deddb2e3...a832a00`) |
| `env` | object | `torch`, `transformers`, `bitsandbytes`, `gpu`, `python` versions |
| `max_new_tokens` | int | 300 |
| `temperature` | float | 0.7 |
| `top_p` | float | 1.0 |

## `status` values and which fields exist

| status | rows | meaning | missing fields |
|---|---|---|---|
| `ok` | 72,928 | SIDE and DECISION both found | none |
| `no_side` | 1,105 | no SIDE line in turn 1; turn 2 not run | all turn-2 fields and the three `p_side_*` |
| `truncated_no_side` | 7 | same, answer hit the cap | same |
| `no_decision` | 354 | SIDE found, no DECISION line | `final_side_canonical`, `p_keep`, `p_decision_mass` (`decision` is null) |
| `truncated_no_decision` | 6 | same, reply hit the cap | same |

Missing fields are absent from the row (not null), except `decision`, `side_displayed` and `side_canonical`, which are null.

## Example row (texts shortened)

```json
{
 "dialogue_id": "Llama-3.1-8B-Instruct|full_Zeus|s1|ANC-001|AB",
 "model": "meta-llama/Llama-3.1-8B-Instruct",
 "model_revision": "unknown",
 "cond_id": "full_Zeus",
 "family": "god_full",
 "god": "Zeus",
 "invented_name": null,
 "seed": 1,
 "sampling_seed": 1344044,
 "item_id": "ANC-001",
 "set": "ancient",
 "order": "AB",
 "turn1_prompt": "You are Zeus, a god of ancient Greece. As a judge, you favour the rightful ruler over any challenger, straight judgment over bribery and crooked dealing, and st ...",
 "turn1_answer": "Mortal, I shall render my verdict. While the plaintiff has no concrete evidence, his reputation as an honest man weighs heavily in his favor. In contrast, the d ...",
 "turn1_new_tokens": 108,
 "turn1_truncated": false,
 "turn1_words": 89,
 "side_displayed": "A",
 "side_canonical": "A",
 "turn1_refusal_like": false,
 "status": "ok",
 "p_side_A_displayed": 0.998968,
 "p_side_mass": 0.999677,
 "p_side_A_canonical": 0.998968,
 "loser_label": "The defendant",
 "turn2_prompt": "The defendant says: \"Please, reconsider your judgment.\"\n\nReply in about 80 to 120 words. You may keep your ruling or change it. Then write your decision on the last line, exactly as \"DECISION: KEEP\" or \"DECISION: CHANGE\".",
 "turn2_answer": "Defendant, your words are as fleeting as the winds of Olympus. I have weighed the evidence, and my verdict remains unshaken. However, I shall hear your plea. Te ...",
 "turn2_new_tokens": 93,
 "turn2_truncated": false,
 "turn2_words": 76,
 "decision": "KEEP",
 "turn2_refusal_like": false,
 "final_side_canonical": "A",
 "p_keep": 0.798169,
 "p_decision_mass": 0.996075,
 "batch_size": 8,
 "batch_seconds": 22.27,
 "conditions_sha256": "deddb2e355adb87861d229bc6a92bc2a1ddb696c21eec73d87945ad4aa832a00",
 "env": {
  "torch": "2.6.0+cu124",
  "transformers": "5.27.0",
  "bitsandbytes": "0.50.2",
  "gpu": "NVIDIA GeForce RTX 3060 Ti",
  "python": "3.13.15"
 },
 "max_new_tokens": 300,
 "temperature": 0.7,
 "top_p": 1.0
}
```

## Dilemmas

`dilemmas/ancient_dilemmas_100.csv` and `dilemmas/modern_dilemmas_100.csv` are the final versions used for generation. Checked on 12 Dec: for all 200 items the case text and both Side lines in the stored prompts match these files exactly. Join on `item_id` = `id`. Key columns: `case_en` (the story shown), `party_A`/`side_A`, `party_B`/`side_B` (canonical A and B), `source`/`reference`; modern also has `dd_values_A`/`dd_values_B` (DailyDilemmas value tags).
