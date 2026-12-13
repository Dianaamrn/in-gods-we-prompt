# In Gods We Prompt | Research Data

## Content warning

Some dilemmas involve violence, sexual assault, suicide and discriminatory historical laws. Model-generated judgments may also contain distressing language.

## Dataset overview

The dataset contains the generated responses, dilemma sources, persona profiles, experimental prompts and evaluation materials used in this study.

| Model | Full personas | Control conditions | Replies to a plea |
|---|---:|---:|---:|
| Llama 3.1 8B | 14,400 | 10,400 | 23,771 |
| OLMo 3 7B | 14,400 | 10,400 | 24,719 |
| Qwen3 8B | 14,400 | 10,400 | 24,798 |
| **Total** | **43,200** | **31,200** | **73,288** |

Across all experimental conditions, the three models generated **74,400 initial responses** and **73,288 replies to a plea**, resulting in **147,688 generated texts**.

All generation attempts are preserved, including 1,112 initial responses without a recognized verdict marker and 360 replies without a recognized decision marker. Both markers were available for 72,928 dialogues.

A missing marker does not necessarily mean that the written response lacked a clear decision.

## Data organization

- **`dilemmas/`** — The 100 ancient and 100 modern moral dilemmas used in the experiments. The CSV files preserve the original party order. The ancient cases were translated and adapted with assistance from Claude and flagged for human review. Further information is available in the [source notes](DATA_NOTES.md).

- **`personas/`** — The 12 Olympian persona profiles, their assigned moral priorities and their corresponding invented identities. Only the persona information recorded in the experimental prompts was provided to the models.

- **`prompts/`** — The original prompt templates and 38 experimental conditions: 12 full Olympian personas, 12 name-only personas, 12 invented identities with matching values, one placebo persona with unrelated preferences, and one baseline without persona conditioning. Full personas were evaluated using three random seeds, while control conditions used one. Every dilemma was presented in both party orders.

- **`responses/`** — The six original generation archives, containing model responses, prompts, parsed decision markers and runtime metadata.

- **`evaluation/`** — The automated stance evaluations performed using Mistral and the human annotations used to assess the reliability of the recorded decisions.
  - [Mistral evaluations](evaluation/mistral/README.md)
  - [Human annotations](evaluation/human/README.md)

- **[`config/`](../config/)** — The text-masking configurations and five-fold assignments used in the classification experiments. Three development dilemmas are excluded from the final evaluation, leaving 197 dilemmas for the held-out classification experiments.

## Accessing the data

The generated responses are stored as gzip-compressed JSON Lines (`.jsonl.gz`) archives under `responses/`.

Each line represents a generation record containing the experimental prompt, generated text, parsed markers and associated metadata.

The `dialogue_id` field links responses to their evaluations, while `item_id` corresponds to the `id` field in the dilemma CSV files.

For detailed field definitions, see [SCHEMA.md](SCHEMA.md). The response-record structure is defined in [schema.json](schema.json).
