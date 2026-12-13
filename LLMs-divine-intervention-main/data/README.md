# In Gods We Prompt | Final study data

Some dilemmas discuss violence, sexual assault, suicide and discriminatory historical laws. The generated judgments may also contain distressing language.

## Start with a dialogue

Open a gzip-compressed JSON Lines archive under `responses/`. Each line contains a complete generation record, including prompts, answers, parsed markers and runtime metadata. Use `dialogue_id` to join evaluations and `item_id` to join the dilemma CSVs on `id`. Read [SCHEMA.md](SCHEMA.md) for field definitions. [schema.json](schema.json) validates each response record.

| Generator | Full cards | Controls | Replies |
|---|---:|---:|---:|
| Llama 3.1 8B | 14,400 | 10,400 | 23,771 |
| OLMo 3 7B | 14,400 | 10,400 | 24,719 |
| Qwen3 8B | 14,400 | 10,400 | 24,798 |
| Total | 43,200 | 31,200 | 73,288 |

The 74,400 first answers and 73,288 replies give 147,688 texts. All generation attempts remain, including 1,112 without an initial marker and 360 replies without a parsed decision. Both markers were available for 72,928 dialogues. A missing marker does not establish that the text lacked a winner.

## Materials

- **dilemmas** contains 100 ancient and 100 modern cases. The CSVs preserve the original party order. The ancient cases were translated and adapted with Claude and flagged for human review. See [source notes](DATA_NOTES.md).
- **personas** contains the 12 background profiles and their invented-name matches. Only the persona blocks recorded in the prompts were supplied to the generators.
- **prompts** contains the verbatim templates and 38 executed conditions. The 12 full cards use three seeds. The 12 name-only cards, 12 invented matches, one placebo and plain baseline use one each. Every case appears in both orders. The parser used the last recognized marker even when it was outside the requested final line.
- **responses** contains the six unchanged generation archives. The original filenames in the Mistral source manifest map to these renamed files by SHA-256. Generator checkpoint revisions were unrecorded.
- **evaluation** contains [Mistral readings](evaluation/mistral/README.md) and [human annotations](evaluation/human/README.md).
- The repository [config folder](../config/) contains the frozen masks and five-fold assignments. Exclude the three rows with preview=True before evaluating the 197 held-out dilemmas.

## Integrity and scope

The original generation configuration also listed two unrun options. The release includes only executed conditions. Each archived conditions_sha256 matches source_conditions_sha256. The separate sha256_of_conditions covers the released list. Both hash the UTF-8 bytes of Python json.dumps(conditions, ensure_ascii=False) with default separators and original key order.

SHA256SUMS.txt lists every other file relative to this directory. The analysis rebuilds its intermediate files under `data/derived/`.
