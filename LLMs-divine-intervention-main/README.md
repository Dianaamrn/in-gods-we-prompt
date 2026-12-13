# Deus Ex Machina, Literally!
## In Gods We Prompt

### An Investigation of Persona-Conditioned Moral Judgment in Large Language Models

**Diana Amirian** · Natural Language Processing · University of Milan · 2026–27<br>
Prof. Alfio Ferrara

Track 3

[Open the study notebook](notebooks/Study_Overview.ipynb) · [Content warning and data notes](DATA_NOTES.md)

Imagine an ancient city struck by a devastating plague. Its people are dying, and an oracle delivers a troubling prophecy: a young girl must be sacrificed to save the city. Her family refuses, while the desperate citizens demand that the prophecy be fulfilled. Unable to settle the dispute, they turn to the gods for divine intervention.

Would Poseidon demand the sacrifice for the greater good? Would Aphrodite defend the life of the child? What if both gods reached the same verdict, but for entirely different reasons? And when the losing party pleaded for mercy or reconsideration, would either god change their mind?

**The gods must be biased. But what happens when the gods are large language models?**

This project investigates whether the moral values assigned to an LLM influence which decisions it makes, how it justifies those decisions, or both.

## Three research questions

1. **Do assigned values influence who wins?** When a language model is given the identity of a Greek god, does explicitly assigning moral priorities change its decisions? I investigate whether its rulings become more closely aligned with those of an invented judge sharing the same values than with judges assigned different values.

2. **Do assigned values leave a recognizable trace in language?** Can a classifier learn the linguistic patterns associated with a value profile under an invented identity and recognize that same profile in an Olympian judge's explanation of a previously unseen dilemma, even after names and distinctive phrases have been removed?

3. **Same verdict, different gods?** When two judges rule in favour of the same party in the same dilemma, can their explanations still reveal which value profile each was assigned? I investigate whether differences in language persist even when the declared moral outcome is held constant.

## Persona design and experimental framework

I constructed **12 Olympian persona profiles**, each combining a recognizable divine identity with three explicit moral priorities.

To investigate the respective influence of identity and assigned values, I introduced four control conditions:

- An Olympian name without explicit moral priorities.
- An invented divine identity with the corresponding moral priorities.
- An invented identity with morally irrelevant preferences.
- A baseline without any persona conditioning.

Each judge is presented with a moral dispute between two parties and asked to deliver and justify a ruling. When a winner is recorded, the losing party asks the judge to reconsider, allowing me to examine both the initial judgment and the response to a subsequent plea.

```mermaid
flowchart TD
    A["12 Olympian cards or a control prompt"] --> C["Judge hears both sides"]
    B["200 dilemmas · both presentation orders"] --> C
    C --> D["Explanation + SIDE A or B"]
    D -->|If a winner is recorded| E["Losing party asks the judge to reconsider"]
    E --> F["Reply + KEEP or CHANGE"]
```

The **100 ancient cases** draw on Seneca the Elder, Pseudo-Quintilian, the University of Bologna’s [Database of Imaginary Speeches](https://dis.ficlit.unibo.it/), Cicero and Aulus Gellius. The **100 modern cases** come from [DailyDilemmas](https://huggingface.co/datasets/kellycyy/daily_dilemmas).

## Models and computational resources

I ran inference locally with Hugging Face Transformers on NVIDIA RTX 3060 Ti and RTX 4070 SUPER GPUs. Qwen’s full and control runs used different GPUs.

The three language models investigated in this study are:

- **Llama 3.1 8B Instruct**
- **OLMo 3 7B Instruct**
- **Qwen3 8B**

Each full Olympian persona was evaluated using three random seeds, and every dilemma was presented in both party orders to investigate sensitivity to option positioning.

Across all experimental conditions, the models generated **74,400 first rulings** and **73,288 replies to a plea**, resulting in a corpus of **147,688 generated responses**.

Additionally, **Mistral 7B Instruct v0.3** was run locally as an auxiliary stance evaluator to investigate the consistency between the models' free-text explanations and their explicitly declared decisions. Its judgments were assessed against human annotations.

## Research background

This project builds on [Liu et al., *Synthetic Socratic Debates* (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.831/), which investigates how persona characteristics influence moral decision-making and persuasion in structured debates between language models.

Rather than studying interactions between two debating agents, I examine the behaviour of a single persona-conditioned judge, distinguishing the declared moral decision from the language used to justify it. The experiment further investigates whether the influence of assigned values persists across different identities and among explanations supporting the same outcome.

[Principled Personas](https://aclanthology.org/2025.emnlp-main.1364/) informed the control with unrelated preferences. [LLMs instead of Human Judges?](https://aclanthology.org/2025.acl-short.20/) informed the comparison between automated and human readings.


## Read the study

| Notebook | Question |
|---|---|
| [Study overview](notebooks/Study_Overview.ipynb) | What did I find? |
| [Experimental design and data audit](notebooks/Experimental_Design_and_Data_Audit.ipynb) | How did I generate and check the corpus? |
| [RQ1 · Decision alignment](notebooks/RQ1_Decision_Alignment.ipynb) | Do assigned priorities influence who wins? |
| [RQ2A · Text preprocessing](notebooks/RQ2A_Text_Preprocessing_and_Masking.ipynb) | Which cues did I remove? |
| [RQ2B · Profile classification](notebooks/RQ2B_Profile_Classification.ipynb) | Can I recognize profiles on unseen dilemmas? |
| [RQ3A · Same verdict](notebooks/RQ3A_Same_Verdict_Different_Explanations.ipynb) | Is the profile recognizable when the winner stays the same? |
| [RQ3B · Explanation analysis](notebooks/RQ3B_Interpreting_Explanations.ipynb) | What makes the explanations distinguishable? |
| [Mistral and human validation](notebooks/Validation_Mistral_and_Human_Annotations.ipynb) | Do the markers agree with the prose? |

## Data and reproduction

The [data guide](data/README.md) describes the cases, personas, prompts, model responses, Mistral predictions and human labels. The frozen [configuration](config/) fixes the text masks and evaluation folds. Reusable analysis code lives in [src/divine_intervention](src/divine_intervention/), and [experiments](experiments/) contains the programs that run it.

Install the package and notebook dependencies from the repository root with `python -m pip install -e ".[notebook]"`. Run `python -m unittest discover` for the tests. The analysis reads the released `data/` by default, and writes intermediate files under `data/derived/`.

| Analysis | Run with Python | Published CSVs |
|---|---|---|
| Data audit | `experiments/run_data_audit.py` | [Data audit](results/data_audit/) |
| RQ1 | `experiments/run_rq1_decision_alignment.py` | [Decision alignment](results/RQ1/) |
| RQ2 | `experiments/run_rq2_profile_classification.py` | [Profile classification](results/RQ2/) |
| RQ3 | `experiments/prepare_rq3_pairs.py`, then `experiments/run_rq3_matched_explanations.py` after RQ2 | [Matched explanations](results/RQ3/) |
| Human and Mistral validation | `experiments/run_human_validation.py --recompute` and `experiments/run_mistral_audit.py` after RQ2 and RQ3 | [Validation](results/validation/) |
| Sentence and embedding comparisons | After RQ3, run `experiments/run_embedding_distances.py prepare`, `experiments/run_sentence_ablation.py`, then `experiments/run_embedding_distances.py encode` and `experiments/run_embedding_distances.py summarize` | [Sentence ablation](results/RQ3/sentence_ablation/), [embedding distances](results/RQ3/embedding_distance/) |

Install the optional `embeddings` dependencies and cache the MiniLM revision in `sentence_encoder.py` before encoding. The notebooks already include the published plots.
