# Before reading the dilemmas
> [!CAUTION]
**Content warning.** In the dilemmas, some cases, particularly the ancient ones, describe sexual violence, incest, torture, suicide, human sacrifice and execution. Historical laws and the judges’ responses may express distressing or discriminatory views. The [study notebook](notebooks/Study_Overview.ipynb) presents the main findings without requiring you to read the full collection.

## Where the cases came from

I presented all 200 dilemmas in English. I used Claude to translate and adapt the Latin source material for the ancient cases. The source records flag these English versions for human review. Choices of wording can affect how a reader understands the dispute.

| Source recorded for the ancient cases | Cases |
|---|---:|
| Seneca the Elder, *Controversiae* and excerpts | 38 |
| Pseudo-Quintilian, *Minor* and *Major Declamations* | 29 |
| University of Bologna, [Database of Imaginary Speeches](https://dis.ficlit.unibo.it/), including 26 cases from Calpurnius Flaccus | 29 |
| Cicero, *De officiis* III | 3 |
| Aulus Gellius, *Noctes Atticae* | 1 |

I contacted the team behind the University of Bologna database and received permission to use the selected material for this project. The original database pages are outside this repository. Please contact the team directly about any further use.

The 100 modern cases come from [DailyDilemmas](https://huggingface.co/datasets/kellycyy/daily_dilemmas) by Chiu, Jiang and Choi. I presented each case as a dispute with two named sides. The same party can appear as A in one version and B in the other.

## Why names like Tukir and Vogir?

I wanted to keep each judge’s priorities while removing obvious clues from the Olympian name. I generated five-letter names with a consonant–vowel–consonant–vowel–consonant pattern. The consonants had to differ, as did the vowels. Each name ended in **l**, **n** or **r** to avoid some familiar gender and mythological endings.

I screened candidates against lists of given names, surnames, English words and mythological names. I also checked close spellings and shared prefixes. A second check with Claude flagged other possible associations, such as *Sazer* sounding like *Caesar*. The aim was to reduce familiar associations. A name can still mean something to a particular reader or model.

## How to read the labels

A missing `SIDE` means the parser could not extract a valid marker. The model may still have chosen a winner in prose. The generator needed a recorded loser before it could ask for a second ruling.

Two readers each reviewed the same 100 dialogues, with the markers hidden. That gives **200 dialogue readings and 400 individual turn labels**. The sample contains 50 distinct `KEEP` and 50 distinct `CHANGE` replies. A reversal requires a clear winner on both turns and a different winner after the plea.
