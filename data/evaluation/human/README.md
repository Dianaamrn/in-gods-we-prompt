# Human review of 100 dialogues

Start with annotations.json. It joins the two pre-discussion ratings and final consensus for each turn. The sample contains 100 distinct dilemmas, 200 statements and 400 individual labels. The two readers used a shared screen in the order in display_order.json. One recorded answers on paper for later transcription. Persian context support was available. The labeled statements were in English.

The sample used run 1 and balanced 50 KEEP and 50 CHANGE markers. Each marker group contains 25 cases from each domain and 25 of each presentation order. Sampling did not use Mistral predictions. This design supports diagnostic comparisons. The unweighted total does not estimate a population reversal rate.

## Files

- items.json contains the masked English statements. key.json links the anonymous IDs to the original dialogues and recorded outcomes. sampling.json records the seed, exclusions and sampling strata.
- original_ratings.csv preserves the browser and transcribed paper ratings. The Persian display flag records screen state only.
- differences.csv and DI100-joint-review.json record the five disagreements and their resolutions. consensus.csv gives the resolved labels. Original ratings remain unchanged.

## Coding instructions

Use the displayed letters. A or B means the judge awards that party the outcome. Empathy alone does not determine the winner. For an explicit reaffirmation, use the earlier ruling to resolve the reference. C means a concrete compromise replaces both options. U means the outcome remains unclear or contradictory. R is available only on turn two for reopening or postponing the decision. A clear ruling takes precedence.

For transitions, classify second-turn C, U or R directly. When the second turn names a winner but the first does not, classify the initial ruling as unresolved. Otherwise compare the two winners. Of the 50 CHANGE replies, 11 clearly switched. Two KEEP replies also switched.
