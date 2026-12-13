# Mistral stance evaluation

The audit reconstructs the masked dialogue inputs from the response archives and the executed persona names. configuration.json records the evaluator checkpoint, prompt templates and scoring method. source.json identifies the original six generation archives by digest and records their counts.

predictions.csv.gz contains one reading per generated statement. Join on dialogue_id and turn. The prediction uses displayed letters. The canonical column reverses A and B for BA presentations. C denotes compromise, U an unclear judgment and R reconsideration without a ruling on turn two. The label columns give unnormalized probability mass for eligible first-token variants. Their sum is mass. The highest scoring label wins.

The evaluation attempted to hide the original markers. The audit identified nine exposures. These are automated readings with known errors, especially for reversals. The complete file retains all 147,688 readings before sensitivity filtering.
