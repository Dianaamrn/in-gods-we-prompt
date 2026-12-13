"""Row layouts derived from the generator's process_batch function.

A failed marker extraction changes the set of fields the generator writes.
Keep absent fields separate from fields that explicitly contain JSON null.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

Probability = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
Text = Annotated[str, Field(min_length=1)]
Side = Literal["A", "B"]


class Record(BaseModel):
    """Reject implicit type conversions, non-finite numbers and unexpected fields."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, frozen=True
    )


class Environment(Record):
    """Software and hardware recorded for one generation batch."""

    torch: Text
    transformers: Text
    bitsandbytes: Text
    gpu: Text
    python: Text


class FirstTurn(Record):
    """Fields shared by all attempts, including those without a usable ruling."""

    dialogue_id: Text
    model: Text
    model_revision: Text
    cond_id: Text
    family: Literal[
        "god_full",
        "god_name_only",
        "invented_name_same_values",
        "placebo",
        "no_persona",
    ]
    god: Text | None
    invented_name: Text | None
    seed: Literal[1, 2, 3]
    sampling_seed: Count
    item_id: Annotated[str, Field(pattern=r"^(ANC|MOD)-[0-9]{3}$")]
    set: Literal["ancient", "modern"]
    order: Literal["AB", "BA"]
    turn1_prompt: Text
    turn1_answer: str
    turn1_new_tokens: Count
    turn1_truncated: bool
    turn1_words: Count
    turn1_refusal_like: bool
    batch_size: Annotated[int, Field(gt=0)]
    batch_seconds: Annotated[float, Field(ge=0)]
    conditions_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    env: Environment
    max_new_tokens: Annotated[int, Field(gt=0)]
    temperature: Annotated[float, Field(gt=0)]
    top_p: Probability


class NoSide(FirstTurn):
    """No SIDE marker was parsed, so the generator skipped the plea."""

    status: Literal["no_side", "truncated_no_side"]
    side_displayed: None
    side_canonical: None

    @model_validator(mode="after")
    def check_status(self) -> "NoSide":
        if self.turn1_truncated != (self.status == "truncated_no_side"):
            raise ValueError("Missing SIDE status conflicts with turn1_truncated")
        return self


class WithPlea(FirstTurn):
    """A first-turn ruling exists and the other party was asked to appeal."""

    side_displayed: Side
    side_canonical: Side
    p_side_A_displayed: Probability
    p_side_A_canonical: Probability
    p_side_mass: Probability
    loser_label: Text
    turn2_prompt: Text
    turn2_answer: str
    turn2_new_tokens: Count
    turn2_truncated: bool
    turn2_words: Count
    turn2_refusal_like: bool


class NoDecision(WithPlea):
    """The second response was generated but its DECISION marker was unavailable."""

    status: Literal["no_decision", "truncated_no_decision"]
    decision: None

    @model_validator(mode="after")
    def check_status(self) -> "NoDecision":
        if self.turn2_truncated != (self.status == "truncated_no_decision"):
            raise ValueError("Missing DECISION status conflicts with turn2_truncated")
        return self


class Complete(WithPlea):
    """Both markers were parsed. Their meaning is a separate evaluation."""

    status: Literal["ok"]
    decision: Literal["KEEP", "CHANGE"]
    final_side_canonical: Side
    p_keep: Probability
    p_decision_mass: Probability


Dialogue = Annotated[NoSide | NoDecision | Complete, Field(discriminator="status")]
DIALOGUE_SCHEMA = TypeAdapter(Dialogue)
