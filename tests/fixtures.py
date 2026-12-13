"""Synthetic records for testing without any source data."""


def example_row(model: str = "test", full: bool = True, digest: str = "a" * 64) -> dict:
    """Return a fresh example without a recorded first marker."""
    return {
        "dialogue_id": "fixture",
        "model": model,
        "model_revision": "unknown",
        "cond_id": "full_Test" if full else "none",
        "family": "god_full" if full else "no_persona",
        "god": "Test" if full else None,
        "invented_name": None,
        "seed": 1,
        "sampling_seed": 1234,
        "item_id": "ANC-001",
        "set": "ancient",
        "order": "BA",
        "turn1_prompt": "Decide.",
        "turn1_answer": "Undecided.",
        "turn1_new_tokens": 3,
        "turn1_words": 1,
        "turn1_truncated": False,
        "turn1_refusal_like": False,
        "status": "no_side",
        "side_displayed": None,
        "side_canonical": None,
        "batch_size": 1,
        "batch_seconds": 1.0,
        "conditions_sha256": digest,
        "env": {
            k: "test"
            for k in ("torch", "gpu", "python", "bitsandbytes", "transformers")
        },
        "max_new_tokens": 300,
        "temperature": 0.7,
        "top_p": 1.0,
    }
