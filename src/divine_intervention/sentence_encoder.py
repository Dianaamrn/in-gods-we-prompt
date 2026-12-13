"""Encode unique masked texts locally, retaining input hashes to prevent stale joins."""

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def encode_files(directory: Path, models: list[str]) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    opts = {"revision": REVISION, "local_files_only": True}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **opts)
    encoder = (
        AutoModel.from_pretrained(MODEL, use_kernels=False, **opts).to(device).eval()
    )
    print(MODEL, device, flush=True)
    for model in models:
        source = directory / f"{model}_inputs.jsonl"
        with source.open(encoding="utf-8") as file:
            texts = [json.loads(line)[-1] for line in file]
        if not all(texts):
            raise ValueError("Empty sentence input")
        unique = sorted(set(texts), key=lambda s: (len(s), s))
        index = {s: i for i, s in enumerate(unique)}
        inverse = np.array([index[s] for s in texts])
        del texts, index
        size = 128 if device == "cuda" else 32
        vectors = []
        token_counts = []
        with torch.inference_mode():
            for i in range(0, len(unique), size):
                batch = tokenizer(
                    unique[i : i + size], padding=True, return_tensors="pt"
                ).to(device)
                token_counts.extend(batch["attention_mask"].sum(1).cpu().tolist())
                if batch["input_ids"].shape[1] > encoder.config.max_position_embeddings:
                    raise ValueError("Input exceeds the model limit")
                hidden = encoder(**batch).last_hidden_state
                attention = batch["attention_mask"].unsqueeze(-1)
                mean = (hidden * attention).sum(1) / attention.sum(1)
                vectors.append(torch.nn.functional.normalize(mean, dim=1).cpu().numpy())
                if (i // size) % 100 == 0:
                    print(model, i, len(unique), flush=True)
        result = np.vstack(vectors)
        if not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid embeddings")
        lengths = np.array(token_counts)
        np.savez(
            directory / f"{model}_embeddings.npz",
            vectors=result,
            inverse=inverse,
            lengths=lengths,
            digest=hashlib.sha256(source.read_bytes()).hexdigest(),
            revision=REVISION,
        )
        print(
            model,
            "done",
            len(unique),
            "unique texts, longest",
            lengths.max(),
            "over 256",
            sum(lengths > 256),
            flush=True,
        )
