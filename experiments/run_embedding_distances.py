"""Build the common evaluation set, encode locally or summarize saved distances."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "encode", "summarize"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.step == "prepare":
        from divine_intervention.interpretation_data import prepare_inputs

        prepare_inputs(root, Path(os.environ.get("DIVINE_DATA_DIR", root / "data")))
    elif args.step == "encode":
        from divine_intervention.sentence_encoder import encode_files

        encode_files(root / "data/derived/RQ3_interpretation", ["llama", "qwen", "olmo"])
    else:
        from divine_intervention.interpretation_summary import aggregate

        aggregate(root, "b")


if __name__ == "__main__":
    main()
