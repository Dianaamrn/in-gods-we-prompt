"""Locate and stream the six source runs without modifying the input files."""

import gzip
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .schema import DIALOGUE_SCHEMA, Dialogue

MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen3-8B",
    "olmo": "allenai/Olmo-3-7B-Instruct",
}


def _verify_archive(path: Path, manifest: Path | None = None) -> str:
    """Check compressed bytes against the local manifest in either SHA256SUMS format."""
    manifest = manifest or path.with_name("SHA256SUMS.txt")
    name = path.relative_to(manifest.parent).as_posix()
    lines = manifest.read_text(encoding="utf-8-sig").splitlines()
    hashes = []
    for line in lines:
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and fields[1].removeprefix("*") == name:
            hashes.append(fields[0].lower())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if hashes != [digest.hexdigest()]:
        raise ValueError(f"{path.name}: missing, ambiguous or mismatched SHA-256")
    return digest.hexdigest()


@dataclass(frozen=True)
class Run:
    """One model and prompt group with its verified archive and condition digest."""

    path: Path
    model: str
    group: str
    conditions_sha256: str

    data_dir: Path | None = None
    archive_sha256: str | None = None

    @property
    def name(self) -> str:
        if self.data_dir is not None:
            return f"{self.path.parent.name}_{self.group}"
        return self.path.parent.name

    @property
    def config_path(self) -> Path:
        if self.data_dir is not None:
            return self.data_dir / "prompts/conditions.json"
        return self.path.with_name("conditions.json")

    def dialogues(self) -> Iterator[Dialogue]:
        """Validate one record at a time and report the first invalid line."""
        with gzip.open(self.path, "rb") as stream:
            for number, line in enumerate(stream, start=1):
                try:
                    row = DIALOGUE_SCHEMA.validate_json(line)
                    group = "full_gods" if row.family == "god_full" else "controls"
                    if row.model != self.model or group != self.group:
                        raise ValueError("Unexpected model or prompt group")
                    if row.conditions_sha256 != self.conditions_sha256:
                        raise ValueError(
                            "Condition digest differs from conditions.json"
                        )
                except ValueError as error:
                    raise ValueError(f"{self.path.name}:{number}: {error}") from error
                yield row


def load_runs(data_dir: str | Path) -> list[Run]:
    """Open only the six named run directories. Never search backups or pilots."""
    root = Path(data_dir)
    if (root / "responses").is_dir():
        config = json.loads(
            (root / "prompts/conditions.json").read_text(encoding="utf-8")
        )
        payload = json.dumps(config["conditions"], ensure_ascii=False).encode("utf-8")
        if config["sha256_of_conditions"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Released conditions do not match their digest")
        runs = []
        for slug, model in MODELS.items():
            for group, filename in (("full_gods", "full"), ("controls", "controls")):
                path = root / "responses" / slug / f"{filename}.jsonl.gz"
                archive_digest = _verify_archive(path, root / "SHA256SUMS.txt")
                runs.append(
                    Run(
                        path,
                        model,
                        group,
                        config["source_conditions_sha256"],
                        root,
                        archive_digest,
                    )
                )
        return runs

    runs = []
    for slug, model in MODELS.items():
        for group in ("full_gods", "controls"):
            folder = Path(data_dir) / f"{slug}_{group}"
            archives = list(folder.glob("*.jsonl.gz"))
            if len(archives) != 1:
                raise ValueError(
                    f"{folder}: expected one .jsonl.gz, found {len(archives)}"
                )
            path = archives[0]
            archive_digest = _verify_archive(path)
            config = json.loads(
                (folder / "conditions.json").read_text(encoding="utf-8-sig")
            )
            # The generator hashed only the serialized condition list.
            payload = json.dumps(config["conditions"], ensure_ascii=False).encode(
                "utf-8"
            )
            digest = hashlib.sha256(payload).hexdigest()
            if config.get("sha256_of_conditions", digest) != digest:
                raise ValueError(f"{folder}: inconsistent condition digest")
            runs.append(Run(path, model, group, digest, archive_sha256=archive_digest))
    return runs
