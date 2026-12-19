#!/usr/bin/env python3
"""Download the GPT-2 revision used in the study into the Hugging Face cache.

NEW: written after the study, to make it easier to reproduce. The original
notebook downloaded the model on first use instead (cells 3 and 4).

The notebook and gpt2_nsys.py load the model by name, without a revision, so
the cache's "main" reference has to point at the studied revision. If the
model repository has moved on since, this script points "main" back at it.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def main() -> None:
    snapshot = Path(
        snapshot_download(REPO_ID, revision=REVISION, allow_patterns=FILES)
    )

    # <cache>/models--openai-community--gpt2/snapshots/<revision>
    ref = snapshot.parent.parent / "refs" / "main"
    current = ref.read_text().strip() if ref.exists() else None

    if current != REVISION:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(REVISION)
        print(f"Cache reference 'main' changed from {current} to {REVISION}")

    print("Model ready:", snapshot.name)
    print("Set HF_HUB_OFFLINE=1 before starting Jupyter or a profiling script,")
    print("so that a newer model revision is not fetched.")


if __name__ == "__main__":
    main()
