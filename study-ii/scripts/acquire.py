"""Download a pinned public checkpoint. Keep the manifest outside the source tree."""
import json
import os
from pathlib import Path
import yaml
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer
from inference.validation import verify

repo = "Qwen/Qwen3-8B"
revision = yaml.safe_load(Path("configs/functional_validation.yaml").read_text())["revision"]
root = Path(os.environ["HDD"]) / "models/Qwen3-8B"
target = Path(os.environ["PROJECT"]) / "configs/qwen3-8b-manifest.json"
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
if info.sha != revision:
    raise ValueError("Revision mismatch")
hashes = {item.rfilename: item.lfs.sha256 for item in info.siblings
          if item.rfilename.endswith(".safetensors")}
snapshot_download(repo, revision=revision, local_dir=root, max_workers=4,
                  allow_patterns=["*.json", "*.txt", "*.jinja", "*.model",
                                  "*.safetensors", "LICENSE*", "README.md"])
tmp = target.with_suffix(".pending")
tmp.write_text(json.dumps(dict(repository=repo, revision=revision, sha256=hashes), indent=2))
verify(root, tmp, revision)
if AutoConfig.from_pretrained(root, local_files_only=True).model_type != "qwen3":
    raise ValueError("Unexpected architecture")
AutoTokenizer.from_pretrained(root, local_files_only=True)
tmp.replace(target)
print("Verified pinned checkpoint", revision)
