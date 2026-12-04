from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "Flogrammer/Mol-JEPA"
REVISION = "8098738a73e219c36347094ce7ffa340e888b04d"

artifacts = Path(__file__).resolve().parent / "artifacts"
model_path = snapshot_download(repo_id=MODEL_ID, revision=REVISION,
                               local_dir=artifacts / "checkpoint")
(artifacts / "checkpoint_revision.txt").write_text(REVISION + "\n")
print(model_path)
