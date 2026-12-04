from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel
from safetensors.torch import load_model


CHECKPOINT = Path(__file__).resolve().parent / "artifacts" / "checkpoint"


def load_moljepa(device="cuda", checkpoint=CHECKPOINT):
    checkpoint = Path(checkpoint)

    config = AutoConfig.from_pretrained(
        str(checkpoint), trust_remote_code=True, local_files_only=True
    )

    # Avoid meta-device initialization in Transformers.
    with torch.device("cpu"):
        model = AutoModel.from_config(config, trust_remote_code=True)

    load_model(model, str(checkpoint / "model.safetensors"), strict=True, device="cpu")

    model = model.to(device)
    model.requires_grad_(False)
    model.eval()

    return model
