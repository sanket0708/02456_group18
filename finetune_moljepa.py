import json
import random
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from finetune import cfg_dict, metrics, predict, train_torch
from models import MODELS
from prepare_data import REG, CLS


def cache_metadata(data, cache):
    with np.load(data / "features" / cache, allow_pickle=False) as f:
        return json.loads(f["metadata"].item())


def load_predictor(run, cfg, data, targets, test=False, saved=None):
    if saved is None:
        saved = torch.load(run / "best.pt", map_location=cfg.device, weights_only=True)
    model_cfg = OmegaConf.create(saved["config"]["model"])
    readout = OmegaConf.create(saved["config"]["readout"])

    original = json.loads((run / "config.json").read_text())["embedding_metadata"]
    if test:
        model_cfg.cache = "mol_jepa_eval.npz"
    metadata = cache_metadata(data, model_cfg.cache)
    if test and not metadata["include_test"]:
        raise ValueError("Evaluation cache must include test molecules")
    for field in ("model", "revision", "precision", "batch_size"):
        if metadata[field] != original[field]:
            raise ValueError(f"Cache mismatch: {field}")
    for name, checksum in original["split_sha256"].items():
        if metadata["split_sha256"].get(name) != checksum:
            raise ValueError(f"Dataset mismatch: {name}")

    model = MODELS["mol_jepa"](model_cfg, readout, len(targets), data, cfg.device)
    model.load_state_dict(saved["model"])
    mean, std = saved["mean"].to(cfg.device), saved["std"].to(cfg.device)
    batch_size = saved["config"]["train"]["batch_size"]

    return lambda frame: predict(
        model, model.loader(frame, targets, batch_size), cfg.task, mean, std
    )


def save_results(frame, predictions, targets, task, out, split):
    scores = metrics(frame, predictions, targets, task)
    output = frame[["SMILES", "Molecule_Name"]].copy()
    output[targets] = predictions
    output.to_csv(out / f"{split}_predictions.csv", index=False)
    (out / f"{split}_metrics.json").write_text(json.dumps(scores, indent=2))
    print(f"{split} metrics: {scores}")


def check_validation(val, predictions, targets, task, run):
    reference = pd.read_csv(run / "validation_predictions.csv")
    ids = ["SMILES", "Molecule_Name"]
    pd.testing.assert_frame_equal(val[ids].reset_index(drop=True), reference[ids])
    np.testing.assert_allclose(
        predictions, reference[targets].to_numpy(), rtol=1e-4, atol=1e-4
    )
    primary = "macro_ST-RAE" if task == "regression" else "macro_MCC"
    previous = json.loads((run / "validation_metrics.json").read_text())
    np.testing.assert_allclose(
        metrics(val, predictions, targets, task)[primary],
        previous[primary],
        rtol=1e-4,
        atol=1e-6,
    )
    print("Validation predictions reproduced")


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg):
    out = Path(HydraConfig.get().runtime.output_dir)
    if (out / "config.json").exists() or (out / "best.pt").exists():
        raise FileExistsError(f"Run directory already contains results: {out}")
    evaluate_test = cfg.evaluate_test
    checkpoint_run = Path(cfg.checkpoint_run) if cfg.checkpoint_run else None

    if checkpoint_run:
        saved = torch.load(
            checkpoint_run / "best.pt", map_location="cpu", weights_only=True
        )
        device = cfg.device
        cfg = OmegaConf.create(saved["config"])
        cfg.device = device

    if cfg.model.type != "mol_jepa" or cfg.task not in ("regression", "classification"):
        raise ValueError("Expected Mol-JEPA and a regression or classification task")

    task = cfg.task
    data = Path(cfg.data)
    targets = REG if task == "regression" else CLS
    train_all = pd.read_csv(data / task / "train.csv")
    val_all = pd.read_csv(data / task / "val.csv")
    train = train_all[train_all[targets].notna().any(axis=1)].copy()
    val = val_all[val_all[targets].notna().any(axis=1)].copy()

    config = cfg_dict(cfg)
    config["targets"] = targets
    config["evaluate_test"] = evaluate_test
    if checkpoint_run:
        original = json.loads((checkpoint_run / "config.json").read_text())
        config["embedding_metadata"] = original["embedding_metadata"]
        config["checkpoint_run"] = str(checkpoint_run)
        predict_frame = load_predictor(
            checkpoint_run, cfg, data, targets, evaluate_test, saved=saved
        )
        val_predictions = predict_frame(val)
        check_validation(val, val_predictions, targets, task, checkpoint_run)
    else:
        config["embedding_metadata"] = cache_metadata(data, cfg.model.cache)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

        if set(train_all.canonical_smiles) & set(val_all.canonical_smiles):
            raise ValueError("Molecule overlap between train and validation")
        if train.empty or val.empty:
            raise ValueError("Empty training or validation set")
        for target in targets:
            if not train[target].notna().any() or not val[target].notna().any():
                raise ValueError(f"Missing labels for {target}")
            if task == "classification":
                if set(train[target].dropna()) != {0, 1} or set(
                    val[target].dropna()
                ) != {0, 1}:
                    raise ValueError(f"Both classes required for {target}")

        if config["embedding_metadata"]["include_test"]:
            raise ValueError("Train using the train/validation cache")

        (out / "config.json").write_text(json.dumps(config, indent=2))
        frame = pd.concat([train_all, val_all], ignore_index=True)
        frame[["Molecule_Name", "key", "split"]].to_csv(out / "split.csv", index=False)
        baseline = np.tile(train[targets].mean().to_numpy(), (len(val), 1))
        (out / "baseline_metrics.json").write_text(
            json.dumps(metrics(val, baseline, targets, task), indent=2)
        )
        predict_frame = train_torch(cfg, train, val, targets, task, data, out)
        val_predictions = predict_frame(val)

    save_results(train_all, predict_frame(train_all), targets, task, out, "train")
    save_results(val, val_predictions, targets, task, out, "validation")

    if evaluate_test:
        # Use the selected checkpoint, not a model fitted with test embeddings.
        if not checkpoint_run:
            predict_frame = load_predictor(out, cfg, data, targets, test=True)
            check_validation(val, predict_frame(val), targets, task, out)

        config["evaluation_embedding_metadata"] = cache_metadata(
            data, "mol_jepa_eval.npz"
        )
        test = pd.read_csv(data / task / "test.csv")
        if set(test.canonical_smiles) & (
            set(train_all.canonical_smiles) | set(val_all.canonical_smiles)
        ):
            raise ValueError("Molecule overlap with test")
        save_results(test, predict_frame(test), targets, task, out, "test")

    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()
