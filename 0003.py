#!/usr/bin/env python3
"""
Train a VisionEncoderDecoderModel with PyTorch Lightning.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import importlib

try:
    pl = importlib.import_module("lightning.pytorch")
except ImportError:
    pl = importlib.import_module("pytorch_lightning")

# Ensure sibling modules are importable even when this script is launched by
# absolute or relative path from outside the repository directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Load the sibling module explicitly so this script works from any working directory
# and is not dependent on the editor resolving imports relative to sys.path.
model_spec = importlib.util.spec_from_file_location("model", SCRIPT_DIR / "model.py")
if model_spec is None or model_spec.loader is None:
    raise ImportError("Could not locate sibling module model.py")
model_module = importlib.util.module_from_spec(model_spec)
sys.modules.setdefault("model", model_module)
model_spec.loader.exec_module(model_module)
VLMLightning = model_module.VLMLightning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the multimodal VLM")
    parser.add_argument("--config", default="config/train.json")
    parser.add_argument("--output_dir", default="outputs/vlm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    output_dir = Path(args.output_dir)
    log_dir = output_dir / "logs"
    checkpoint_dir = output_dir / "ckpts"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    module = VLMLightning(cfg=config)
    train_loader, val_loader = module._build_dataloader()

    accelerator = "gpu" if int(os.getenv("CUDA_VISIBLE_DEVICES", "0")) > 0 else "cpu"
    trainer = pl.Trainer(
        max_epochs=config["epochs"],
        accelerator=accelerator,
        devices="auto",
        logger=pl.loggers.TensorBoardLogger(save_dir=str(log_dir)),
        callbacks=[
            pl.callbacks.LearningRateMonitor(),
            pl.callbacks.ModelCheckpoint(dirpath=str(checkpoint_dir)),
        ],
    )

    trainer.fit(module, train_loader, val_loader)
    module.on_save(str(output_dir / "vlm_module.pt"))


if __name__ == "__main__":
    main()

