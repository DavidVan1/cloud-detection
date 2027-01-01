import argparse

from cloud_detection.training.trainer import Trainer
from cloud_detection.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cloud detection model.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML file")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    trainer = Trainer(cfg)
    trainer.fit()

if __name__ == "__main__":
    main()
