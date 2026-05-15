import argparse
import yaml

from train_single import train_single_source


def main():
    parser = argparse.ArgumentParser(description="Run demo training with a config file.")
    parser.add_argument("--config", default="configs/demo_mlp.yaml", help="Path to YAML config")
    parser.add_argument("--source", default="MODIS", help="MODIS or LANDSAT")
    parser.add_argument("--model", default=None, help="Override model type in config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_type = args.model or config.get("model", {}).get("type")
    train_single_source(config, product_type=args.source, model_type=model_type)


if __name__ == "__main__":
    main()
