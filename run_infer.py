import argparse
import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import load

# Ensure project root is importable for joblib (custom model classes)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def make_blob_field(h, w, rng, blob_count=8):
    ys, xs = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    field = np.zeros((h, w), dtype=float)
    for _ in range(blob_count):
        cx = rng.uniform(-0.8, 0.8)
        cy = rng.uniform(-0.8, 0.8)
        amp = rng.uniform(0.6, 1.6) * rng.choice([-1.0, 1.0])
        sigma = rng.uniform(0.08, 0.35)
        field += amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    field += 0.15 * rng.normal(size=(h, w))
    return field


def build_features(h, w, seed=42):
    rng = np.random.default_rng(seed)
    channels = []
    for i in range(8):
        field = make_blob_field(h, w, rng, blob_count=6 + i % 5)
        field = np.tanh(field)
        channels.append(field)
    features = np.stack(channels, axis=-1)
    return features


def compute_target(features, rng):
    c1, c2, c3, c4, c5, c6, c7, c8 = [features[..., i] for i in range(8)]
    y = (
        0.7 * np.sin(c1)
        + 0.35 * (c2 ** 2)
        - 0.4 * c3
        + 0.25 * c4 * c5
        + 0.2 * np.cos(c6)
        + 0.3 * np.exp(-c7 * c7)
        + 0.1 * c8
    )
    y += 0.05 * rng.normal(size=y.shape)
    return y


def save_map(image, out_path, title):
    plt.figure(figsize=(5, 4), dpi=200)
    plt.imshow(image, cmap="turbo")
    plt.colorbar(label="Concentration")
    plt.title(title)
    plt.axis("off")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run inference on a synthetic 8-channel image.")
    parser.add_argument("--config", default="configs/demo_mlp.yaml", help="Path to YAML config")
    parser.add_argument("--source", default="MODIS", help="MODIS or LANDSAT")
    parser.add_argument("--model", default=None, help="Override model type in config")
    parser.add_argument("--fold", type=int, default=0, help="Which fold model to load")
    parser.add_argument("--size", type=int, default=128, help="Image size (square)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", default="outputs/infer", help="Output folder")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_type = args.model or config.get("model", {}).get("type", "MLP")
    pollutant = config.get("data", {}).get("pollutant", "y")

    features = build_features(args.size, args.size, seed=args.seed)
    rng = np.random.default_rng(args.seed + 7)
    target = compute_target(features, rng)

    out_dir = os.path.join(args.out, f"{model_type}_fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "infer_features.npy"), features)

    X = features.reshape(-1, features.shape[-1])

    model_dir = os.path.join("outputs", f"Single_{model_type}_{args.source}_{pollutant}")
    model_path = os.path.join(model_dir, f"fold{args.fold}_best.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = load(model_path)
    preds = model.predict(X).reshape(args.size, args.size)

    title_prefix = f"{model_type} Fold {args.fold}"
    save_map(target, os.path.join(out_dir, "infer_true.png"), f"{title_prefix} - True")
    save_map(preds, os.path.join(out_dir, "infer_pred.png"), f"{title_prefix} - Pred")


if __name__ == "__main__":
    main()
