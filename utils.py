import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


# ===== 数据加载 =====
def data_generation(product_name, target_pollutant):
    if not isinstance(product_name, str):
        raise ValueError("product_name must be a CSV path or filename")

    if os.path.isabs(product_name):
        csv_path = product_name
    else:
        csv_path = os.path.join(os.path.dirname(__file__), product_name)

    if not csv_path.lower().endswith(".csv"):
        csv_path = os.path.join(os.path.dirname(__file__), "data", "demo_nonlinear.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if target_pollutant in df.columns:
        target_column = target_pollutant
    else:
        target_column = df.columns[-1]
    feature_columns = [c for c in df.columns if c != target_column]
    x = df.loc[:, feature_columns].values
    y = df[target_column].values
    return x, y, feature_columns, target_column

def plot_scatter(val_targets, val_predictions, result_save_folder, fold, data_name, dpi=200):
    val_targets = np.asarray(val_targets).reshape(-1)
    val_predictions = np.asarray(val_predictions).reshape(-1)

    if val_targets.size == 0:
        return

    mse = np.mean((val_targets - val_predictions) ** 2)
    rmse = float(np.sqrt(mse))
    ss_res = np.sum((val_targets - val_predictions) ** 2)
    ss_tot = np.sum((val_targets - np.mean(val_targets)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    fig = plt.figure(figsize=(5, 4), dpi=dpi)
    plt.scatter(val_targets, val_predictions, s=10, alpha=0.5, edgecolors='none')

    # Fit line y = ax + b
    slope, intercept = np.polyfit(val_targets, val_predictions, 1)
    x_min = float(np.min(val_targets))
    x_max = float(np.max(val_targets))
    fit_x = np.array([x_min, x_max])
    fit_y = slope * fit_x + intercept
    plt.plot(fit_x, fit_y, color="#BA3E45", linewidth=1.2, label="Fit Line")

    plt.xlabel("Target")
    plt.ylabel("Prediction")
    plt.title(f"{data_name} - Fold {fold + 1}")

    stats_text = f"R2: {r2:.4f}\nRMSE: {rmse:.4f}"
    plt.gca().text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                   va="top", ha="left", fontsize=9,
                   bbox=dict(facecolor="white", edgecolor="dimgray", boxstyle="round,pad=0.2"))

    image_folder = os.path.join(result_save_folder, "image")
    os.makedirs(image_folder, exist_ok=True)
    image_path = os.path.join(image_folder, f"{data_name}_fold{fold + 1}_scatter.png")
    plt.savefig(image_path, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curve(loss_history, result_save_folder, fold, data_name, loss_label="Loss", dpi=200):
    if not loss_history:
        return

    fig = plt.figure(figsize=(5, 3.2), dpi=dpi)
    epochs = np.arange(1, len(loss_history) + 1)
    plt.plot(epochs, loss_history, color="#3A4B6E", linewidth=1.4)
    plt.xlabel("Epoch")
    plt.ylabel(loss_label)
    plt.title(f"{data_name} - Fold {fold + 1}")

    image_folder = os.path.join(result_save_folder, "image")
    os.makedirs(image_folder, exist_ok=True)
    image_path = os.path.join(image_folder, f"{data_name}_fold{fold + 1}_loss.png")
    plt.savefig(image_path, bbox_inches="tight")
    plt.close(fig)
