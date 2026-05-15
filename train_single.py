import os
import sys
import yaml
import csv
import numpy as np
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from joblib import dump

# 确保能搜到同级目录模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import data_generation, plot_scatter, plot_loss_curve
from single_source_models import MLP, CNN, Adam


def train_single_source(config, product_type='MODIS', model_type=None):
    # 1. 准备数据
    target_pollutant = config["data"]["pollutant"]
    
    # 确定要处理哪个产品
    if product_type == 'MODIS':
        product_name = config["data"]["product_modis"]
    else:
        product_name = config["data"]["product_landsat"]
        
    X_raw, y_raw, feature_cols, target_col = data_generation(product_name, target_pollutant)
    
    if model_type is None:
        model_type = config.get("model", {}).get("type", "MLP")
    
    input_dim = X_raw.shape[1]
    output_dim = config["model"]["output_dim"]
    
    # 2. 准备保存路径
    save_root = config["experiment"]["save_root"]
    exp_name = f"Single_{model_type}_{product_type}_{target_pollutant}"
    result_save_folder = os.path.join(save_root, exp_name)
    os.makedirs(result_save_folder, exist_ok=True)
    
    # 3. K-Fold 训练
    n_splits = config["training"]["kfold"]
    random_state = config["training"]["random_state"]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    # 超参
    epochs = config["training"]["epochs"]
    bat_size = config["training"]["batch_size"]
    lr_base = config["optimizer"]["learning_rate"]
    opt_type = config.get("optimizer", {}).get("type", "adam").lower()
    loss_type = config.get("training", {}).get("loss", "l1").lower()
    
    fold_metrics = []
    summary_rows = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_raw)):
        print(f"Fold {fold + 1}/{n_splits}...")
        if model_type == 'RF':
            X_train, X_val = X_raw[train_idx], X_raw[val_idx]
            y_train, y_val = y_raw[train_idx], y_raw[val_idx]

            rf_params = config.get("model", {}).get("rf", {})
            model = RandomForestRegressor(**rf_params)
            model.fit(X_train, y_train)

            val_preds = model.predict(X_val)
            val_targs = y_val

            r2 = r2_score(val_targs, val_preds)
            rmse = np.sqrt(mean_squared_error(val_targs, val_preds))

            best_r2 = r2
            best_rmse_at_best_r2 = rmse
            dump(model, os.path.join(result_save_folder, f"fold{fold}_best.joblib"))
            plot_scatter(val_targs, val_preds, result_save_folder, fold, f"{model_type}_{product_type}")
        else:
            X_train, X_val = X_raw[train_idx], X_raw[val_idx]
            y_train, y_val = y_raw[train_idx], y_raw[val_idx]
            y_train = y_train.reshape(-1, 1)
            y_val = y_val.reshape(-1, 1)

            optimizer = Adam(lr=lr_base) if opt_type == "adam" else None

            if model_type == 'CNN':
                cnn_cfg = config.get("model", {}).get("cnn", {})
                model = CNN(
                    input_dim=input_dim,
                    hidden_dim=cnn_cfg.get("hidden_dim", 32),
                    num_layers=cnn_cfg.get("num_layers", 3),
                    kernel_size=cnn_cfg.get("kernel_size", 3),
                    dilation_base=cnn_cfg.get("dilation_base", 2),
                    output_dim=output_dim
                )
            elif model_type == 'MLP':
                h_dims = config.get("model", {}).get("hidden_layers", [64, 64])
                model = MLP(input_dim=input_dim, hidden_dims=h_dims, output_dim=output_dim)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            loss_history = model.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=bat_size,
                lr=lr_base,
                optimizer=optimizer,
                loss_type=loss_type,
                verbose=True,
            )
            val_preds = model.predict(X_val).flatten()
            val_targs = y_val.flatten()

            r2 = r2_score(val_targs, val_preds)
            rmse = np.sqrt(mean_squared_error(val_targs, val_preds))

            best_r2 = r2
            best_rmse_at_best_r2 = rmse

            dump(model, os.path.join(result_save_folder, f"fold{fold}_best.joblib"))
            plot_scatter(val_targs, val_preds, result_save_folder, fold, f"{model_type}_{product_type}")
            plot_loss_curve(
                loss_history,
                result_save_folder,
                fold,
                f"{model_type}_{product_type}_{loss_type}",
                loss_label=loss_type.upper(),
            )

        fold_metrics.append(best_r2)
        print(f"  Fold {fold + 1} done. R2={best_r2:.4f}, RMSE={best_rmse_at_best_r2:.4f}")
        summary_rows.append({
            "Fold": fold + 1,
            "R2": float(best_r2),
            "RMSE": float(best_rmse_at_best_r2)
        })

    mean_r2 = float(np.mean(fold_metrics)) if fold_metrics else 0.0
    mean_rmse = float(np.mean([r["RMSE"] for r in summary_rows])) if summary_rows else 0.0
    summary_rows.append({"Fold": "Mean", "R2": mean_r2, "RMSE": mean_rmse})

    summary_path = os.path.join(result_save_folder, f"{model_type}_{product_type}_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Fold", "R2", "RMSE"])
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a single-source model.")
    parser.add_argument("--config", default="configs/demo_mlp.yaml", help="Path to YAML config")
    parser.add_argument("--source", default="MODIS", help="MODIS or LANDSAT")
    parser.add_argument("--model", default=None, help="Override model type in config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_type = args.model or config.get("model", {}).get("type")
    train_single_source(config, product_type=args.source, model_type=model_type)
