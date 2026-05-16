import time
import os
import psutil
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from split_and_prep import prepare_data

def get_process_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)

def calculate_metrics(y_true, y_pred, model_name, dataset_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"[{model_name} | {dataset_name}] RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    return rmse, mae

def train_and_evaluate():
    print("--- Data preparing for training ---")
    mem_before_data = get_process_memory_mb()
    
    train_lgb, valid_lgb, train_df, test_df, test_df_cold_start, LGBM_FEATURES = prepare_data()
    
    mem_after_data = get_process_memory_mb()
    print(f"RAM for data structure: {mem_after_data - mem_before_data:.2f} MB")
    
    y_test = test_df.select("rating").to_numpy().flatten()
    y_test_cold = test_df_cold_start.select("rating").to_numpy().flatten()

    print("\n" + "="*50)
    print("--- Model 1: Baseline ---")
    print("="*50)
    
    start_time = time.time()
    mem_before_baseline = get_process_memory_mb()
    
    global_mean = train_df["rating"].mean()
    item_stats = train_df.group_by("ID_idx").agg((pl.col("rating").mean() - global_mean).alias("item_bias"))
    train_with_item = train_df.join(item_stats, on="ID_idx", how="left").fill_null(0)
    user_stats = train_with_item.group_by("user_idx").agg((pl.col("rating") - global_mean - pl.col("item_bias")).mean().alias("user_bias"))
    
    baseline_time = time.time() - start_time
    mem_after_baseline = get_process_memory_mb()
    
    print(f"Training time: {baseline_time:.2f} сек")
    print(f"Memory: {mem_after_baseline - mem_before_baseline:.2f} MB")

    def predict_baseline(df):
        pred_df = df.join(item_stats, on="ID_idx", how="left").fill_null(0)
        pred_df = pred_df.join(user_stats, on="user_idx", how="left").fill_null(0)
        preds = global_mean + pred_df["item_bias"] + pred_df["user_bias"]
        return np.clip(preds.to_numpy(), 1.0, 10.0)

    baseline_preds = predict_baseline(test_df)
    baseline_preds_cold = predict_baseline(test_df_cold_start)

    item_stats.write_parquet("baseline_item_bias.parquet")
    user_stats.write_parquet("baseline_user_bias.parquet")
    with open("global_mean.txt", "w") as f:
        f.write(str(global_mean))
    print(f"-> Global Mean: {global_mean:.4f}.")

    calculate_metrics(y_test, baseline_preds, "Baseline", "Global Test")
    calculate_metrics(y_test_cold, baseline_preds_cold, "Baseline", "Cold Start (1-5)")

    print("\n" + "="*50)
    print("--- Model 2: Hybrid (LightGBM with ALS embeddings) ---")
    print("="*50)
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,     
        'num_leaves': 127,         
        'min_data_in_leaf': 50,    
        'colsample_bytree': 0.8,   
        'subsample': 0.8,
        'verbose': -1,
        'random_state': 42,
        'n_jobs': -1 
    }

    start_time = time.time()
    mem_before_lgb = get_process_memory_mb()
    
    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=True)]
    
    model_lgb = lgb.train(
        params, 
        train_lgb, 
        valid_sets=[valid_lgb], 
        num_boost_round=2000,
        callbacks=callbacks
    )
    
    lgb_time = time.time() - start_time
    mem_after_lgb = get_process_memory_mb()
    
    print(f"Training time LightGBM: {lgb_time:.2f} сек")
    print(f"Memory: {mem_after_lgb - mem_before_lgb:.2f} MB")

    model_lgb.save_model("lgb_model.txt")

    lgb_preds = model_lgb.predict(test_df.select(LGBM_FEATURES).to_pandas())
    lgb_preds_cold = model_lgb.predict(test_df_cold_start.select(LGBM_FEATURES).to_pandas())

    calculate_metrics(y_test, lgb_preds, "LightGBM", "Global Test")
    calculate_metrics(y_test_cold, lgb_preds_cold, "LightGBM", "Cold Start (1-5)")

    print("\nPipeline finished.")

if __name__ == "__main__":
    train_and_evaluate()