import lightgbm as lgb
import numpy as np
import polars as pl
from split_and_prep import prepare_data

def run_demo():
    print("1. Preparing data (loading test set)...")
    _, _, _, test_df, _, LGBM_FEATURES = prepare_data()
    
    print("\n2. Loading trained weights from disk...")
    try:
        model_lgb = lgb.Booster(model_file="lgb_model.txt")
        item_stats = pl.read_parquet("baseline_item_bias.parquet")
        user_stats = pl.read_parquet("baseline_user_bias.parquet")
        with open("global_mean.txt", "r") as f:
            global_mean = float(f.read().strip())
    except FileNotFoundError:
        print("Error: Model files not found. Run train.py first.")
        return

    N = 30    
    print("\n3. Selecting {N} random transactions for visual testing:")
    sample_df = test_df.sample(n=N, seed=123)
    
    # --- LightGBM Inference ---
    lgb_preds = model_lgb.predict(sample_df.select(LGBM_FEATURES).to_pandas())
    
    # --- Baseline Inference ---
    pred_df = sample_df.join(item_stats, on="ID_idx", how="left").fill_null(0)
    pred_df = pred_df.join(user_stats, on="user_idx", how="left").fill_null(0)
    baseline_raw = global_mean + pred_df["item_bias"] + pred_df["user_bias"]
    baseline_preds = np.clip(baseline_raw.to_numpy(), 1.0, 10.0)
    
    actual_ratings = sample_df["rating"].to_numpy()
    
    for i in range(N):
        row = sample_df.row(i, named=True)
        print("=" * 60)
        print(f"User ID: {row['user_idx']} | Game ID: {row['ID_idx']}")
        print(f"Game Params: Weight {row['averageweight']:.2f} | Time: {row['playingtime']} min | Year: {row['yearpublished']}")
        print("-" * 60)
        print(f"ACTUAL USER RATING:      {actual_ratings[i]:.2f}")
        print(f"Hybrid Pred (LightGBM):  {lgb_preds[i]:.2f}")
        print(f"Baseline Pred (Stats):   {baseline_preds[i]:.2f}")
        
    print("=" * 60)

if __name__ == "__main__":
    run_demo()