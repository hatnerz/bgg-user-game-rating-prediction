import polars as pl
import lightgbm as lgb
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
import config

def prepare_data():
    print("1. Processed data loading...")
    df_final = pl.read_parquet(config.PROCESSED_DATA_PATH)
    
    print("2. Group Shuffle Split by users...")
    df_shuffled = df_final.sample(fraction=1.0, shuffle=True, seed=42)
    
    df_shuffled = df_shuffled.with_columns([
        pl.int_range(1, pl.len() + 1).over("user_idx").alias("user_row_num"),
        pl.len().over("user_idx").alias("user_total_ratings")
    ])
    
    train_df = df_shuffled.filter(pl.col("user_row_num") <= pl.col("user_total_ratings") * 0.8)
    test_df = df_shuffled.filter(pl.col("user_row_num") > pl.col("user_total_ratings") * 0.8)
    
    train_df = train_df.drop(["user_row_num", "user_total_ratings"])
    test_df = test_df.drop(["user_row_num", "user_total_ratings"])
    
    print(f"Train size: {train_df.height} | Test size: {test_df.height}")

    print("3. Cold Start filtering (users with 1-5 ratings) from test set...")
    user_activity = train_df.group_by("user_idx").agg(pl.len().alias("train_rating_count"))
    cold_start_users = user_activity.filter(
        (pl.col("train_rating_count") >= 1) & (pl.col("train_rating_count") <= 5)
    ).select("user_idx")
    
    test_df_cold_start = test_df.join(cold_start_users, on="user_idx", how="semi")
    
    print("4. Historical stats calculating (Leave-One-Out for Train)...")
    global_mean = train_df.select(pl.col("rating").mean()).item()
    
    user_stats = train_df.group_by("user_idx").agg([
        pl.col("rating").sum().alias("user_sum"),
        pl.len().alias("user_count")
    ])
    item_stats = train_df.group_by("ID_idx").agg([
        pl.col("rating").sum().alias("item_sum"),
        pl.len().alias("item_count")
    ])

    train_df = train_df.join(user_stats, on="user_idx", how="left").join(item_stats, on="ID_idx", how="left")
    train_df = train_df.with_columns([
        pl.when(pl.col("user_count") > 1)
        .then((pl.col("user_sum") - pl.col("rating")) / (pl.col("user_count") - 1))
        .otherwise(global_mean).alias("user_mean"),
        
        pl.when(pl.col("item_count") > 1)
        .then((pl.col("item_sum") - pl.col("rating")) / (pl.col("item_count") - 1))
        .otherwise(global_mean).alias("item_mean")
    ])
    train_df = train_df.drop(["user_sum", "item_sum"])

    def inject_stats_test(df):
        res = df.join(user_stats, on="user_idx", how="left").join(item_stats, on="ID_idx", how="left")
        res = res.with_columns([
            (pl.col("user_sum") / pl.col("user_count")).fill_null(global_mean).alias("user_mean"),
            (pl.col("item_sum") / pl.col("item_count")).fill_null(global_mean).alias("item_mean"),
            pl.col("user_count").fill_null(0),
            pl.col("item_count").fill_null(0)
        ])
        return res.drop(["user_sum", "item_sum"])

    test_df = inject_stats_test(test_df)
    test_df_cold_start = inject_stats_test(test_df_cold_start)

    print("5. ALS training for collaborative embeddings (Matrix Factorization)...")
    n_users = df_final["user_idx"].max() + 1
    n_items = df_final["ID_idx"].max() + 1
    
    sparse_user_item = sp.csr_matrix(
        (train_df["rating"].to_numpy(), (train_df["user_idx"].to_numpy(), train_df["ID_idx"].to_numpy())), 
        shape=(n_users, n_items)
    )
    
    als_model = AlternatingLeastSquares(factors=16, regularization=0.1, iterations=15, random_state=42)
    als_model.fit(sparse_user_item)
    
    u_schema = [f"u_emb_{i}" for i in range(16)]
    i_schema = [f"i_emb_{i}" for i in range(16)]
    
    u_emb_df = pl.DataFrame(als_model.user_factors, schema=u_schema).with_columns(pl.Series("user_idx", range(n_users)))
    i_emb_df = pl.DataFrame(als_model.item_factors, schema=i_schema).with_columns(pl.Series("ID_idx", range(n_items)))
    
    train_df = train_df.join(u_emb_df, on="user_idx", how="left").join(i_emb_df, on="ID_idx", how="left")
    test_df = test_df.join(u_emb_df, on="user_idx", how="left").join(i_emb_df, on="ID_idx", how="left")
    test_df_cold_start = test_df_cold_start.join(u_emb_df, on="user_idx", how="left").join(i_emb_df, on="ID_idx", how="left")

    print("6. lgb.Dataset generation for hybrid model...")
    svd_cols = [c for c in df_final.columns if "svd" in c]
    emb_cols = [f"u_emb_{i}" for i in range(16)] + [f"i_emb_{i}" for i in range(16)]
    
    features = [
        "primary_designer_idx",
        "averageweight", "playingtime", "minplayers", "maxplayers", "minage", "yearpublished",
        "user_mean", "item_mean", "user_count", "item_count"
    ] + svd_cols + emb_cols
    
    categorical_features = ["primary_designer_idx"]

    train_lgb = lgb.Dataset(
        train_df.select(features).to_pandas(),
        label=train_df.select("rating").to_numpy().flatten(),
        categorical_feature=categorical_features,
        free_raw_data=False 
    )
    
    valid_lgb = lgb.Dataset(
        test_df.select(features).to_pandas(),
        label=test_df.select("rating").to_numpy().flatten(),
        categorical_feature=categorical_features,
        reference=train_lgb,
        free_raw_data=False 
    )

    print("Data preparing finished.")
    return train_lgb, valid_lgb, train_df, test_df, test_df_cold_start, features

if __name__ == "__main__":
    prepare_data()