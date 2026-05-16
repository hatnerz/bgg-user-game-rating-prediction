import polars as pl
import config
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD

def apply_svd_to_metadata(df, col_name, n_components):
    print(f"--- SVD generation for {col_name} ({n_components} components) ---")
    texts = df[col_name].fill_null("").to_list()
    
    # Використовуємо CountVectorizer для отримання бінарної матриці наявності ознак
    vectorizer = CountVectorizer(tokenizer=lambda x: x.split(', '), token_pattern=None, binary=True)
    matrix = vectorizer.fit_transform(texts)
    
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    reduced_vectors = svd.fit_transform(matrix)
    
    new_cols = [f"{col_name}_svd_{i}" for i in range(n_components)]
    return pl.DataFrame(reduced_vectors, schema=new_cols)

def run_etl():
    print("1. Lazy reading...")
    reviews_lazy = pl.scan_csv(config.REVIEWS_PATH).select(config.REVIEWS_COLS)
    games_lazy = pl.scan_csv(config.GAMES_PATH).select(config.GAMES_COLS)

    print("2. Metadata processing (SVD)...")
    games_df = games_lazy.collect()
    
    games_df = games_df.with_columns([
        pl.col("boardgamemechanic").str.replace_all(r"\[|\]|'|\"", ""),
        pl.col("boardgamecategory").str.replace_all(r"\[|\]|'|\"", ""),
        pl.col("boardgamedesigner").str.replace_all(r"\[|\]|'|\"", "").str.split(", ").list.get(0).alias("primary_designer")
    ])

    mech_svd = apply_svd_to_metadata(games_df, "boardgamemechanic", config.MECH_SVD_COMPONENTS)
    cat_svd = apply_svd_to_metadata(games_df, "boardgamecategory", config.CAT_SVD_COMPONENTS)

    games_processed = pl.concat([games_df, mech_svd, cat_svd], how="horizontal").drop([
        "boardgamemechanic", "boardgamecategory", "boardgamedesigner"
    ])

    print("3. Joining with rating (transactions)...")
    df_joined = reviews_lazy.join(games_processed.lazy(), left_on="ID", right_on="id", how="inner")

    print("4. Label Encoding for ID and Designer...")
    df_encoded = df_joined.with_columns([
        pl.col(col).cast(pl.String).cast(pl.Categorical).to_physical().alias(f"{col}_idx")
        for col in config.CATEGORICAL_COLS
    ])

    print("5. Data Collecting...")
    df_final = df_encoded.collect()
    
    print(f"6. Saving to {config.PROCESSED_DATA_PATH}...")
    df_final.write_parquet(config.PROCESSED_DATA_PATH)
    print("ETL successfully finished!")

if __name__ == "__main__":
    run_etl()