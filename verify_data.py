import polars as pl
import config

def verify_processed_data():
    print("--- STARTING TECHNICAL DATA AUDIT (SVD EDITION) ---")
    try:
        df = pl.read_parquet(config.PROCESSED_DATA_PATH)
    except FileNotFoundError:
        print(f"Critical Error: File {config.PROCESSED_DATA_PATH} not found.")
        return

    print("\n1. Checking Schema (SVD Components):")
    svd_cols = [c for c in df.columns if "svd" in c]
    print(f"Found {len(svd_cols)} SVD components.")
    print(df.select(svd_cols).schema)

    print(f"\n2. Total records count: {df.height}")

    print("\n3. Checking vector reliability:")
    null_svd = df.filter(pl.all_horizontal(pl.col(svd_cols) == 0)).height
    print(f"Records with empty SVD vectors: {null_svd} (should be minimal)")

    print("\n4. Index Correctness:")
    idx_cols = [c for c in df.columns if "_idx" in c]
    for col in idx_cols:
        print(f" - {col}: {df[col].n_unique()} unique values")
        
    print("\n5. Data Example (SVD Profiles):")
    display_cols = ["user_idx", "ID_idx"] + svd_cols[:3]
    print(df.select(display_cols).head(3))

    print("\n--- AUDIT COMPLETED ---")

if __name__ == "__main__":
    verify_processed_data()