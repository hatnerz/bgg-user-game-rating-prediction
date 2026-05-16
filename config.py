# config.py

REVIEWS_PATH = "data/bgg-26m-reviews.csv"
GAMES_PATH = "data/games_detailed_info2025.csv"
PROCESSED_DATA_PATH = "data/processed_data.parquet"

REVIEWS_COLS = ["user", "ID", "rating"]

GAMES_COLS = [
    "id", "boardgamemechanic", "boardgamecategory", 
    "averageweight", "playingtime", "minplayers", 
    "maxplayers", "minage", "yearpublished", "boardgamedesigner"
]

MECH_SVD_COMPONENTS = 32
CAT_SVD_COMPONENTS = 16

CATEGORICAL_COLS = [
    "user", "ID", "primary_designer"
]