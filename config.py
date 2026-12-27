from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "daily-min-temperatures-melbourne.csv"
ASSETS_DIR = BASE_DIR / "assets"

ASSETS_DIR.mkdir(exist_ok=True)


HOLDOUT_DAYS = 365
FORECAST_DAYS = 365
SEASON_LENGTH = 365
