from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEST_PATH = DATA_DIR / "kaggle_test.jsonl"
OUTPUT_PATH = DATA_DIR / "prediction.csv"

RANDOM_SEED = 20260525
VALIDATION_FRACTION = 0.18
VALIDATION_SEEDS = [20260525, 20260526, 20260527]

# This is the current experimental submission calibration. The confirmed
# public-best version before this candidate used the validation-optimal
# threshold directly.
PUBLIC_RATE_TARGET = 0.455
