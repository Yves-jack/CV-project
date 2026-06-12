import json
from collections import Counter, defaultdict

import numpy as np

from .config import RANDOM_SEED, VALIDATION_FRACTION
from .text_utils import user_key


def read_jsonl(path, has_label):
    tweets = []
    y = []
    ids = []
    with path.open(encoding="utf-8") as f:
        for row_count, line in enumerate(f, 1):
            tweet = json.loads(line)
            tweets.append(tweet)
            ids.append(tweet["challenge_id"])
            if has_label:
                y.append(int(tweet["label"]))
            if row_count % 50000 == 0:
                print(f"loaded {row_count} rows from {path.name}", flush=True)
    return tweets, np.array(y, dtype=np.int8), ids


def group_split(tweets, y, seed=RANDOM_SEED):
    groups = defaultdict(list)
    for idx, tweet in enumerate(tweets):
        groups[user_key(tweet)].append(idx)

    items = list(groups.values())
    rng = np.random.default_rng(seed)
    rng.shuffle(items)

    label_counts = Counter(int(label) for label in y)
    target = {label: int(count * VALIDATION_FRACTION) for label, count in label_counts.items()}
    seen = Counter()
    train_idx = []
    valid_idx = []
    for indexes in items:
        label = int(y[indexes[0]])
        if seen[label] < target[label]:
            valid_idx.extend(indexes)
            seen[label] += len(indexes)
        else:
            train_idx.extend(indexes)
    return np.array(train_idx), np.array(valid_idx)
