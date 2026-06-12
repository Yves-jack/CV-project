import csv
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

from .config import RANDOM_SEED
from .text_utils import user_key


def best_threshold(scores, y_true):
    order = np.argsort(scores)
    candidates = np.unique(scores[order])
    if len(candidates) > 800:
        candidates = np.quantile(scores, np.linspace(0.02, 0.98, 400))
    best_acc = -1.0
    best_threshold_value = 0.0
    best_pos = 0.0
    for threshold in candidates:
        pred = scores >= threshold
        acc = accuracy_score(y_true, pred)
        if acc > best_acc:
            best_acc = acc
            best_threshold_value = float(threshold)
            best_pos = float(pred.mean())
    return best_acc, best_threshold_value, best_pos


def threshold_for_positive_rate(scores, positive_rate):
    positive_rate = min(max(float(positive_rate), 0.01), 0.99)
    return float(np.quantile(scores, 1.0 - positive_rate))


def accuracy_at_threshold(scores, y_true, threshold):
    pred = scores >= threshold
    return accuracy_score(y_true, pred), float(pred.mean())


def average_by_user(tweets, scores):
    groups = defaultdict(list)
    for idx, tweet in enumerate(tweets):
        groups[user_key(tweet)].append(idx)
    averaged = np.array(scores, dtype=np.float64)
    for indexes in groups.values():
        if len(indexes) <= 1:
            continue
        mean = float(np.mean(averaged[indexes]))
        averaged[indexes] = mean
    return averaged


def write_submission(path, ids, scores, threshold):
    pred = scores >= threshold
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Prediction"])
        for sample_id, label in zip(ids, pred):
            writer.writerow([sample_id, int(label)])
    print(f"{path.name}: positives={int(pred.sum())}/{len(pred)} ({pred.mean():.4f}), threshold={threshold:.6f}")


def standardize(values):
    return (values - np.mean(values)) / (np.std(values) + 1e-6)


def model_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def model_specs():
    return [
        (
            "linearsvc_c0_5",
            LinearSVC(C=0.5, dual="auto", random_state=RANDOM_SEED),
        ),
        (
            "linearsvc_c0_7",
            LinearSVC(C=0.7, dual="auto", random_state=RANDOM_SEED),
        ),
        (
            "linearsvc_c1_0",
            LinearSVC(C=1.0, dual="auto", random_state=RANDOM_SEED),
        ),
    ]


def weight_grid(n_columns, steps=10):
    if n_columns == 1:
        yield np.array([1.0], dtype=np.float64)
        return

    def rec(remaining_steps, remaining_columns, prefix):
        if remaining_columns == 1:
            yield prefix + [remaining_steps]
            return
        for value in range(remaining_steps + 1):
            yield from rec(remaining_steps - value, remaining_columns - 1, prefix + [value])

    for weights in rec(steps, n_columns, []):
        arr = np.array(weights, dtype=np.float64) / steps
        if arr.sum() > 0:
            yield arr


def search_blend_weights(valid_score_columns, valid_tweets, y_valid):
    names = list(valid_score_columns)
    columns = [valid_score_columns[name] for name in names]
    best = None
    for weights in weight_grid(len(columns), steps=10):
        scores = sum(weight * column for weight, column in zip(weights, columns))
        grouped = average_by_user(valid_tweets, scores)
        acc, threshold, pos = best_threshold(grouped, y_valid)
        if best is None or acc > best[0]:
            best = (acc, threshold, pos, weights)
    acc, threshold, pos, weights = best
    selected = [(name, float(weight)) for name, weight in zip(names, weights) if weight > 1e-9]
    print("selected blend weights:", {name: round(weight, 2) for name, weight in selected})
    print(f"selected blend validation_accuracy={acc:.4f}, threshold={threshold:.6f}, positive_rate={pos:.4f}")
    return [name for name, _ in selected], np.array([weight for _, weight in selected]), threshold
