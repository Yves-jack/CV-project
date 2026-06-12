from collections import defaultdict

import numpy as np

from .config import OUTPUT_PATH, PUBLIC_RATE_TARGET, TEST_PATH, TRAIN_PATH, VALIDATION_SEEDS
from .data import group_split, read_jsonl
from .features import build_features
from .models import (
    accuracy_at_threshold,
    average_by_user,
    best_threshold,
    model_scores,
    model_specs,
    search_blend_weights,
    standardize,
    threshold_for_positive_rate,
    write_submission,
)
from .priors import fit_interaction_priors, interaction_prior_scores


def main():
    print(
        "Using scikit-learn TF-IDF + linear models. "
        "This is a CPU sparse-linear pipeline, not a GPU deep-learning pipeline.",
        flush=True,
    )
    print("reading data", flush=True)
    train_tweets, y, _ = read_jsonl(TRAIN_PATH, has_label=True)
    test_tweets, _, test_ids = read_jsonl(TEST_PATH, has_label=False)
    print(f"train rows={len(train_tweets)}, positive_rate={y.mean():.4f}", flush=True)

    x_train, x_test = build_features(train_tweets, test_tweets)

    validation_parts = defaultdict(list)
    all_valid_tweets = []
    all_valid_y = []
    for split_no, seed in enumerate(VALIDATION_SEEDS, 1):
        train_idx, valid_idx = group_split(train_tweets, y, seed=seed)
        valid_tweets = [train_tweets[i] for i in valid_idx]
        all_valid_tweets.extend(valid_tweets)
        all_valid_y.append(y[valid_idx])
        print(f"group split {split_no}/{len(VALIDATION_SEEDS)} seed={seed}: train={len(train_idx)}, valid={len(valid_idx)}", flush=True)

        for name, model in model_specs():
            print(f"training {name} on split seed={seed}", flush=True)
            model.fit(x_train[train_idx], y[train_idx])
            v = standardize(model_scores(model, x_train[valid_idx]))
            validation_parts[name].append(v)
            acc, thr, pos = best_threshold(v, y[valid_idx])
            print(f"{name} seed={seed}: validation_accuracy={acc:.4f}, threshold={thr:.6f}, positive_rate={pos:.4f}", flush=True)

        print(f"fitting interaction prior scorer on split seed={seed}", flush=True)
        prior_stats, prior_global = fit_interaction_priors(train_tweets, y, train_idx)
        prior_scores = standardize(interaction_prior_scores(valid_tweets, prior_stats, prior_global))
        validation_parts["interaction_prior"].append(prior_scores)
        acc, thr, pos = best_threshold(average_by_user(valid_tweets, prior_scores), y[valid_idx])
        print(f"interaction_prior seed={seed}: validation_accuracy={acc:.4f}, threshold={thr:.6f}, positive_rate={pos:.4f}", flush=True)

    validation_score_columns = {name: np.concatenate(parts) for name, parts in validation_parts.items()}
    y_valid_all = np.concatenate(all_valid_y)

    selected_names, selected_weights, selected_threshold = search_blend_weights(
        validation_score_columns, all_valid_tweets, y_valid_all
    )
    valid_scores = sum(
        weight * validation_score_columns[name] for name, weight in zip(selected_names, selected_weights)
    )
    valid_group_scores = average_by_user(all_valid_tweets, valid_scores)
    raw_acc, raw_thr, raw_pos = best_threshold(valid_scores, y_valid_all)
    group_acc, group_thr, group_pos = best_threshold(valid_group_scores, y_valid_all)
    print(f"blend raw: validation_accuracy={raw_acc:.4f}, threshold={raw_thr:.6f}, positive_rate={raw_pos:.4f}")
    print(f"blend grouped: validation_accuracy={group_acc:.4f}, threshold={group_thr:.6f}, positive_rate={group_pos:.4f}")

    if PUBLIC_RATE_TARGET is not None:
        rate_threshold = threshold_for_positive_rate(valid_group_scores, PUBLIC_RATE_TARGET)
        rate_acc, rate_pos = accuracy_at_threshold(valid_group_scores, y_valid_all, rate_threshold)
        print(
            f"blend rate-calibrated: validation_accuracy={rate_acc:.4f}, "
            f"threshold={rate_threshold:.6f}, positive_rate={rate_pos:.4f}"
        )
        selected_threshold = rate_threshold

    print("training final models on all labeled rows", flush=True)
    final_test_columns = {}
    for name, model in model_specs():
        if name not in selected_names:
            continue
        print(f"final training {name}", flush=True)
        model.fit(x_train, y)
        scores = model_scores(model, x_test)
        final_test_columns[name] = standardize(scores)
    if "interaction_prior" in selected_names:
        print("final fitting interaction prior scorer", flush=True)
        final_prior_stats, final_prior_global = fit_interaction_priors(train_tweets, y, np.arange(len(y)))
        final_test_columns["interaction_prior"] = standardize(
            interaction_prior_scores(test_tweets, final_prior_stats, final_prior_global)
        )

    test_scores = sum(weight * final_test_columns[name] for name, weight in zip(selected_names, selected_weights))
    test_group_scores = average_by_user(test_tweets, test_scores)
    write_submission(OUTPUT_PATH, test_ids, test_group_scores, selected_threshold)
