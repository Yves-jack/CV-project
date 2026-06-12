import numpy as np
from sklearn.svm import LinearSVC

from social_role.features import build_features
from social_role.models import average_by_user, best_threshold, model_scores, standardize
from social_role.priors import fit_interaction_priors, interaction_prior_scores

from .config import RANDOM_SEED


def build_sparse_feature_matrices(train_tweets, test_tweets):
    print("building sparse teacher features", flush=True)
    return build_features(train_tweets, test_tweets)


def sparse_teacher_valid_scores(x_train, train_tweets, y, train_idx, valid_idx):
    valid_tweets = [train_tweets[i] for i in valid_idx]

    print("training sparse teacher on split", flush=True)
    split_svc = LinearSVC(C=1.0, dual="auto", random_state=RANDOM_SEED)
    split_svc.fit(x_train[train_idx], y[train_idx])
    valid_svc = standardize(model_scores(split_svc, x_train[valid_idx]))

    split_prior_stats, split_prior_global = fit_interaction_priors(train_tweets, y, train_idx)
    valid_prior = standardize(interaction_prior_scores(valid_tweets, split_prior_stats, split_prior_global))
    valid_teacher = 0.8 * valid_svc + 0.2 * valid_prior
    grouped = average_by_user(valid_tweets, valid_teacher)
    acc, thr, pos = best_threshold(grouped, y[valid_idx])
    print(
        f"sparse_teacher validation_accuracy={acc:.4f}, threshold={thr:.6f}, positive_rate={pos:.4f}",
        flush=True,
    )
    return valid_teacher.astype(np.float32)


def sparse_teacher_test_scores(x_train, x_test, train_tweets, y, test_tweets):
    print("training sparse teacher on all rows", flush=True)
    final_svc = LinearSVC(C=1.0, dual="auto", random_state=RANDOM_SEED)
    final_svc.fit(x_train, y)
    test_svc = standardize(model_scores(final_svc, x_test))

    final_prior_stats, final_prior_global = fit_interaction_priors(train_tweets, y, np.arange(len(y)))
    test_prior = standardize(interaction_prior_scores(test_tweets, final_prior_stats, final_prior_global))
    test_teacher = 0.8 * test_svc + 0.2 * test_prior
    return test_teacher.astype(np.float32)


def build_teacher_scores(train_tweets, y, test_tweets, train_idx, valid_idx):
    """Build a strong sparse-linear teacher for stacking."""
    x_train, x_test = build_sparse_feature_matrices(train_tweets, test_tweets)
    valid_teacher = sparse_teacher_valid_scores(x_train, train_tweets, y, train_idx, valid_idx)
    test_teacher = sparse_teacher_test_scores(x_train, x_test, train_tweets, y, test_tweets)
    return valid_teacher, test_teacher
