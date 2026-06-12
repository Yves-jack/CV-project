import math
from collections import defaultdict

import numpy as np


def interaction_keys(tweet):
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    values = (
        ("reply_user_id", tweet.get("in_reply_to_user_id_str") or tweet.get("in_reply_to_user_id")),
        ("reply_screen_name", (tweet.get("in_reply_to_screen_name") or "").lower()),
        ("quoted_status_id", tweet.get("quoted_status_id_str") or quoted.get("id_str")),
        ("quoted_user_id", quoted_user.get("id_str") or quoted_user.get("id")),
        ("quoted_user_screen_name", (quoted_user.get("screen_name") or "").lower()),
        ("quoted_reply_user_id", quoted.get("in_reply_to_user_id_str") or quoted.get("in_reply_to_user_id")),
        ("quoted_reply_screen_name", (quoted.get("in_reply_to_screen_name") or "").lower()),
    )
    for name, value in values:
        if value not in (None, ""):
            yield f"{name}={value}"


def fit_interaction_priors(tweets, y, indexes):
    stats = defaultdict(lambda: [0, 0])
    for idx in indexes:
        label = int(y[idx])
        for key in interaction_keys(tweets[idx]):
            stats[key][0] += label
            stats[key][1] += 1
    return stats, float(np.mean(y[indexes]))


def interaction_prior_scores(tweets, stats, global_rate, alpha=10.0, min_count=3):
    global_rate = min(max(global_rate, 1e-4), 1.0 - 1e-4)
    global_logit = math.log(global_rate / (1.0 - global_rate))
    scores = np.empty(len(tweets), dtype=np.float64)
    for idx, tweet in enumerate(tweets):
        weighted = 0.0
        weight_sum = 0.0
        for key in interaction_keys(tweet):
            pos, count = stats.get(key, (0, 0))
            if count < min_count:
                continue
            rate = (pos + alpha * global_rate) / (count + alpha)
            rate = min(max(rate, 1e-4), 1.0 - 1e-4)
            weight = math.log1p(count)
            weighted += weight * math.log(rate / (1.0 - rate))
            weight_sum += weight
        scores[idx] = weighted / weight_sum if weight_sum else global_logit
    return scores
