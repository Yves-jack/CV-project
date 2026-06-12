import math
import re
import zlib
from collections import Counter, defaultdict

import numpy as np

from social_role.text_utils import (
    clean_source,
    full_text,
    log_bucket,
    quoted_text,
    ratio_bucket,
    safe_len,
    text_fields,
    tweet_has_hashtag,
    tweet_has_media,
    tweet_has_url,
    user_key,
)

from .config import MAX_TOKENS_PER_EXAMPLE, NUM_BUCKETS


TOKEN_RE = re.compile(r"(?u)(?:https?://\S+|[@#]?\w\w+|[^\w\s])")


def stable_hash(text):
    return zlib.crc32(text.encode("utf-8")) % NUM_BUCKETS


def safe_float(value):
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def log1p_scaled(value, scale=10.0):
    return math.log1p(safe_float(value)) / scale


def bool_float(value):
    return 1.0 if bool(value) else 0.0


def short_token(name, value):
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", str(value).lower()).strip("_")
    return f"{name}={cleaned[:60] or 'missing'}"


def compute_user_activity_features(tweets):
    grouped = defaultdict(list)
    for tweet in tweets:
        grouped[user_key(tweet)].append(tweet)

    features_by_user = {}
    for key, rows in grouped.items():
        n_rows = len(rows)
        sources = Counter(clean_source(row.get("source")) for row in rows)
        langs = Counter(row.get("lang") for row in rows)
        reply_users = set()
        quoted_users = set()
        quoted_statuses = set()
        text_chars = 0
        quoted_chars = 0
        for row in rows:
            reply_user = row.get("in_reply_to_user_id_str") or row.get("in_reply_to_user_id")
            if reply_user:
                reply_users.add(reply_user)
            quoted = row.get("quoted_status") or {}
            quoted_user = quoted.get("user") or {}
            quoted_user_id = quoted_user.get("id_str") or quoted_user.get("id")
            quoted_status_id = row.get("quoted_status_id_str") or quoted.get("id_str")
            if quoted_user_id:
                quoted_users.add(quoted_user_id)
            if quoted_status_id:
                quoted_statuses.add(quoted_status_id)
            text_chars += len(full_text(row))
            quoted_chars += len(quoted_text(row))

        values = {
            "tweet_count_bin": log_bucket(n_rows),
            "reply_rate_bin": ratio_bucket(sum(row.get("in_reply_to_status_id") is not None for row in rows), n_rows),
            "quote_rate_bin": ratio_bucket(sum(isinstance(row.get("quoted_status"), dict) for row in rows), n_rows),
            "media_rate_bin": ratio_bucket(sum(tweet_has_media(row) for row in rows), n_rows),
            "url_rate_bin": ratio_bucket(sum(tweet_has_url(row) for row in rows), n_rows),
            "hashtag_rate_bin": ratio_bucket(sum(tweet_has_hashtag(row) for row in rows), n_rows),
            "sensitive_rate_bin": ratio_bucket(sum(bool(row.get("possibly_sensitive")) for row in rows), n_rows),
            "unique_reply_users_bin": log_bucket(len(reply_users)),
            "unique_quoted_users_bin": log_bucket(len(quoted_users)),
            "unique_quoted_statuses_bin": log_bucket(len(quoted_statuses)),
            "avg_text_chars_bin": log_bucket(text_chars / n_rows),
            "avg_quoted_chars_bin": log_bucket(quoted_chars / n_rows),
            "mode_source": sources.most_common(1)[0][0] if sources else "",
            "mode_lang": langs.most_common(1)[0][0] if langs else "",
        }
        features_by_user[key] = [short_token("group_" + name, value) for name, value in values.items()]
    return features_by_user


def iter_text_tokens(text):
    words = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    words = words[:220]
    for word in words:
        yield "w:" + word
    for left, right in zip(words, words[1:]):
        yield "wb:" + left + "_" + right

    compact = re.sub(r"\s+", " ", text.lower())[:900]
    emitted = 0
    for n in (3, 4, 5):
        for i in range(max(0, len(compact) - n + 1)):
            if emitted >= 260:
                return
            yield f"c{n}:" + compact[i : i + n]
            emitted += 1


def categorical_tokens(tweet, activity_tokens):
    user = tweet.get("user") or {}
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    entities = tweet.get("entities") or {}
    extended = tweet.get("extended_tweet") or {}
    extended_entities = extended.get("entities") or {}

    values = (
        ("lang", tweet.get("lang")),
        ("source", clean_source(tweet.get("source"))),
        ("reply", tweet.get("in_reply_to_status_id") is not None),
        ("reply_user", tweet.get("in_reply_to_user_id") is not None),
        ("quote", isinstance(tweet.get("quoted_status"), dict)),
        ("has_place", isinstance(tweet.get("place"), dict)),
        ("possibly_sensitive", tweet.get("possibly_sensitive")),
        ("user_default_profile", user.get("default_profile")),
        ("user_default_image", user.get("default_profile_image")),
        ("user_geo", user.get("geo_enabled")),
        ("user_banner", bool(user.get("profile_banner_url"))),
        ("user_url", bool(user.get("url"))),
        ("user_verified", user.get("verified")),
        ("user_translator_type", user.get("translator_type")),
        ("quoted_verified", quoted_user.get("verified")),
        ("quoted_default_profile", quoted_user.get("default_profile")),
        ("quoted_source", clean_source(quoted.get("source"))),
        ("tweet_chars_bin", log_bucket(len(full_text(tweet)))),
        ("desc_chars_bin", log_bucket(len(user.get("description") or ""))),
        ("hashtags_bin", log_bucket(safe_len(entities.get("hashtags")) + safe_len(extended_entities.get("hashtags")))),
        ("mentions_bin", log_bucket(safe_len(entities.get("user_mentions")) + safe_len(extended_entities.get("user_mentions")))),
        ("urls_bin", log_bucket(safe_len(entities.get("urls")) + safe_len(extended_entities.get("urls")))),
        ("retweets_bin", log_bucket(tweet.get("retweet_count"))),
        ("favorites_bin", log_bucket(tweet.get("favorite_count"))),
        ("user_followers_bin", log_bucket(user.get("followers_count"))),
        ("user_friends_bin", log_bucket(user.get("friends_count"))),
        ("user_listed_bin", log_bucket(user.get("listed_count"))),
        ("user_statuses_bin", log_bucket(user.get("statuses_count"))),
        ("quoted_followers_bin", log_bucket(quoted_user.get("followers_count"))),
        ("quoted_friends_bin", log_bucket(quoted_user.get("friends_count"))),
    )
    for name, value in values:
        if value not in (None, ""):
            yield "m:" + short_token(name, value)

    for hashtag in entities.get("hashtags") or []:
        text = hashtag.get("text")
        if text:
            yield "m:" + short_token("hashtag", text)
    for url in entities.get("urls") or []:
        display = (url.get("display_url") or "").split("/")[0]
        if display:
            yield "m:" + short_token("domain", display)

    for token in activity_tokens or []:
        yield "m:" + token


def dense_features(tweet, activity_tokens=None):
    user = tweet.get("user") or {}
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    entities = tweet.get("entities") or {}
    media_entities = tweet.get("extended_entities") or {}

    followers = safe_float(user.get("followers_count"))
    friends = safe_float(user.get("friends_count"))
    listed = safe_float(user.get("listed_count"))
    statuses = safe_float(user.get("statuses_count"))
    favourites = safe_float(user.get("favourites_count"))
    q_followers = safe_float(quoted_user.get("followers_count"))
    q_friends = safe_float(quoted_user.get("friends_count"))

    return np.array(
        [
            log1p_scaled(followers),
            log1p_scaled(friends),
            log1p_scaled(listed),
            log1p_scaled(statuses),
            log1p_scaled(favourites),
            math.log1p(followers) - math.log1p(friends),
            math.log1p(listed) - math.log1p(followers),
            math.log1p(favourites) - math.log1p(statuses),
            bool_float(user.get("verified")),
            bool_float(user.get("default_profile")),
            bool_float(user.get("default_profile_image")),
            bool_float(user.get("geo_enabled")),
            bool_float(user.get("profile_banner_url")),
            bool_float(user.get("url")),
            log1p_scaled(q_followers),
            log1p_scaled(q_friends),
            math.log1p(q_followers) - math.log1p(q_friends),
            bool_float(quoted_user.get("verified")),
            len(full_text(tweet)) / 280.0,
            len(quoted_text(tweet)) / 280.0,
            len(user.get("description") or "") / 160.0,
            safe_len(entities.get("hashtags")) / 8.0,
            safe_len(entities.get("user_mentions")) / 8.0,
            safe_len(entities.get("urls")) / 6.0,
            safe_len(entities.get("media")) / 4.0 + safe_len(media_entities.get("media")) / 4.0,
            log1p_scaled(tweet.get("retweet_count")),
            log1p_scaled(tweet.get("favorite_count")),
            log1p_scaled(tweet.get("quote_count")),
            log1p_scaled(tweet.get("reply_count")),
            len(activity_tokens or []) / 16.0,
            bool_float(tweet.get("in_reply_to_status_id") is not None),
            bool_float(isinstance(tweet.get("quoted_status"), dict)),
            bool_float(tweet_has_url(tweet)),
            bool_float(tweet_has_hashtag(tweet)),
            bool_float(tweet_has_media(tweet)),
        ],
        dtype=np.float32,
    )


def example_features(tweet, activity_tokens):
    text, desc = text_fields(tweet)
    tokens = []
    tokens.extend(iter_text_tokens(text))
    tokens.extend(iter_text_tokens(desc))
    tokens.extend(categorical_tokens(tweet, activity_tokens))
    if not tokens:
        tokens = ["empty"]
    if len(tokens) > MAX_TOKENS_PER_EXAMPLE:
        tokens = tokens[:MAX_TOKENS_PER_EXAMPLE]
    ids = np.fromiter((stable_hash(token) for token in tokens), dtype=np.int64)
    return ids, dense_features(tweet, activity_tokens)


def build_deep_features(train_tweets, test_tweets):
    all_tweets = train_tweets + test_tweets
    print("computing deep user activity tokens", flush=True)
    activity_by_user = compute_user_activity_features(all_tweets)

    token_ids = []
    dense_rows = []
    for idx, tweet in enumerate(all_tweets, 1):
        ids, dense = example_features(tweet, activity_by_user.get(user_key(tweet)))
        token_ids.append(ids)
        dense_rows.append(dense)
        if idx % 50000 == 0:
            print(f"deep prepared {idx}/{len(all_tweets)} rows", flush=True)

    dense_all = np.vstack(dense_rows).astype(np.float32)
    n_train = len(train_tweets)
    mean = dense_all[:n_train].mean(axis=0, keepdims=True)
    std = dense_all[:n_train].std(axis=0, keepdims=True) + 1e-6
    dense_all = (dense_all - mean) / std
    return token_ids[:n_train], dense_all[:n_train], token_ids[n_train:], dense_all[n_train:]
