from collections import Counter, defaultdict

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text_utils import (
    account_age_bucket,
    clean_source,
    full_text,
    log_bucket,
    meta_word_token,
    quoted_text,
    ratio_bucket,
    safe_len,
    text_fields,
    tweet_has_hashtag,
    tweet_has_media,
    tweet_has_url,
    user_key,
)


def meta_words(tweet, activity_features=None):
    user = tweet.get("user") or {}
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    entities = tweet.get("entities") or {}
    extended = tweet.get("extended_tweet") or {}
    extended_entities = extended.get("entities") or {}
    words = []

    for name, value in (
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
        ("user_translator_type", user.get("translator_type")),
        ("quoted_verified", quoted_user.get("verified")),
        ("quoted_default_profile", quoted_user.get("default_profile")),
        ("quoted_source", clean_source(quoted.get("source"))),
    ):
        if value not in (None, ""):
            words.append(meta_word_token(name, value))

    for name, value in (
        ("tweet_chars", len(full_text(tweet))),
        ("desc_chars", len(user.get("description") or "")),
        ("hashtags", safe_len(entities.get("hashtags")) + safe_len(extended_entities.get("hashtags"))),
        ("mentions", safe_len(entities.get("user_mentions")) + safe_len(extended_entities.get("user_mentions"))),
        ("urls", safe_len(entities.get("urls")) + safe_len(extended_entities.get("urls"))),
        ("retweets", tweet.get("retweet_count")),
        ("favorites", tweet.get("favorite_count")),
        ("user_listed", user.get("listed_count")),
        ("user_favourites", user.get("favourites_count")),
        ("user_statuses", user.get("statuses_count")),
        ("quoted_followers", quoted_user.get("followers_count")),
        ("quoted_friends", quoted_user.get("friends_count")),
        ("quoted_listed", quoted_user.get("listed_count")),
        ("quoted_statuses", quoted_user.get("statuses_count")),
    ):
        words.append(meta_word_token(name + "_bin", log_bucket(value)))

    for hashtag in entities.get("hashtags") or []:
        text = hashtag.get("text")
        if text:
            words.append(meta_word_token("hashtag", text))
    for url in entities.get("urls") or []:
        display = (url.get("display_url") or "").split("/")[0]
        if display:
            words.append(meta_word_token("domain", display))

    if activity_features:
        for key in activity_features:
            words.append("meta_" + key.lower().replace("=", "_")[:80])
    return " ".join(words)


def add_entity_features(features, prefix, entities):
    entities = entities or {}
    for name, value in (
        ("hashtags", entities.get("hashtags")),
        ("mentions", entities.get("user_mentions")),
        ("urls", entities.get("urls")),
        ("symbols", entities.get("symbols")),
    ):
        features[f"{prefix}_{name}_bin={log_bucket(safe_len(value))}"] = 1.0

    for hashtag in entities.get("hashtags") or []:
        text = (hashtag.get("text") or "").lower()
        if text:
            features[f"{prefix}_hashtag={text}"] = 1.0
    for url in entities.get("urls") or []:
        display = (url.get("display_url") or "").lower().split("/")[0]
        if display:
            features[f"{prefix}_url_domain={display}"] = 1.0


def add_profile_features(features, prefix, user, tweet_created):
    user = user or {}
    for name, value in (
        ("translator_type", user.get("translator_type")),
        ("lang", user.get("lang")),
        ("time_zone", user.get("time_zone")),
        ("profile_background_color", user.get("profile_background_color")),
        ("profile_link_color", user.get("profile_link_color")),
        ("profile_sidebar_border_color", user.get("profile_sidebar_border_color")),
        ("profile_sidebar_fill_color", user.get("profile_sidebar_fill_color")),
        ("profile_text_color", user.get("profile_text_color")),
        ("has_banner", bool(user.get("profile_banner_url"))),
        ("has_user_url", bool(user.get("url"))),
        ("verified", user.get("verified")),
        ("default_profile", user.get("default_profile")),
        ("default_profile_image", user.get("default_profile_image")),
        ("geo_enabled", user.get("geo_enabled")),
        ("protected", user.get("protected")),
        ("background_tile", user.get("profile_background_tile")),
        ("use_background_image", user.get("profile_use_background_image")),
        ("contributors_enabled", user.get("contributors_enabled")),
        ("is_translator", user.get("is_translator")),
    ):
        features[f"{prefix}_{name}={value}"] = 1.0

    for name, value in (
        ("followers_count", user.get("followers_count")),
        ("friends_count", user.get("friends_count")),
        ("listed_count", user.get("listed_count")),
        ("favourites_count", user.get("favourites_count")),
        ("statuses_count", user.get("statuses_count")),
        ("desc_chars", len(user.get("description") or "")),
        ("name_chars", len(user.get("name") or "")),
        ("screen_name_chars", len(user.get("screen_name") or "")),
    ):
        features[f"{prefix}_{name}_bin={log_bucket(value)}"] = 1.0

    features[f"{prefix}_account_age_years={account_age_bucket(user.get('created_at'), tweet_created)}"] = 1.0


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
        features_by_user[key] = {
            f"group_{name}={value}": 1.0 for name, value in values.items() if value not in (None, "")
        }
    return features_by_user


def meta_features(tweet, activity_features=None):
    user = tweet.get("user") or {}
    entities = tweet.get("entities") or {}
    extended = tweet.get("extended_tweet") or {}
    extended_entities = extended.get("entities") or {}
    media_entities = tweet.get("extended_entities") or {}
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    quoted_entities = quoted.get("entities") or {}
    quoted_extended = quoted.get("extended_tweet") or {}
    quoted_extended_entities = quoted_extended.get("entities") or {}

    features = {}
    for name, value in (
        ("lang", tweet.get("lang")),
        ("source", clean_source(tweet.get("source"))),
        ("reply_user_id", tweet.get("in_reply_to_user_id_str") or tweet.get("in_reply_to_user_id")),
        ("reply_screen_name", (tweet.get("in_reply_to_screen_name") or "").lower()),
        ("is_quote_status", tweet.get("is_quote_status")),
        ("has_quoted_status", isinstance(tweet.get("quoted_status"), dict)),
        ("quoted_status_id", tweet.get("quoted_status_id_str") or quoted.get("id_str")),
        ("quoted_user_id", quoted_user.get("id_str") or quoted_user.get("id")),
        ("quoted_user_screen_name", (quoted_user.get("screen_name") or "").lower()),
        ("quoted_lang", quoted.get("lang")),
        ("quoted_source", clean_source(quoted.get("source"))),
        ("quoted_is_quote_status", quoted.get("is_quote_status")),
        ("possibly_sensitive", tweet.get("possibly_sensitive")),
        ("truncated", tweet.get("truncated")),
        ("reply_target", tweet.get("in_reply_to_status_id") is not None),
        ("reply_user", tweet.get("in_reply_to_user_id") is not None),
        ("reply_screen_name", tweet.get("in_reply_to_screen_name") is not None),
        ("has_place", isinstance(tweet.get("place"), dict)),
        ("has_geo", tweet.get("geo") is not None),
        ("has_coordinates", tweet.get("coordinates") is not None),
        ("favorited", tweet.get("favorited")),
        ("retweeted", tweet.get("retweeted")),
        ("filter_level", tweet.get("filter_level")),
        ("place_country", (tweet.get("place") or {}).get("country_code")),
        ("place_type", (tweet.get("place") or {}).get("place_type")),
        ("quoted_reply_screen_name", (quoted.get("in_reply_to_screen_name") or "").lower()),
        ("quoted_reply_user_id", quoted.get("in_reply_to_user_id_str") or quoted.get("in_reply_to_user_id")),
    ):
        if value not in (None, ""):
            features[f"{name}={value}"] = 1.0

    for name, value in (
        ("media", safe_len(entities.get("media")) + safe_len(media_entities.get("media"))),
        ("text_chars", len(full_text(tweet))),
        ("quoted_text_chars", len(quoted_text(tweet))),
        ("desc_chars", len(user.get("description") or "")),
        ("retweet_count", tweet.get("retweet_count")),
        ("favorite_count", tweet.get("favorite_count")),
        ("quote_count", tweet.get("quote_count")),
        ("reply_count", tweet.get("reply_count")),
        ("quoted_retweet_count", quoted.get("retweet_count")),
        ("quoted_favorite_count", quoted.get("favorite_count")),
        ("quoted_quote_count", quoted.get("quote_count")),
        ("quoted_reply_count", quoted.get("reply_count")),
    ):
        features[f"{name}_bin={log_bucket(value)}"] = 1.0

    add_profile_features(features, "user", user, tweet.get("created_at"))
    add_profile_features(features, "quoted_user", quoted_user, tweet.get("created_at"))
    add_entity_features(features, "tweet", entities)
    add_entity_features(features, "tweet_ext", extended_entities)
    add_entity_features(features, "quoted", quoted_entities)
    add_entity_features(features, "quoted_ext", quoted_extended_entities)
    if activity_features:
        features.update(activity_features)

    return features


def build_features(train_tweets, test_tweets):
    all_tweets = train_tweets + test_tweets
    print("computing per-user activity features", flush=True)
    activity_by_user = compute_user_activity_features(all_tweets)
    texts = []
    descs = []
    meta_texts = []
    metas = []
    for idx, tweet in enumerate(all_tweets, 1):
        text, desc = text_fields(tweet)
        activity_features = activity_by_user.get(user_key(tweet))
        texts.append(text)
        descs.append(desc)
        meta_texts.append(meta_words(tweet, activity_features))
        metas.append(meta_features(tweet, activity_features))
        if idx % 50000 == 0:
            print(f"prepared {idx}/{len(all_tweets)} rows", flush=True)

    n_train = len(train_tweets)
    word_vec = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"(?u)(?:https?://\S+|[@#]?\w\w+|[^\w\s])",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=500000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=550000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    desc_vec = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_features=120000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    meta_word_vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_features=220000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    meta_vec = DictVectorizer(dtype=np.float32)

    print("fitting word tf-idf", flush=True)
    x_word = word_vec.fit_transform(texts)
    print("fitting char tf-idf", flush=True)
    x_char = char_vec.fit_transform(texts)
    print("fitting desc tf-idf", flush=True)
    x_desc = desc_vec.fit_transform(descs)
    print("fitting meta-word tf-idf", flush=True)
    x_meta_word = meta_word_vec.fit_transform(meta_texts)
    print("fitting meta dict", flush=True)
    x_meta = meta_vec.fit_transform(metas)

    x_all = sparse.hstack(
        [
            x_word * 1.0,
            x_char * 0.75,
            x_desc * 0.6,
            x_meta_word * 0.45,
            x_meta * 0.9,
        ],
        format="csr",
        dtype=np.float32,
    )
    x_all = normalize(x_all, norm="l2", copy=False)
    print(f"feature matrix: {x_all.shape}, nnz={x_all.nnz}", flush=True)
    return x_all[:n_train], x_all[n_train:]
