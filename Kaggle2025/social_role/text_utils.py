import math
import re


BANNER_RE = re.compile(r"/profile_banners/([^/]+)/")


def full_text(tweet):
    extended = tweet.get("extended_tweet")
    if isinstance(extended, dict) and extended.get("full_text"):
        return extended["full_text"]
    return tweet.get("text") or ""


def quoted_text(tweet):
    quoted = tweet.get("quoted_status")
    if not isinstance(quoted, dict):
        return ""
    extended = quoted.get("extended_tweet")
    if isinstance(extended, dict) and extended.get("full_text"):
        return extended["full_text"]
    return quoted.get("text") or ""


def banner_id(user):
    value = user.get("profile_banner_url") or ""
    match = BANNER_RE.search(value)
    return match.group(1) if match else None


def profile_key(user):
    bid = banner_id(user)
    if bid:
        return "banner:" + bid
    return "|".join(
        [
            "fallback",
            str(user.get("created_at")),
            str(user.get("profile_image_url_https") or user.get("profile_image_url")),
            str(user.get("description")),
            str(user.get("url")),
            str(user.get("location")),
        ]
    )


def user_key(tweet):
    return profile_key(tweet.get("user") or {})


def safe_len(value):
    return len(value) if isinstance(value, list) else 0


def clean_source(value):
    return re.sub(r"<[^>]+>", " ", value or "").strip().lower()


def log_bucket(value):
    if isinstance(value, bool) or value is None:
        return "missing"
    try:
        x = max(0.0, float(value))
    except (TypeError, ValueError):
        return "missing"
    return str(int(math.log1p(x) * 2.0))


def ratio_bucket(numerator, denominator):
    if not denominator:
        return "missing"
    ratio = max(0.0, min(1.0, float(numerator) / float(denominator)))
    return str(int(round(ratio * 10.0)))


def account_age_bucket(user_created, tweet_created):
    try:
        user_year = int(str(user_created)[-4:])
        tweet_year = int(str(tweet_created)[-4:])
        return str(max(0, tweet_year - user_year))
    except (TypeError, ValueError):
        return "missing"


def text_fields(tweet):
    user = tweet.get("user") or {}
    quoted = tweet.get("quoted_status") or {}
    quoted_user = quoted.get("user") or {}
    source = clean_source(tweet.get("source"))
    quoted_source = clean_source(quoted.get("source"))
    text = " ".join(
        [
            full_text(tweet),
            quoted_text(tweet),
            user.get("description") or "",
            user.get("location") or "",
            quoted_user.get("description") or "",
            quoted_user.get("location") or "",
            quoted_user.get("name") or "",
            quoted_user.get("screen_name") or "",
            source,
            quoted_source,
        ]
    )
    desc = " ".join(
        [
            user.get("description") or "",
            user.get("location") or "",
            quoted_user.get("description") or "",
            quoted_user.get("location") or "",
        ]
    )
    return text, desc


def meta_word_token(name, value):
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", str(value).lower()).strip("_")
    return f"meta_{name}_{cleaned[:50] or 'missing'}"


def tweet_has_url(tweet):
    entities = tweet.get("entities") or {}
    extended = tweet.get("extended_tweet") or {}
    extended_entities = extended.get("entities") or {}
    return bool(entities.get("urls") or extended_entities.get("urls"))


def tweet_has_hashtag(tweet):
    entities = tweet.get("entities") or {}
    extended = tweet.get("extended_tweet") or {}
    extended_entities = extended.get("entities") or {}
    return bool(entities.get("hashtags") or extended_entities.get("hashtags"))


def tweet_has_media(tweet):
    entities = tweet.get("entities") or {}
    media_entities = tweet.get("extended_entities") or {}
    return bool(entities.get("media") or media_entities.get("media"))
