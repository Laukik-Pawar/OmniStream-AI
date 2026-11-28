
import re
import math

from collections import Counter
from datetime import datetime, timezone


LANGUAGE_MATCH_BONUS = 0.05


LANGUAGE_ALIASES = {
    "marathi": ("marathi", "मराठी"),
    "hindi": ("hindi", "हिंदी", "हिन्दी"),
    "telugu": ("telugu", "తెలుగు"),
    "tamil": ("tamil", "தமிழ்"),
    "kannada": ("kannada", "ಕನ್ನಡ"),
    "malayalam": ("malayalam", "മലയാളം"),
    "bengali": ("bengali", "bangla", "বাংলা"),
    "gujarati": ("gujarati", "ગુજરાતી"),
    "punjabi": ("punjabi", "ਪੰਜਾਬੀ"),
    "english": ("english",),
    "spanish": ("spanish", "español"),
    "french": ("french", "français"),
    "german": ("german", "deutsch"),
    "japanese": ("japanese", "日本語"),
    "korean": ("korean", "한국어"),
    "portuguese": ("portuguese", "português")
}


MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12
}


DATE_PATTERN = re.compile(
    r"^\s*"
    r"(?:(?:published|updated)\s*:?\s*)?"
    r"([A-Za-z]{3,9})\s+"
    r"(\d{1,2}),?\s+"
    r"(\d{4})\b",
    re.IGNORECASE
)


def extract_publication_date(item, now):
    """
    Extract a probable content date from available metadata.

    Search snippet dates are treated as proxies,
    not verified publication timestamps.
    """

    for field in ("published_at", "publication_date"):

        value = item.get(field)

        if not value:
            continue

        try:

            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

            if parsed.tzinfo is None:
                parsed = parsed.replace(
                    tzinfo=timezone.utc
                )

            parsed = parsed.astimezone(timezone.utc)

            if parsed.date() <= now.date():
                return parsed, field

        except (ValueError, TypeError):
            continue

    snippet = str(item.get("snippet") or "")

    match = DATE_PATTERN.match(snippet)

    if not match:
        return None, "unknown"

    month_name, day, year = match.groups()

    month = MONTHS.get(
        month_name[:3].lower()
    )

    if not month:
        return None, "unknown"

    try:

        parsed = datetime(
            int(year),
            month,
            int(day),
            tzinfo=timezone.utc
        )

        if parsed.date() > now.date():
            return None, "unknown"

        return parsed, "search_snippet_proxy"

    except ValueError:
        return None, "unknown"


def contains_phrase(text, phrase):
    """Match a complete word or phrase."""

    return bool(
        re.search(
            r"(?<!\w)"
            + re.escape(phrase)
            + r"(?!\w)",
            text,
            flags=re.IGNORECASE
        )
    )


def get_freshness_profile(query):
    """Determine how strongly the query requires fresh content."""

    query = str(query or "").casefold()

    urgent_terms = (
        "latest",
        "breaking",
        "news",
        "today",
        "this week",
        "current updates",
        "recent developments"
    )

    evergreen_terms = (
        "recipe",
        "recipes",
        "history",
        "historical",
        "transliteration",
        "transliterations",
        "grammar",
        "mathematics",
        "mythology"
    )

    time_sensitive_terms = (
        "certification",
        "certified",
        "exam guide",
        "study guide",
        "software",
        "technology",
        "review",
        "reviews",
        "pricing",
        "price",
        "release",
        "updates"
    )

    if any(
        contains_phrase(query, term)
        for term in urgent_terms
    ):
        return "high", 0.15, 30

    if any(
        contains_phrase(query, term)
        for term in evergreen_terms
    ):
        return "evergreen", 0.0, None

    if any(
        contains_phrase(query, term)
        for term in time_sensitive_terms
    ):
        return "medium", 0.10, 365

    return "general", 0.04, 730


def calculate_freshness(published_at, now, half_life):
    """Calculate freshness using exponential time decay."""

    if published_at is None or half_life is None:
        return 0.5, None

    age_days = max(
        0,
        (now.date() - published_at.date()).days
    )

    freshness = math.exp(
        -math.log(2) * age_days / half_life
    )

    return freshness, age_days


def find_language_mentions(text):
    """Identify explicit language names in text."""

    text = str(text or "").casefold()

    languages = set()

    for language, aliases in LANGUAGE_ALIASES.items():

        if any(
            contains_phrase(text, alias)
            for alias in aliases
        ):
            languages.add(language)

    return languages


def get_requested_language(query):
    """
    Infer an explicit language preference from the query.

    Multiple language mentions are treated as ambiguous.
    """

    languages = find_language_mentions(query)

    if len(languages) == 1:
        return next(iter(languages))

    return None


def get_candidate_languages(item):
    """
    Identify probable content-language signals.

    Use explicit review-language statements and
    language hashtags rather than script detection.
    """

    title = str(item.get("title") or "").casefold()
    snippet = str(item.get("snippet") or "").casefold()

    languages = set()

    for language, aliases in LANGUAGE_ALIASES.items():

        for alias in aliases:

            patterns = (
                rf"\bin\s+{re.escape(alias)}(?!\w)",
                rf"(?<!\w){re.escape(alias)}\s+review\b",
                rf"(?<!\w){re.escape(alias)}\s+version\b",
                rf"(?<!\w){re.escape(alias)}\s+language\b",
                rf"#{re.escape(alias)}(?!\w)"
            )

            if any(
                re.search(pattern, title)
                for pattern in patterns
            ):
                languages.add(language)

            # More conservative snippet matching.
            if re.search(
                rf"\b(?:reviewing|review|video|explained)"
                rf".{{0,80}}\bin\s+"
                rf"{re.escape(alias)}(?!\w)",
                snippet
            ):
                languages.add(language)

    return languages


def apply_context_ranking(candidates, now=None):
    """
    Adjust personalized relevance using freshness
    and explicit language preferences.

    Run after duplicate filtering and before MMR.
    """

    now = now or datetime.now(timezone.utc)

    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    candidates = [
        dict(item)
        for item in (candidates or [])
    ]

    ranked = []
    rejected = []

    freshness_counts = Counter()
    language_counts = Counter()
    date_source_counts = Counter()

    for item in candidates:

        query = str(
            item.get("matched_query") or ""
        )

        original_score = item.get("final_score")

        # Do not fabricate a semantic ranking score.
        if original_score is None:

            rejected.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "reason": "missing_ranking_score"
            })

            continue

        # 1. Determine freshness requirements.

        freshness_type, weight, half_life = (
            get_freshness_profile(query)
        )

        freshness_counts[freshness_type] += 1

        # 2. Extract probable publication date.

        published_at, date_source = (
            extract_publication_date(item, now)
        )

        date_source_counts[date_source] += 1

        freshness_score, age_days = (
            calculate_freshness(
                published_at,
                now,
                half_life
            )
        )

        freshness_adjustment = (
            weight * (freshness_score - 0.5)
        )

        # 3. Evaluate explicit language preferences.

        requested_language = (
            get_requested_language(query)
        )

        candidate_languages = (
            get_candidate_languages(item)
        )

        language_adjustment = 0.0

        if requested_language is None:

            language_status = "not_requested"

        elif requested_language in candidate_languages:

            language_status = "matched"

            language_adjustment = (
                LANGUAGE_MATCH_BONUS
            )

        elif len(candidate_languages) == 1:

            language_counts["mismatch"] += 1

            rejected.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "matched_query": query,
                "requested_language": requested_language,
                "candidate_languages": sorted(
                    candidate_languages
                ),
                "original_final_score": original_score,
                "reason": "explicit_language_mismatch"
            })

            continue

        else:

            language_status = "unknown_or_ambiguous"

        language_counts[language_status] += 1

        # 4. Calculate context-adjusted relevance.

        adjusted_score = (
            float(original_score)
            + freshness_adjustment
            + language_adjustment
        )

        adjusted_score = max(
            0.0,
            min(1.0, adjusted_score)
        )

        # 5. Preserve original ranking information.

        item["original_final_score"] = original_score

        item["pre_context_rank"] = item.get(
            "personalized_rank"
        )

        item["publication_date"] = (
            published_at.date().isoformat()
            if published_at else None
        )

        item["publication_date_source"] = date_source

        item["content_age_days"] = age_days

        item["freshness_type"] = freshness_type

        item["freshness_score"] = round(
            freshness_score, 4
        )

        item["freshness_weight"] = weight

        item["freshness_adjustment"] = round(
            freshness_adjustment, 4
        )

        item["requested_language"] = requested_language

        item["candidate_languages"] = sorted(
            candidate_languages
        )

        item["language_status"] = language_status

        item["language_adjustment"] = round(
            language_adjustment, 4
        )

        item["context_adjusted_score"] = round(
            adjusted_score, 4
        )

        # MMR will use the adjusted relevance score.

        item["final_score"] = round(
            adjusted_score, 4
        )

        ranked.append(item)

    # 6. Sort before diversity selection.

    ranked.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )

    for rank, item in enumerate(ranked, start=1):
        item["personalized_rank"] = rank

    # 7. Generate evaluation statistics.

    summary = {
        "status": (
            "completed"
            if ranked else "no_eligible_candidates"
        ),

        "method": "adaptive_freshness_language",

        "input_candidates": len(candidates),

        "output_candidates": len(ranked),

        "total_removed": len(rejected),

        "removed_language_mismatch": sum(
            item["reason"] == "explicit_language_mismatch"
            for item in rejected
        ),

        "removed_missing_scores": sum(
            item["reason"] == "missing_ranking_score"
            for item in rejected
        ),

        "freshness_distribution": dict(
            freshness_counts
        ),

        "language_distribution": dict(
            language_counts
        ),

        "date_source_distribution": dict(
            date_source_counts
        ),

        "freshness_boosted": sum(
            item["freshness_adjustment"] > 0
            for item in ranked
        ),

        "freshness_penalized": sum(
            item["freshness_adjustment"] < 0
            for item in ranked
        ),

        "language_boosted": sum(
            item["language_adjustment"] > 0
            for item in ranked
        )
    }

    return {
        "candidates": ranked,
        "summary": summary,
        "rejected_candidates": rejected
    }
