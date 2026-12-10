import re
import logging
import unicodedata

import numpy as np

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from app.services.recommendation_engine import _embed_texts
from app.services.interest_extractor import (
    clean_interest_text,
    phrase_analyzer
)


logger = logging.getLogger(__name__)


NOISE_WORDS = {
    "peak", "guys", "finally", "just",
    "hope", "think", "ready", "incoming",
    "feature", "available", "day",
    "really", "damn", "thing", "things",
    "ama", "passed", "passing", "viral",
    "trending", "shorts", "genuine",
    "doubt", "read", "body", "does",
    "mean", "later", "reason", "actual",
    "properly", "w", "s", "m", "t",
    "try", "trash", "interesting",
    "subscribe", "follow", "comment"
}

STOPWORDS = set(ENGLISH_STOP_WORDS) | NOISE_WORDS


INTENT_RULES = [
    (
        {"certification", "certified", "exam",
         "architect", "cloudops"},
        "study guide"
    ),
    (
        {"recipe", "recipes", "homemade",
         "cooking", "sandwich", "masala"},
        "recipes"
    ),
    (
        {"game", "gaming", "gameplay",
         "console", "ps5", "xbox"},
        "gameplay updates"
    ),
    (
        {"song", "songs", "music", "lyrics",
         "lyrical", "soundtrack"},
        "music recommendations"
    ),
    (
        {"pronunciation", "language",
         "grammar", "iast", "transliteration",
         "transliterations"},
        "tutorials"
    ),
    (
        {"motorcycle", "bike", "car",
         "vehicle", "scooter"},
        "reviews"
    ),
    (
        {"food", "restaurant", "restaurants",
         "thali", "eating"},
        "food recommendations"
    ),
    (
        {"workout", "fitness", "cardio",
         "weightloss", "fatloss"},
        "guides"
    ),
    (
        {"fashion", "styling", "fashiontips",
         "ootd"},
        "style inspiration"
    ),
    (
        {"movie", "film", "cinema", "box office"},
        "updates"
    ),
    (
        {"park", "coaster", "theme park"},
        "visitor guide"
    )
]


def clean_phrase(phrase):

    phrase = str(phrase or "").lower()

    phrase = re.sub(
        r"https?://\S+",
        " ",
        phrase
    )

    phrase = "".join(
        ch if ch.isalnum() or ch.isspace() or ch == "-"
        or unicodedata.category(ch).startswith("M") else " "
        for ch in unicodedata.normalize("NFC", phrase)
    )

    words = [
        word for word in phrase.split()
        if word not in STOPWORDS
        and len(word) > 1
    ]

    return " ".join(words).strip()


def get_tokens(text):

    return set(
        re.findall(
            r"(?u)\b[\w-]+\b",
            str(text).lower()
        )
    )


def group_key(titles):

    return tuple(
        sorted(str(title or "") for title in titles)
    )


def valid_subject(subject):

    words = subject.split()

    if len(words) < 2 or len(words) > 8:
        return False

    if all(word.isnumeric() for word in words):
        return False

    if len(set(words)) < 2:
        return False

    return True


def select_intent(subject, context):

    subject_tokens = get_tokens(subject)
    context_tokens = get_tokens(context)

    best_score = 0
    best_intent = ""

    for triggers, intent in INTENT_RULES:

        score = (
            3 * len(subject_tokens & triggers)
            + len(context_tokens & triggers)
        )

        if score > best_score:

            best_score = score
            best_intent = intent

    # Avoid meaningless generic suffixes.
    return best_intent


def build_candidates(profile, interactions):
    """
    Generate coherent candidate subjects from
    individual source interactions.
    """

    candidates = []
    seen = set()

    def add_candidate(phrase, context, source, origin):

        subject = clean_phrase(phrase)

        if not valid_subject(subject):
            return

        key = (subject, context)

        if key in seen:
            return

        seen.add(key)

        candidates.append({
            "subject": subject,
            "context": context,
            "source": source,
            "origin": origin
        })

    for item in interactions:

        title = clean_interest_text(
            item.get("title")
        )

        content = clean_interest_text(
            item.get("content")
        )[:400]

        subreddit = clean_interest_text(
            item.get("subreddit")
        )

        genre = clean_interest_text(
            item.get("native_genre")
        )

        source = item.get("source") or "unknown"

        context = " ".join(
            part for part in [
                title,
                content,
                subreddit,
                genre
            ]
            if part
        )

        if not context:
            continue

        title_tokens = get_tokens(title)

        # Use extracted phrases only when they
        # are supported by this individual title.
        for phrase in profile.get("interests", []):

            phrase_tokens = get_tokens(phrase)

            if (
                phrase_tokens
                and phrase_tokens.issubset(title_tokens)
            ):
                add_candidate(
                    phrase,
                    context,
                    source,
                    "interest"
                )

        # Generate phrases independently from
        # each title.
        title_phrases = sorted(
            set(phrase_analyzer(title)),
            key=lambda phrase: (
                len(phrase.split()),
                len(phrase),
                phrase
            ),
            reverse=True
        )

        for phrase in title_phrases[:15]:

            add_candidate(
                phrase,
                context,
                source,
                "title"
            )

        # Recover context when titles are vague.
        content_phrases = sorted(
            set(phrase_analyzer(content)),
            key=lambda phrase: (
                len(phrase.split()),
                len(phrase),
                phrase
            ),
            reverse=True
        )

        for phrase in content_phrases[:20]:

            add_candidate(
                phrase,
                context,
                source,
                "description"
            )

    return candidates


def rank_candidates(candidates):
    """
    Rank subjects using semantic relevance
    to their individual source contexts.
    """

    if not candidates:
        return []

    contexts = list(dict.fromkeys(
        item["context"]
        for item in candidates
    ))

    subjects = list(dict.fromkeys(
        item["subject"]
        for item in candidates
    ))

    context_index = {
        text: index
        for index, text in enumerate(contexts)
    }

    subject_index = {
        text: index
        for index, text in enumerate(subjects)
    }

    try:
        texts = contexts + subjects
        embeddings = np.concatenate([
            np.asarray(_embed_texts(texts[i:i + 64]), dtype=float)
            for i in range(0, len(texts), 64)
        ], axis=0)
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.isfinite(embeddings).all() or np.any(norms == 0):
            raise ValueError("Invalid embeddings")
        embeddings /= norms[:, None]
        for item in candidates:
            semantic = float(np.clip(np.dot(
                embeddings[len(contexts) + subject_index[item["subject"]]],
                embeddings[context_index[item["context"]]]
            ), 0, 1))
            item["semantic_score"] = semantic
    except Exception:
        logger.exception("Query candidate semantic scoring failed")
        for item in candidates:
            item["semantic_score"] = None

    for item in candidates:
        words = item["subject"].split()
        specificity = min(len(set(words)) / 4, 1.0)
        support = len(get_tokens(item["subject"]) & get_tokens(item["context"])) / max(1, len(get_tokens(item["subject"])))
        origin = {"interest": 1.0, "title": 0.8, "description": 0.3}.get(item["origin"], 0.0)
        semantic = item["semantic_score"]
        item["score"] = (0.70 * semantic + 0.15 * specificity + 0.10 * support + 0.05 * origin) if semantic is not None else (0.45 * specificity + 0.40 * support + 0.15 * origin)

    return sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True
    )


def is_similar_query(query, existing_queries):

    words = get_tokens(query)

    for existing in existing_queries:

        existing_words = get_tokens(existing)

        union = words | existing_words

        if not union:
            continue

        similarity = (
            len(words & existing_words)
            / len(union)
        )

        if similarity >= 0.75:
            return True

    return False


def generate_queries(
    interest_profiles,
    topic_groups,
    max_queries=5
):
    """
    Generate coherent discovery queries with
    preference ranking and platform diversity.
    """

    if max_queries <= 0:
        return []

    groups = {}

    for group in topic_groups:

        key = group_key([
            item.get("title", "")
            for item in group["interactions"]
        ])

        groups[key] = group["interactions"]

    ranked_profiles = sorted(
        interest_profiles,
        key=lambda profile: (
            profile.get("preference_score", 0),
            profile.get("count", 0)
        ),
        reverse=True
    )

    query_pool = []
    all_candidates = []
    profiles = {}
    for group_id, profile in enumerate(ranked_profiles):
        weight = float(profile.get("preference_score", 0))
        if not np.isfinite(weight) or weight <= 0:
            continue
        profiles[group_id] = profile
        interactions = groups.get(group_key(profile.get("titles", [])), [])
        for candidate in build_candidates(profile, interactions):
            candidate["group_id"] = group_id
            all_candidates.append(candidate)

    ranked = rank_candidates(all_candidates)
    counts = {}
    seen = set()
    for candidate in ranked:
        group_id = candidate["group_id"]
        semantic = candidate["semantic_score"]
        if semantic is not None and semantic < 0.35:
            continue
        if counts.get(group_id, 0) >= 8:
            continue
        profile = profiles[group_id]
        subject = candidate["subject"]
        # Only append English intent when the subject itself supports it.
        intent = select_intent(subject, subject) if subject.isascii() else ""
        query = subject
        if intent and not get_tokens(intent).issubset(get_tokens(subject)):
            query = f"{subject} {intent}"
        key = (group_id, query, candidate["source"])
        if key in seen:
            continue
        seen.add(key)
        counts[group_id] = counts.get(group_id, 0) + 1
        query_pool.append({
            "query": query, "keywords": subject.split(),
            "topic": profile.get("topic", ""),
            "interests": profile.get("interests", []),
            "sources": profile.get("sources", []),
            "source": candidate["source"],
            "preference_score": float(profile["preference_score"]),
            "query_quality": round(candidate["score"], 4),
            "semantic_score": round(semantic, 4) if semantic is not None else None,
            "origin": candidate["origin"], "intent": intent,
            "original_titles": profile.get("titles", []), "group_id": group_id
        })

    if not query_pool:
        return []

    vectors = None
    try:
        texts = [item["query"] for item in query_pool]
        vectors = np.concatenate([
            np.asarray(_embed_texts(texts[i:i + 64]), dtype=float)
            for i in range(0, len(texts), 64)
        ], axis=0)
        if not np.isfinite(vectors).all():
            raise ValueError("Invalid query embeddings")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Zero query embedding")
        vectors /= norms[:, None]
    except Exception:
        logger.exception("Query redundancy embeddings unavailable")
        vectors = None

    selected = []
    selected_indices = []
    selected_groups = set()
    selected_sources = set()
    max_weight = max(item["preference_score"] for item in query_pool)
    while len(selected) < max_queries:
        best = None
        best_score = -1.0
        for i, item in enumerate(query_pool):
            if item["group_id"] in selected_groups:
                continue
            if is_similar_query(item["query"], [q["query"] for q in selected]):
                continue
            if vectors is not None and any(float(vectors[i] @ vectors[j]) >= 0.88 for j in selected_indices):
                continue
            source_bonus = float(item["source"] in {"reddit", "youtube"} and item["source"] not in selected_sources)
            score = (0.80 * item["preference_score"] / max_weight
                     + 0.15 * item["query_quality"] + 0.05 * source_bonus)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        item = query_pool[best]
        selected.append(item)
        selected_indices.append(best)
        selected_groups.add(item["group_id"])
        selected_sources.add(item["source"])
    return selected
