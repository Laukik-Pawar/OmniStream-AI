
import logging
import unicodedata

from collections import Counter
from itertools import combinations

import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from app.services.recommendation_engine import (
    _embed_texts
)


logger = logging.getLogger(__name__)


LEXICAL_REDUNDANCY_THRESHOLD = 0.75
SEMANTIC_REDUNDANCY_THRESHOLD = 0.88
DEFAULT_QUERY_BUDGET = 5


# ==========================================
# 1. Utility functions
# ==========================================

def safe_number(value):

    try:

        number = float(value)

        if np.isfinite(number):
            return number

    except (TypeError, ValueError):
        pass

    return None


def normalize_text(value):

    return " ".join(
        unicodedata.normalize(
            "NFKC",
            str(value or "")
        ).casefold().split()
    )


def profile_identity(profile):

    titles = tuple(
        sorted(
            normalize_text(title)
            for title in profile.get("titles", [])
            if normalize_text(title)
        )
    )

    return (
        normalize_text(profile.get("topic")),
        titles
    )


def query_profile_identity(query):

    return profile_identity({
        "topic": query.get("topic"),
        "titles": query.get(
            "original_titles", []
        )
    })


def tokenize(text):

    normalized = normalize_text(text)

    cleaned = "".join(

        character

        if (
            character.isalnum()
            or unicodedata.category(
                character
            ).startswith("M")
            or character == "-"
        )

        else " "

        for character in normalized
    )

    return set(cleaned.split())


# ==========================================
# 2. Weighted interest coverage
# ==========================================

def evaluate_query_coverage(
    queries,
    interest_profiles
):

    profile_weights = {}

    for profile in interest_profiles:

        weight = safe_number(
            profile.get("preference_score")
        )

        if weight is None or weight <= 0:
            continue

        identity = profile_identity(profile)

        profile_weights[identity] = (
            profile_weights.get(identity, 0.0)
            + weight
        )

    represented_profiles = {
        query_profile_identity(query)
        for query in queries
    }

    covered_profiles = (
        represented_profiles
        & set(profile_weights)
    )

    total_weight = sum(
        profile_weights.values()
    )

    covered_weight = sum(
        profile_weights[identity]
        for identity in covered_profiles
    )

    uncovered_profiles = (
        set(profile_weights)
        - covered_profiles
    )

    return {

        "total_active_interests": len(
            profile_weights
        ),

        "covered_interests": len(
            covered_profiles
        ),

        "weighted_interest_coverage": (
            round(
                covered_weight / total_weight,
                4
            )
            if total_weight > 0 else None
        ),

        "unweighted_interest_coverage": (
            round(
                len(covered_profiles)
                / len(profile_weights),
                4
            )
            if profile_weights else None
        ),

        "uncovered_interests": sorted(
            identity[0]
            for identity in uncovered_profiles
        ),

        "unmatched_query_count": sum(
            query_profile_identity(query)
            not in profile_weights
            for query in queries
        )
    }


# ==========================================
# 3. Query quality and relevance
# ==========================================

def evaluate_query_quality(queries):

    quality_scores = []
    semantic_scores = []
    word_counts = []

    for query in queries:

        quality = safe_number(
            query.get("query_quality")
        )

        semantic = safe_number(
            query.get("semantic_score")
        )

        if quality is not None:
            quality_scores.append(quality)

        if semantic is not None:
            semantic_scores.append(semantic)

        word_counts.append(
            len(
                normalize_text(
                    query.get("query")
                ).split()
            )
        )

    return {

        "mean_query_quality": (
            round(
                float(np.mean(quality_scores)),
                4
            )
            if quality_scores else None
        ),

        "minimum_query_quality": (
            round(min(quality_scores), 4)
            if quality_scores else None
        ),

        "mean_semantic_relevance": (
            round(
                float(np.mean(semantic_scores)),
                4
            )
            if semantic_scores else None
        ),

        "minimum_semantic_relevance": (
            round(min(semantic_scores), 4)
            if semantic_scores else None
        ),

        "average_query_length": (
            round(
                float(np.mean(word_counts)),
                2
            )
            if word_counts else None
        ),

        "quality_evaluated_count": len(
            quality_scores
        ),

        "semantic_evaluated_count": len(
            semantic_scores
        ),

        "missing_semantic_score_count": (
            len(queries) - len(semantic_scores)
        )
    }


# ==========================================
# 4. Lexical redundancy evaluation
# ==========================================

def evaluate_lexical_redundancy(queries):

    texts = [
        normalize_text(query.get("query"))
        for query in queries
    ]

    token_sets = [
        tokenize(text)
        for text in texts
    ]

    similarities = []
    redundant_pairs = []

    for first, second in combinations(
        range(len(texts)), 2
    ):

        union = (
            token_sets[first]
            | token_sets[second]
        )

        if not union:
            continue

        similarity = (

            len(
                token_sets[first]
                & token_sets[second]
            )

            / len(union)
        )

        similarities.append(similarity)

        if (
            similarity
            >= LEXICAL_REDUNDANCY_THRESHOLD
        ):

            redundant_pairs.append({
                "first_query": texts[first],
                "second_query": texts[second],
                "similarity": round(
                    similarity, 4
                )
            })

    return {

        "mean_lexical_similarity": (
            round(
                float(np.mean(similarities)),
                4
            )
            if similarities else None
        ),

        "lexical_redundant_pair_count": len(
            redundant_pairs
        ),

        "lexical_redundancy_rate": (
            round(
                len(redundant_pairs)
                / len(similarities),
                4
            )
            if similarities else None
        ),

        "evaluated_pairs": len(similarities),

        "redundant_pairs": redundant_pairs
    }


# ==========================================
# 5. Semantic redundancy evaluation
# ==========================================

def evaluate_semantic_redundancy(queries):

    texts = [
        str(query.get("query") or "").strip()
        for query in queries
        if str(query.get("query") or "").strip()
    ]

    if len(texts) < 2:

        return {
            "status": "insufficient_queries",
            "mean_semantic_similarity": None,
            "semantic_redundancy_rate": None,
            "evaluated_pairs": 0
        }

    try:

        embeddings = np.asarray(
            _embed_texts(texts),
            dtype=float
        )

        if (
            embeddings.ndim != 2
            or len(embeddings) != len(texts)
            or not np.isfinite(embeddings).all()
            or np.any(
                np.linalg.norm(
                    embeddings,
                    axis=1
                ) == 0
            )
        ):

            raise ValueError(
                "Invalid query embeddings"
            )

        similarities = cosine_similarity(
            embeddings
        )

        pair_scores = []
        redundant_pairs = []

        for first, second in combinations(
            range(len(texts)), 2
        ):

            similarity = float(
                np.clip(
                    similarities[first, second],
                    -1.0,
                    1.0
                )
            )

            pair_scores.append(similarity)

            if (
                similarity
                >= SEMANTIC_REDUNDANCY_THRESHOLD
            ):

                redundant_pairs.append({
                    "first_query": texts[first],
                    "second_query": texts[second],
                    "similarity": round(
                        similarity, 4
                    )
                })

        return {

            "status": "success",

            "mean_semantic_similarity": round(
                float(np.mean(pair_scores)),
                4
            ),

            "semantic_redundant_pair_count": len(
                redundant_pairs
            ),

            "semantic_redundancy_rate": round(
                len(redundant_pairs)
                / len(pair_scores),
                4
            ),

            "evaluated_pairs": len(pair_scores),

            "redundant_pairs": redundant_pairs
        }

    except Exception:

        logger.exception(
            "Semantic query evaluation failed."
        )

        return {

            "status": "error",

            "mean_semantic_similarity": None,

            "semantic_redundancy_rate": None,

            "evaluated_pairs": 0
        }


# ==========================================
# 6. Platform coverage
# ==========================================

def evaluate_platform_coverage(
    queries,
    interest_profiles
):

    available_platforms = set()

    for profile in interest_profiles:

        weight = safe_number(
            profile.get("preference_score")
        )

        if weight is None or weight <= 0:
            continue

        for source in profile.get("sources", []):

            platform = normalize_text(source)

            if platform and platform != "unknown":
                available_platforms.add(platform)

    selected_platforms = Counter()

    for query in queries:

        platform = normalize_text(
            query.get("source")
        )

        if platform and platform != "unknown":

            selected_platforms[platform] += 1

    represented_platforms = (

        set(selected_platforms)

        & available_platforms
    )

    return {

        "available_platforms": sorted(
            available_platforms
        ),

        "represented_platforms": sorted(
            represented_platforms
        ),

        "platform_distribution": dict(
            selected_platforms
        ),

        "platform_coverage": (
            round(
                len(represented_platforms)
                / len(available_platforms),
                4
            )
            if available_platforms else None
        ),

        "unrepresented_platforms": sorted(
            available_platforms
            - represented_platforms
        )
    }


# ==========================================
# 7. Query budget utilization
# ==========================================

def evaluate_query_budget(
    queries,
    max_queries=DEFAULT_QUERY_BUDGET
):

    max_queries = int(max_queries)

    if max_queries < 1:

        raise ValueError(
            "Query budget must be positive"
        )

    query_count = len(queries)

    unique_queries = {

        normalize_text(query.get("query"))

        for query in queries

        if normalize_text(query.get("query"))
    }

    return {

        "maximum_queries": max_queries,

        "generated_queries": query_count,

        "unique_queries": len(unique_queries),

        "budget_utilization": round(
            query_count / max_queries,
            4
        ),

        "remaining_query_budget": max(
            0,
            max_queries - query_count
        ),

        "budget_exceeded": (
            query_count > max_queries
        ),

        "empty_query_count": sum(
            not normalize_text(query.get("query"))
            for query in queries
        )
    }


# ==========================================
# 8. Complete query evaluation
# ==========================================

def evaluate_queries(
    queries,
    interest_profiles,
    max_queries=DEFAULT_QUERY_BUDGET,
    execution_seconds=None,
    evaluate_semantic=True
):

    return {

        "status": (
            "success"
            if queries else "empty_queries"
        ),

        "query_count": len(queries),

        "coverage": evaluate_query_coverage(
            queries,
            interest_profiles
        ),

        "quality": evaluate_query_quality(
            queries
        ),

        "lexical_redundancy": (
            evaluate_lexical_redundancy(
                queries
            )
        ),

        "semantic_redundancy": (

            evaluate_semantic_redundancy(
                queries
            )

            if evaluate_semantic

            else {
                "status": "disabled",
                "semantic_redundancy_rate": None,
                "evaluated_pairs": 0
            }
        ),

        "platform_coverage": (
            evaluate_platform_coverage(
                queries,
                interest_profiles
            )
        ),

        "budget": evaluate_query_budget(
            queries,
            max_queries
        ),

        "execution_seconds": safe_number(
            execution_seconds
        )
    }
