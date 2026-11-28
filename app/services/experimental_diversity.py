
import logging
import numpy as np

from collections import Counter
from urllib.parse import urlsplit

from app.services.recommendation_engine import (
    _embed_texts,
    clean_text
)


logger = logging.getLogger(__name__)


# Experimental ranking parameters.
RELEVANCE_WEIGHT = 0.75
SIMILARITY_WEIGHT = 0.25

MIN_SEMANTIC_SCORE = 0.40

TOPIC_PENALTY = 0.06
SOURCE_PENALTY = 0.015

MAX_TOPIC_PENALTY = 0.24
MAX_SOURCE_PENALTY = 0.09


def get_topic_key(item):
    """Identify the interest group of a recommendation."""

    group_id = item.get("group_id")

    if group_id is not None:
        return str(group_id)

    return str(
        item.get("topic")
        or item.get("matched_query")
        or "unknown"
    ).strip().lower()


def get_source_key(item):
    """Normalize publisher identities."""

    try:
        host = urlsplit(
            item.get("url") or ""
        ).hostname or ""

    except ValueError:
        host = ""

    host = (
        host
        or item.get("source_domain")
        or "unknown"
    ).lower()

    if host.startswith("www."):
        host = host[4:]

    # Treat platform subdomains as one publisher.
    for platform in (
        "reddit.com",
        "youtube.com",
        "amazon.com",
        "github.com",
        "wikipedia.org"
    ):
        if (
            host == platform
            or host.endswith("." + platform)
        ):
            return platform

    if host == "youtu.be":
        return "youtube.com"

    return host


def get_distribution(candidates, key_function):
    """Calculate recommendation distribution."""

    return dict(
        Counter(
            key_function(item)
            for item in candidates
        )
    )


def diversify_candidates(candidates, top_k=20):
    """
    Apply modified Maximal Marginal Relevance.

    Balances:
    - Personalized relevance
    - Semantic novelty
    - Topic diversity
    - Publisher diversity
    """

    candidates = [
        dict(item)
        for item in (candidates or [])
    ]

    top_k = max(1, int(top_k))

    # Preserve the original personalized ranking.
    candidates.sort(
        key=lambda item: float(
            item.get("final_score") or 0
        ),
        reverse=True
    )

    original_top = candidates[:10]

    summary = {
        "input_candidates": len(candidates),
        "requested_top_k": top_k,
        "minimum_semantic_score": MIN_SEMANTIC_SCORE,
        "removed_low_relevance": 0,
        "topic_distribution_before": get_distribution(
            original_top,
            get_topic_key
        ),
        "source_distribution_before": get_distribution(
            original_top,
            get_source_key
        )
    }

    # 1. Remove low-relevance candidates.
    eligible = []
    rejected = []

    for item in candidates:

        semantic_score = item.get("semantic_score")
        final_score = item.get("final_score")

        if (
            semantic_score is None
            or final_score is None
        ):
            rejected.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "semantic_score": semantic_score,
                "reason": "missing_ranking_score"
            })

        elif float(semantic_score) < MIN_SEMANTIC_SCORE:

            rejected.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "semantic_score": semantic_score,
                "reason": "low_semantic_relevance"
            })

        else:
            eligible.append(item)

    summary["removed_low_relevance"] = sum(
        item["reason"] == "low_semantic_relevance"
        for item in rejected
    )

    summary["removed_missing_scores"] = sum(
        item["reason"] == "missing_ranking_score"
        for item in rejected
    )

    summary["eligible_candidates"] = len(eligible)

    # 2. Handle an empty candidate pool.
    if not eligible:

        summary.update({
            "status": "no_eligible_candidates",
            "output_candidates": 0,
            "topic_distribution_after": {},
            "source_distribution_after": {},
            "unique_topics_before": len(
                summary["topic_distribution_before"]
            ),
            "unique_topics_after": 0
        })

        return {
            "candidates": [],
            "summary": summary,
            "rejected_candidates": rejected
        }

    # 3. Prepare candidate documents.
    documents = []

    for item in eligible:

        title = clean_text(item.get("title"))
        snippet = clean_text(item.get("snippet"))

        documents.append(
            f"{title} {title} {snippet}".strip()
        )

    # 4. Calculate candidate-to-candidate similarity.
    try:

        embeddings = _embed_texts(documents)

        similarity_matrix = np.clip(
            embeddings @ embeddings.T,
            0.0,
            1.0
        )

        method = "mmr_semantic_topic_source"

    except Exception:

        logger.exception(
            "Diversity embedding calculation failed"
        )

        similarity_matrix = np.zeros(
            (len(eligible), len(eligible))
        )

        method = "topic_source_fallback"

    # 5. Initialize greedy MMR selection.
    remaining = list(range(len(eligible)))

    selected_indices = []
    selected_candidates = []

    topic_counts = Counter()
    source_counts = Counter()

    target_count = min(
        top_k,
        len(eligible)
    )

    # 6. Select one recommendation at a time.
    while remaining and len(selected_candidates) < target_count:

        best_index = None
        best_score = float("-inf")
        best_details = {}

        for index in remaining:

            item = eligible[index]

            topic = get_topic_key(item)
            source = get_source_key(item)

            relevance = float(
                item.get("final_score") or 0
            )

            if selected_indices:

                max_similarity = float(
                    np.max(
                        similarity_matrix[
                            index,
                            selected_indices
                        ]
                    )
                )

            else:
                max_similarity = 0.0

            topic_penalty = min(
                TOPIC_PENALTY * topic_counts[topic],
                MAX_TOPIC_PENALTY
            )

            source_penalty = min(
                SOURCE_PENALTY * source_counts[source],
                MAX_SOURCE_PENALTY
            )

            diversity_score = (
                RELEVANCE_WEIGHT * relevance
                - SIMILARITY_WEIGHT * max_similarity
                - topic_penalty
                - source_penalty
            )

            if diversity_score > best_score:

                best_index = index
                best_score = diversity_score

                best_details = {
                    "diversity_score": round(
                        diversity_score, 4
                    ),
                    "max_selected_similarity": round(
                        max_similarity, 4
                    ),
                    "topic_penalty": round(
                        topic_penalty, 4
                    ),
                    "source_penalty": round(
                        source_penalty, 4
                    )
                }

        # 7. Retain the best available candidate.
        item = dict(eligible[best_index])

        item["pre_diversity_rank"] = item.get(
            "personalized_rank"
        )

        item.update(best_details)

        item["diversity_method"] = method

        item["personalized_rank"] = (
            len(selected_candidates) + 1
        )

        selected_candidates.append(item)
        selected_indices.append(best_index)

        topic_counts[get_topic_key(item)] += 1
        source_counts[get_source_key(item)] += 1

        remaining.remove(best_index)

    # 8. Compare the top 10 before and after.
    diversified_top = selected_candidates[:10]

    summary.update({
        "status": "completed",
        "method": method,
        "output_candidates": len(selected_candidates),

        "eligible_not_selected": (
            len(eligible) - len(selected_candidates)
        ),

        "topic_distribution_after": get_distribution(
            diversified_top,
            get_topic_key
        ),

        "source_distribution_after": get_distribution(
            diversified_top,
            get_source_key
        ),

        "unique_topics_before": len(
            summary["topic_distribution_before"]
        ),

        "unique_topics_after": len(
            get_distribution(
                diversified_top,
                get_topic_key
            )
        ),

        "unique_sources_before": len(
            summary["source_distribution_before"]
        ),

        "unique_sources_after": len(
            get_distribution(
                diversified_top,
                get_source_key
            )
        ),

        "average_relevance_before": round(
            sum(
                float(item.get("final_score") or 0)
                for item in original_top
            ) / max(len(original_top), 1),
            4
        ),

        "average_relevance_after": round(
            sum(
                float(item.get("final_score") or 0)
                for item in diversified_top
            ) / max(len(diversified_top), 1),
            4
        )
    })

    return {
        "candidates": selected_candidates,
        "summary": summary,
        "rejected_candidates": rejected
    }
