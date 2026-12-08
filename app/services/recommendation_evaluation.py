
from collections import Counter
from urllib.parse import urlsplit
from itertools import combinations

import numpy as np


def safe_score(value):

    try:
        score = float(value)

        if np.isfinite(score):
            return score

    except (TypeError, ValueError):
        pass

    return None


def evaluate_relevance(recommendations):

    scores = [
        safe_score(item.get("semantic_score"))
        for item in recommendations
    ]

    scores = [
        score for score in scores
        if score is not None
    ]

    return {
        "mean_semantic_relevance": (
            round(float(np.mean(scores)), 4)
            if scores else None
        ),
        "minimum_relevance": (
            round(min(scores), 4)
            if scores else None
        ),
        "maximum_relevance": (
            round(max(scores), 4)
            if scores else None
        ),
        "evaluated_count": len(scores)
    }


def evaluate_interest_coverage(
    recommendations,
    interest_profiles
):

    topic_weights = {}

    for profile in interest_profiles:

        topic = str(
            profile.get("topic", "")
        ).strip().casefold()

        score = safe_score(
            profile.get("preference_score")
        )

        if topic and score is not None and score >= 0:

            topic_weights[topic] = (
                topic_weights.get(topic, 0) + score
            )

    covered_topics = {
        str(item.get("topic", "")).strip().casefold()
        for item in recommendations
        if item.get("topic")
    }

    matched_topics = (
        covered_topics.intersection(topic_weights)
    )

    total_weight = sum(topic_weights.values())

    covered_weight = sum(
        topic_weights[topic]
        for topic in matched_topics
    )

    return {
        "total_interests": len(topic_weights),
        "covered_interests": len(matched_topics),
        "weighted_interest_coverage": (
            round(covered_weight / total_weight, 4)
            if total_weight > 0 else None
        ),
        "uncovered_interests": sorted(
            set(topic_weights) - matched_topics
        )
    }


def evaluate_duplicates(recommendations):

    identities = [
        item["canonical_identity"]
        for item in recommendations
        if item.get("canonical_identity")
    ]

    counts = Counter(identities)

    duplicate_count = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    return {
        "duplicate_count": duplicate_count,
        "duplicate_rate": (
            round(duplicate_count / len(identities), 4)
            if identities else None
        ),
        "evaluated_count": len(identities),
        "missing_identity_count": (
            len(recommendations) - len(identities)
        )
    }


def evaluate_domain_diversity(recommendations):

    domains = []

    for item in recommendations:

        try:

            domain = urlsplit(
                item.get("url") or ""
            ).hostname

            if domain:

                domain = domain.lower()

                if domain.startswith("www."):
                    domain = domain[4:]

                domains.append(domain)

        except (ValueError, TypeError):
            continue

    distribution = Counter(domains)

    return {
        "unique_domains": len(distribution),
        "domain_distribution": dict(distribution),
        "domain_diversity_ratio": (
            round(len(distribution) / len(domains), 4)
            if domains else None
        )
    }


def evaluate_semantic_diversity(embeddings):

    if embeddings is None or len(embeddings) < 2:

        return {
            "intra_list_diversity": None,
            "evaluated_pairs": 0
        }

    vectors = np.asarray(
        embeddings,
        dtype=float
    )

    if vectors.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional embedding matrix"
        )

    norms = np.linalg.norm(
        vectors,
        axis=1
    )

    valid = (
        np.isfinite(vectors).all(axis=1)
        & np.isfinite(norms)
        & (norms > 0)
    )

    vectors = vectors[valid]
    norms = norms[valid]

    vectors = vectors / norms[:, None]

    distances = []

    for first, second in combinations(vectors, 2):

        similarity = float(
            np.clip(
                np.dot(first, second),
                -1.0,
                1.0
            )
        )

        distances.append(1.0 - similarity)

    return {
        "intra_list_diversity": (
            round(float(np.mean(distances)), 4)
            if distances else None
        ),
        "evaluated_pairs": len(distances)
    }


def evaluate_consumed_content(
    recommendations,
    consumed_identities=None
):

    if consumed_identities is None:

        return {
            "consumed_count": None,
            "consumed_content_rate": None,
            "evaluated_count": 0
        }

    consumed = set(consumed_identities)

    identities = [
        item["canonical_identity"]
        for item in recommendations
        if item.get("canonical_identity")
    ]

    consumed_count = sum(
        identity in consumed
        for identity in identities
    )

    return {
        "consumed_count": consumed_count,
        "consumed_content_rate": (
            round(consumed_count / len(identities), 4)
            if identities else None
        ),
        "evaluated_count": len(identities)
    }


def evaluate_recommendations(
    recommendations,
    interest_profiles,
    embeddings=None,
    consumed_identities=None
):

    return {
        "status": (
            "success"
            if recommendations else "empty_feed"
        ),

        "recommendation_count": len(recommendations),

        "relevance": evaluate_relevance(
            recommendations
        ),

        "interest_coverage": evaluate_interest_coverage(
            recommendations,
            interest_profiles
        ),

        "duplicates": evaluate_duplicates(
            recommendations
        ),

        "domain_diversity": evaluate_domain_diversity(
            recommendations
        ),

        "semantic_diversity": evaluate_semantic_diversity(
            embeddings
        ),

        "consumed_content": evaluate_consumed_content(
            recommendations,
            consumed_identities
        )
    }
