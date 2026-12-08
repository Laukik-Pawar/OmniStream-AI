
import re
import logging
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.recommendation_engine import (
    _embed_texts,
    clean_text
)

logger = logging.getLogger(__name__)


# ==========================================
# Configuration
# ==========================================

SEMANTIC_WEIGHT = 0.85
LEXICAL_WEIGHT = 0.15

MIN_SEMANTIC_SIMILARITY = 0.50
DEFAULT_THRESHOLD = 0.55
FALLBACK_THRESHOLD = 0.25

MIN_CLUSTER_COHERENCE = 0.55
MAX_TOPIC_KEYWORDS = 5


# ==========================================
# 1. Prepare interaction text
# ==========================================

def prepare_interaction(item):

    title = clean_text(item.get("title"))
    content = clean_text(item.get("content"))[:400]
    subreddit = clean_text(item.get("subreddit"))
    genre = clean_text(item.get("native_genre"))

    if content.lower() in {
        "no description",
        "no description available",
        "link post - no description"
    }:
        content = ""

    if not title and not content:
        return ""

    return " ".join(
        part for part in [
            title,
            title,
            content,
            subreddit,
            genre
        ]
        if part
    )


# ==========================================
# 2. Lexical similarity
# ==========================================

def calculate_lexical_similarity(documents):

    try:

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=20000
        )

        matrix = vectorizer.fit_transform(documents)

        return cosine_similarity(matrix)

    except ValueError:

        return np.eye(len(documents))


# ==========================================
# 3. Adaptive similarity threshold
# ==========================================

def calculate_adaptive_threshold(
    similarities,
    base_threshold
):

    if len(similarities) < 3:
        return base_threshold

    pair_scores = similarities[
        np.triu_indices(
            len(similarities),
            k=1
        )
    ]

    valid_scores = pair_scores[
        np.isfinite(pair_scores)
    ]

    if not len(valid_scores):
        return base_threshold

    percentile = float(
        np.percentile(valid_scores, 85)
    )

    adaptive_threshold = max(
        base_threshold,
        min(percentile, base_threshold + 0.10)
    )

    return adaptive_threshold


# ==========================================
# 4. Hybrid similarity
# ==========================================

def calculate_similarity(documents, threshold):

    lexical_similarity = (
        calculate_lexical_similarity(documents)
    )

    try:

        embeddings = _embed_texts(documents)

        semantic_similarity = cosine_similarity(
            embeddings
        )

        if not np.isfinite(
            semantic_similarity
        ).all():

            raise ValueError(
                "Invalid semantic similarity matrix"
            )

        hybrid_similarity = (

            SEMANTIC_WEIGHT * semantic_similarity

            + LEXICAL_WEIGHT * lexical_similarity
        )

        hybrid_similarity = np.clip(
            hybrid_similarity,
            -1.0,
            1.0
        )

        active_threshold = (
            calculate_adaptive_threshold(
                hybrid_similarity,
                threshold
            )
        )

        # Prevent lexical overlap alone from
        # merging semantically unrelated items.

        eligible_pairs = (

            semantic_similarity
            >= MIN_SEMANTIC_SIMILARITY
        )

        similarities = np.where(
            eligible_pairs,
            hybrid_similarity,
            -1.0
        )

        np.fill_diagonal(similarities, 1.0)

        return (
            similarities,
            active_threshold,
            "hybrid_semantic_lexical"
        )

    except Exception:

        logger.exception(
            "Semantic grouping failed. "
            "Using TF-IDF fallback."
        )

        try:

            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            matrix = vectorizer.fit_transform(
                documents
            )

            similarities = cosine_similarity(
                matrix
            )

        except ValueError:

            similarities = np.eye(
                len(documents)
            )

        return (
            similarities,
            FALLBACK_THRESHOLD,
            "tfidf_fallback"
        )


# ==========================================
# 5. Optimized complete-link clustering
# ==========================================

def build_clusters(similarities, threshold):

    count = len(similarities)

    clusters = {
        i: [i]
        for i in range(count)
    }

    cluster_similarity = np.array(
        similarities,
        dtype=float,
        copy=True
    )

    np.fill_diagonal(
        cluster_similarity,
        -np.inf
    )

    while len(clusters) > 1:

        flat_index = int(
            np.argmax(cluster_similarity)
        )

        first, second = np.unravel_index(
            flat_index,
            cluster_similarity.shape
        )

        best_score = cluster_similarity[
            first, second
        ]

        if (
            not np.isfinite(best_score)
            or best_score < threshold
        ):
            break

        clusters[first].extend(
            clusters[second]
        )

        del clusters[second]

        # Complete-link update:
        # similarity between merged clusters is
        # the minimum previous cross-group score.

        updated_similarity = np.minimum(
            cluster_similarity[first, :],
            cluster_similarity[second, :]
        )

        cluster_similarity[first, :] = (
            updated_similarity
        )

        cluster_similarity[:, first] = (
            updated_similarity
        )

        cluster_similarity[second, :] = (
            -np.inf
        )

        cluster_similarity[:, second] = (
            -np.inf
        )

        cluster_similarity[first, first] = (
            -np.inf
        )

    return list(clusters.values())


# ==========================================
# 6. Cluster coherence validation
# ==========================================

def validate_clusters(
    clusters,
    similarities,
    minimum_coherence
):

    validated_clusters = []

    for cluster in clusters:

        remaining = list(cluster)
        separated = []

        while len(remaining) > 1:

            group_similarity = similarities[
                np.ix_(remaining, remaining)
            ]

            upper = group_similarity[
                np.triu_indices(
                    len(remaining),
                    k=1
                )
            ]

            coherence = float(upper.mean())

            if coherence >= minimum_coherence:
                break

            # Calculate each member's average
            # similarity to all other members.

            member_scores = (

                group_similarity.sum(axis=1)

                - np.diag(group_similarity)

            ) / (len(remaining) - 1)

            weakest_position = int(
                np.argmin(member_scores)
            )

            separated.append([
                remaining.pop(weakest_position)
            ])

        if remaining:
            validated_clusters.append(remaining)

        validated_clusters.extend(separated)

    return validated_clusters


# ==========================================
# 7. Representative topic keywords
# ==========================================

def extract_topic_keywords(documents):

    if not documents:
        return []

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(
            documents
        )

        terms = vectorizer.get_feature_names_out()

        scores = np.asarray(
            matrix.mean(axis=0)
        ).ravel()

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        keywords = []

        for index in ranked_indices:

            keyword = str(terms[index]).strip()

            if len(keyword) < 3:
                continue

            if keyword.isdigit():
                continue

            if keyword in keywords:
                continue

            keywords.append(keyword)

            if len(keywords) >= MAX_TOPIC_KEYWORDS:
                break

        return keywords

    except ValueError:

        tokens = []

        for document in documents:

            tokens.extend(
                re.findall(
                    r"[^\W\d_]+",
                    document.lower(),
                    flags=re.UNICODE
                )
            )

        frequencies = Counter(
            token
            for token in tokens
            if len(token) >= 3
        )

        return [
            token
            for token, _ in frequencies.most_common(
                MAX_TOPIC_KEYWORDS
            )
        ]


# ==========================================
# 8. Build final topic groups
# ==========================================

def build_topic_groups(
    clusters,
    items,
    documents,
    similarities,
    grouping_method,
    active_threshold
):

    groups = []

    for cluster in clusters:

        group_items = [
            items[i]
            for i in cluster
        ]

        group_documents = [
            documents[i]
            for i in cluster
        ]

        group_similarity = similarities[
            np.ix_(cluster, cluster)
        ]

        # Preserve representative-title behavior
        # for compatibility with downstream services.

        representative_index = cluster[
            int(
                np.argmax(
                    group_similarity.mean(axis=1)
                )
            )
        ]

        representative_title = (

            items[representative_index].get("title")

            or documents[representative_index]
        )

        keywords = extract_topic_keywords(
            group_documents
        )

        confidence = None
        minimum_similarity = None

        if len(cluster) > 1:

            upper = group_similarity[
                np.triu_indices(
                    len(cluster),
                    k=1
                )
            ]

            confidence = round(
                float(upper.mean()),
                3
            )

            minimum_similarity = round(
                float(upper.min()),
                3
            )

        groups.append({

            # Existing fields preserved.

            "topic": representative_title,

            "count": len(group_items),

            "sources": sorted(set(
                str(
                    item.get("source")
                    or "unknown"
                )
                for item in group_items
            )),

            "interactions": group_items,

            "confidence": confidence,

            "method": grouping_method,

            # Additional diagnostic fields.

            "topic_keywords": keywords,

            "minimum_similarity": (
                minimum_similarity
            ),

            "similarity_threshold": round(
                float(active_threshold),
                4
            ),

            "is_singleton": (
                len(cluster) == 1
            )
        })

    groups.sort(
        key=lambda group: (
            -group["count"],
            -(group["confidence"] or 0)
        )
    )

    return groups


# ==========================================
# 9. Main topic grouping pipeline
# ==========================================

def group_interactions(
    history,
    threshold=DEFAULT_THRESHOLD
):

    threshold = float(threshold)

    if not 0.0 < threshold <= 1.0:

        raise ValueError(
            "Similarity threshold must be "
            "greater than 0 and at most 1."
        )

    items = []
    documents = []

    for item in history:

        text = prepare_interaction(item)

        if not text:
            continue

        items.append(item)
        documents.append(text)

    if not items:
        return []

    # Calculate hybrid or fallback similarity.

    (
        similarities,
        active_threshold,
        grouping_method
    ) = calculate_similarity(
        documents,
        threshold
    )

    # Perform optimized complete-link clustering.

    clusters = build_clusters(
        similarities,
        active_threshold
    )

    # Apply method-specific coherence validation.

    minimum_coherence = (

        max(
            MIN_CLUSTER_COHERENCE,
            active_threshold
        )

        if grouping_method
        == "hybrid_semantic_lexical"

        else active_threshold
    )

    validated_clusters = validate_clusters(
        clusters,
        similarities,
        minimum_coherence
    )

    # Construct backward-compatible topic groups.

    groups = build_topic_groups(
        clusters=validated_clusters,
        items=items,
        documents=documents,
        similarities=similarities,
        grouping_method=grouping_method,
        active_threshold=active_threshold
    )

    logger.info(
        "Topic grouping completed: "
        "interactions=%d groups=%d "
        "method=%s threshold=%.4f singletons=%d",
        len(items),
        len(groups),
        grouping_method,
        active_threshold,
        sum(
            group["is_singleton"]
            for group in groups
        )
    )

    return groups
