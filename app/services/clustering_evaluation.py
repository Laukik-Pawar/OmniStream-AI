
import numpy as np

from collections import Counter


def safe_number(value):

    try:

        number = float(value)

        if np.isfinite(number):
            return number

    except (TypeError, ValueError):
        pass

    return None


# ==========================================
# 1. Cluster size distribution
# ==========================================

def evaluate_cluster_sizes(groups):

    sizes = [
        len(group.get("interactions", []))
        for group in groups
    ]

    total_interactions = sum(sizes)

    singleton_count = sum(
        size == 1
        for size in sizes
    )

    distribution = Counter(sizes)

    return {

        "total_clusters": len(sizes),

        "total_grouped_interactions": (
            total_interactions
        ),

        "average_cluster_size": (
            round(float(np.mean(sizes)), 4)
            if sizes else None
        ),

        "median_cluster_size": (
            round(float(np.median(sizes)), 4)
            if sizes else None
        ),

        "largest_cluster_size": (
            max(sizes) if sizes else 0
        ),

        "smallest_cluster_size": (
            min(sizes) if sizes else 0
        ),

        "singleton_count": singleton_count,

        "singleton_cluster_rate": (
            round(
                singleton_count / len(sizes),
                4
            )
            if sizes else None
        ),

        "singleton_interaction_rate": (
            round(
                singleton_count / total_interactions,
                4
            )
            if total_interactions else None
        ),

        "largest_cluster_share": (
            round(
                max(sizes) / total_interactions,
                4
            )
            if total_interactions else None
        ),

        "cluster_size_distribution": {
            str(size): count
            for size, count in sorted(
                distribution.items()
            )
        }
    }


# ==========================================
# 2. Cluster coherence
# ==========================================

def evaluate_cluster_coherence(groups):

    confidence_scores = []
    minimum_scores = []

    weighted_sum = 0.0
    evaluated_pairs = 0

    for group in groups:

        size = len(
            group.get("interactions", [])
        )

        if size < 2:
            continue

        confidence = safe_number(
            group.get("confidence")
        )

        minimum = safe_number(
            group.get("minimum_similarity")
        )

        if confidence is not None:

            confidence_scores.append(
                confidence
            )

            pair_count = size * (size - 1) // 2

            weighted_sum += (
                confidence * pair_count
            )

            evaluated_pairs += pair_count

        if minimum is not None:

            minimum_scores.append(minimum)

    return {

        "mean_cluster_coherence": (
            round(
                float(np.mean(confidence_scores)),
                4
            )
            if confidence_scores else None
        ),

        "pair_weighted_coherence": (
            round(
                weighted_sum / evaluated_pairs,
                4
            )
            if evaluated_pairs else None
        ),

        "minimum_cluster_coherence": (
            round(min(confidence_scores), 4)
            if confidence_scores else None
        ),

        "maximum_cluster_coherence": (
            round(max(confidence_scores), 4)
            if confidence_scores else None
        ),

        "minimum_pairwise_similarity": (
            round(min(minimum_scores), 4)
            if minimum_scores else None
        ),

        "evaluated_clusters": len(
            confidence_scores
        ),

        "evaluated_pairs": evaluated_pairs
    }


# ==========================================
# 3. Interaction coverage
# ==========================================

def evaluate_interaction_coverage(
    groups,
    input_count=None
):

    grouped_count = sum(

        len(group.get("interactions", []))

        for group in groups
    )

    if input_count is None:

        return {

            "input_interactions": None,

            "grouped_interactions": grouped_count,

            "ungrouped_interactions": None,

            "interaction_coverage": None,

            "count_consistent": None
        }

    input_count = int(input_count)

    if input_count < 0:

        raise ValueError(
            "Input count cannot be negative"
        )

    count_consistent = (
        grouped_count <= input_count
    )

    return {

        "input_interactions": input_count,

        "grouped_interactions": grouped_count,

        "ungrouped_interactions": (
            input_count - grouped_count
            if count_consistent else None
        ),

        "interaction_coverage": (
            round(
                grouped_count / input_count,
                4
            )
            if input_count > 0
            and count_consistent
            else None
        ),

        "count_consistent": count_consistent
    }


# ==========================================
# 4. Grouping method diagnostics
# ==========================================

def evaluate_grouping_methods(groups):

    methods = Counter()
    thresholds = []

    for group in groups:

        method = group.get(
            "method",
            "unknown"
        )

        methods[str(method)] += 1

        threshold = safe_number(
            group.get("similarity_threshold")
        )

        if threshold is not None:

            thresholds.append(threshold)

    return {

        "method_distribution": dict(methods),

        "mean_similarity_threshold": (
            round(
                float(np.mean(thresholds)),
                4
            )
            if thresholds else None
        ),

        "minimum_similarity_threshold": (
            round(min(thresholds), 4)
            if thresholds else None
        ),

        "maximum_similarity_threshold": (
            round(max(thresholds), 4)
            if thresholds else None
        )
    }


# ==========================================
# 5. Cross-platform interest coverage
# ==========================================

def evaluate_source_coverage(groups):

    cross_platform_clusters = 0

    source_distribution = Counter()

    for group in groups:

        sources = set()

        for interaction in group.get(
            "interactions",
            []
        ):

            source = str(
                interaction.get("source")
                or "unknown"
            ).strip().lower()

            source_distribution[source] += 1

            if source != "unknown":

                sources.add(source)

        if len(sources) > 1:

            cross_platform_clusters += 1

    return {

        "cross_platform_clusters": (
            cross_platform_clusters
        ),

        "cross_platform_cluster_rate": (
            round(
                cross_platform_clusters / len(groups),
                4
            )
            if groups else None
        ),

        "source_distribution": dict(
            source_distribution
        )
    }


# ==========================================
# 6. Complete clustering evaluation
# ==========================================

def evaluate_clustering(
    groups,
    input_count=None,
    execution_seconds=None
):

    return {

        "status": (
            "success"
            if groups else "empty_groups"
        ),

        "cluster_sizes": (
            evaluate_cluster_sizes(groups)
        ),

        "coherence": (
            evaluate_cluster_coherence(groups)
        ),

        "coverage": (
            evaluate_interaction_coverage(
                groups,
                input_count
            )
        ),

        "grouping_methods": (
            evaluate_grouping_methods(groups)
        ),

        "source_coverage": (
            evaluate_source_coverage(groups)
        ),

        "execution_seconds": (
            safe_number(execution_seconds)
        )
    }
