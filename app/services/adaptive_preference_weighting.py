
from datetime import datetime, timezone
from collections import defaultdict
import math


RECENT_DAYS = 7
HISTORY_DAYS = 30

HISTORICAL_HALF_LIFE = 180


WEIGHT_CONFIGURATIONS = {
    (True, True, True): (0.60, 0.30, 0.10),
    (True, True, False): (0.70, 0.30, 0.00),
    (True, False, True): (0.85, 0.00, 0.15),
    (False, True, True): (0.00, 0.80, 0.20),
    (True, False, False): (1.00, 0.00, 0.00),
    (False, True, False): (0.00, 1.00, 0.00),
    (False, False, True): (0.00, 0.00, 1.00),
    (False, False, False): (0.00, 0.00, 0.00)
}


def parse_timestamp(value):

    if value is None:
        return None

    try:

        if isinstance(value, datetime):

            timestamp = value

        elif isinstance(value, (int, float)):

            timestamp = datetime.fromtimestamp(
                value,
                tz=timezone.utc
            )

        else:

            timestamp = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        if timestamp.tzinfo is None:

            timestamp = timestamp.replace(
                tzinfo=timezone.utc
            )

        return timestamp.astimezone(
            timezone.utc
        )

    except (
        ValueError,
        TypeError,
        OverflowError,
        OSError
    ):

        return None


def get_interaction_age(item, now):

    timestamp = parse_timestamp(
        item.get("timestamp")
    )

    if timestamp is None:

        timestamp = parse_timestamp(
            item.get("interaction_timestamp")
        )

    if timestamp is None or timestamp > now:
        return None

    return (
        now - timestamp
    ).total_seconds() / 86400


def historical_decay(age_days):

    historical_age = max(
        0,
        age_days - HISTORY_DAYS
    )

    return math.pow(
        0.5,
        historical_age / HISTORICAL_HALF_LIFE
    )


def get_group_key(titles):

    return tuple(
        sorted(
            str(title or "")
            for title in titles
        )
    )


def weight_preferences(
    topic_groups,
    interest_profiles,
    now=None
):

    now = parse_timestamp(now) if now else (
        datetime.now(timezone.utc)
    )

    if now is None:
        raise ValueError("Invalid reference time.")

    group_statistics = defaultdict(list)

    total_recent = 0
    total_long_term = 0
    total_historical = 0
    total_unknown = 0
    total_interactions = 0

    total_historical_strength = 0.0

    timestamp_basis_counts = defaultdict(int)

    # --------------------------------------
    # 1. Analyze interaction timestamps
    # --------------------------------------

    for group in topic_groups:

        interactions = group.get(
            "interactions", []
        )

        recent_count = 0
        long_term_count = 0
        historical_count = 0
        unknown_count = 0

        historical_strength = 0.0

        for item in interactions:

            total_interactions += 1

            timestamp_basis = item.get(
                "timestamp_basis"
            ) or "unspecified"

            timestamp_basis_counts[
                timestamp_basis
            ] += 1

            age_days = get_interaction_age(
                item,
                now
            )

            if age_days is None:

                unknown_count += 1
                total_unknown += 1

            elif age_days <= RECENT_DAYS:

                recent_count += 1
                total_recent += 1

            elif age_days <= HISTORY_DAYS:

                long_term_count += 1
                total_long_term += 1

            else:

                historical_count += 1
                total_historical += 1

                decay = historical_decay(
                    age_days
                )

                historical_strength += decay

                total_historical_strength += decay

        group_key = get_group_key(
            [
                item.get("title", "")
                for item in interactions
            ]
        )

        group_statistics[group_key].append({
            "recent_count": recent_count,
            "long_term_count": long_term_count,
            "historical_count": historical_count,
            "unknown_count": unknown_count,
            "historical_strength": historical_strength,
            "total_count": len(interactions)
        })

    # --------------------------------------
    # 2. Select adaptive weight distribution
    # --------------------------------------

    availability = (
        total_recent > 0,
        total_long_term > 0,
        total_historical_strength > 0
    )

    (
        recent_weight,
        long_term_weight,
        historical_weight
    ) = WEIGHT_CONFIGURATIONS[availability]

    frequency_fallback = (
        not any(availability)
    )

    weighted_profiles = []
    unmatched_profiles = 0

    # --------------------------------------
    # 3. Calculate preference scores
    # --------------------------------------

    for profile in interest_profiles:

        result = dict(profile)

        group_key = get_group_key(
            profile.get("titles", [])
        )

        matching_groups = group_statistics.get(
            group_key, []
        )

        if not matching_groups:

            unmatched_profiles += 1

            result.update({
                "recent_count": 0,
                "long_term_count": 0,
                "historical_count": 0,
                "unknown_count": 0,
                "recent_score": 0.0,
                "long_term_score": 0.0,
                "historical_score": 0.0,
                "preference_score": 0.0,
                "weighting_mode": "unmatched"
            })

            weighted_profiles.append(result)
            continue

        stats = matching_groups.pop(0)

        recent_score = (
            stats["recent_count"] / total_recent
            if total_recent else 0.0
        )

        long_term_score = (
            stats["long_term_count"] / total_long_term
            if total_long_term else 0.0
        )

        historical_score = (
            stats["historical_strength"]
            / total_historical_strength
            if total_historical_strength else 0.0
        )

        if frequency_fallback:

            preference_score = (
                stats["total_count"]
                / total_interactions
                if total_interactions else 0.0
            )

            weighting_mode = "frequency_fallback"

        else:

            preference_score = (
                recent_weight * recent_score
                + long_term_weight * long_term_score
                + historical_weight * historical_score
            )

            weighting_mode = "adaptive_temporal"

        result.update({

            "recent_count": stats["recent_count"],

            "long_term_count": stats[
                "long_term_count"
            ],

            "historical_count": stats[
                "historical_count"
            ],

            "unknown_count": stats[
                "unknown_count"
            ],

            "recent_score": round(
                recent_score, 6
            ),

            "long_term_score": round(
                long_term_score, 6
            ),

            "historical_score": round(
                historical_score, 6
            ),

            "historical_strength": round(
                stats["historical_strength"], 6
            ),

            "preference_score": preference_score,

            "weighting_mode": weighting_mode
        })

        weighted_profiles.append(result)

    # --------------------------------------
    # 4. Normalize final preference scores
    # --------------------------------------

    raw_score_sum = sum(
        profile["preference_score"]
        for profile in weighted_profiles
    )

    if raw_score_sum > 0:

        for profile in weighted_profiles:

            profile["preference_score"] = round(
                profile["preference_score"]
                / raw_score_sum,
                8
            )

    weighted_profiles.sort(
        key=lambda profile: profile[
            "preference_score"
        ],
        reverse=True
    )

    # --------------------------------------
    # 5. Build diagnostic summary
    # --------------------------------------

    summary = {

        "status": (
            "partial_success"
            if unmatched_profiles
            else "success"
        ),

        "mode": (
            "frequency_fallback"
            if frequency_fallback
            else "adaptive_temporal"
        ),

        "total_interactions": total_interactions,

        "total_profiles": len(
            weighted_profiles
        ),

        "recent_days": RECENT_DAYS,

        "history_days": HISTORY_DAYS,

        "recent_count": total_recent,

        "long_term_count": total_long_term,

        "historical_count": total_historical,

        "unknown_timestamp_count": total_unknown,

        "recent_weight": recent_weight,

        "long_term_weight": long_term_weight,

        "historical_weight": historical_weight,

        "historical_half_life_days": (
            HISTORICAL_HALF_LIFE
        ),

        "historical_effective_strength": round(
            total_historical_strength, 6
        ),

        "timestamp_basis_counts": dict(
            timestamp_basis_counts
        ),

        "unmatched_profiles": unmatched_profiles,

        "raw_preference_score_sum": round(
            raw_score_sum, 6
        ),

        "preference_score_sum": round(
            sum(
                profile["preference_score"]
                for profile in weighted_profiles
            ),
            6
        )
    }

    return {
        "profiles": weighted_profiles,
        "summary": summary
    }
