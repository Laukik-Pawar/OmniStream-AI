
import os
import logging

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from app.services.persistent_interest_service import (
    PersistentInterestService
)

from app.services.recommendation_engine import (
    _embed_texts,
    clean_text
)

from app.services.interest_extractor import (
    extract_interests
)

from app.services.adaptive_preference_weighting import (
    weight_preferences
)


logger = logging.getLogger(__name__)


EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

MATCH_THRESHOLD = 0.65

RECENT_DAYS = 7
LONG_TERM_DAYS = 30
INACTIVE_DAYS = 180

MAX_KEYWORDS = 5


class InterestEvolutionService:

    def __init__(self):

        self.storage = PersistentInterestService()

    # ==========================================
    # 1. PREPARE SEMANTIC REPRESENTATION
    # ==========================================

    @staticmethod
    def build_interaction_text(interaction):

        title = clean_text(
            interaction.get("title") or ""
        )

        content = clean_text(
            interaction.get("content") or ""
        )[:400]

        return " ".join(
            part for part in [
                title,
                title,
                content
            ]
            if part
        ).strip()

    @staticmethod
    def normalize_embedding(vector):

        if vector is None:
            return None

        vector = np.asarray(
            vector,
            dtype=np.float32
        )

        if (
            vector.ndim != 1
            or not vector.size
            or not np.all(np.isfinite(vector))
        ):
            return None

        norm = np.linalg.norm(vector)

        if norm <= 0:
            return None

        return vector / norm

    @staticmethod
    def cosine_similarity(vector_a, vector_b):

        if vector_a is None or vector_b is None:
            return None

        if vector_a.shape != vector_b.shape:
            return None

        return float(
            np.clip(
                np.dot(vector_a, vector_b),
                -1.0,
                1.0
            )
        )

    # ==========================================
    # 2. FIND MATCHING INTEREST PROFILE
    # ==========================================

    def find_matching_profile(
        self,
        embedding,
        profiles
    ):

        best_profile = None
        best_score = -1.0

        for profile in profiles:

            if profile.get("embedding_model") != EMBEDDING_MODEL:
                continue

            profile_embedding = self.normalize_embedding(
                profile.get("embedding")
            )

            similarity = self.cosine_similarity(
                embedding,
                profile_embedding
            )

            if similarity is None:
                continue

            if similarity > best_score:

                best_score = similarity
                best_profile = profile

        if (
            best_profile is not None
            and best_score >= MATCH_THRESHOLD
        ):

            return best_profile, best_score

        return None, None

    # ==========================================
    # 3. BUILD INTERACTION EMBEDDINGS
    # ==========================================

    def embed_interactions(self, interactions):

        valid_items = []
        texts = []

        for interaction in interactions:

            text = self.build_interaction_text(
                interaction
            )

            if not text:
                continue

            valid_items.append(interaction)
            texts.append(text)

        if not texts:
            return {}

        vectors = _embed_texts(texts)

        if len(vectors) != len(valid_items):
            raise RuntimeError(
                "Embedding result count mismatch."
            )

        embeddings = {}

        for interaction, vector in zip(
            valid_items,
            vectors
        ):

            normalized = self.normalize_embedding(
                vector
            )

            if normalized is not None:

                embeddings[
                    interaction["canonical_identity"]
                ] = normalized

        return embeddings

    # ==========================================
    # 4. CONVERT STORED INTERACTION FORMAT
    # ==========================================

    @staticmethod
    def prepare_stored_interaction(item):

        timestamp = item.get(
            "interaction_timestamp"
        )

        if isinstance(timestamp, datetime):
            timestamp = timestamp.isoformat()

        return {
            "id": item["id"],

            "canonical_identity": item[
                "canonical_identity"
            ],

            "source": item.get("source"),

            "title": item.get("title") or "",

            "content": item.get("content") or "",

            "url": item.get("url") or "",

            "timestamp": timestamp,

            "timestamp_basis": item.get(
                "timestamp_basis"
            ),

            "history_origins": item.get(
                "history_origins"
            ) or [],

            "interest_profile_id": item.get(
                "interest_profile_id"
            )
        }

    # ==========================================
    # 5. DETERMINE INTEREST LIFECYCLE
    # ==========================================

    @staticmethod
    def determine_profile_status(
        interaction_count,
        recent_count,
        last_interaction_at,
        now
    ):

        if interaction_count == 0:
            return "inactive"

        if last_interaction_at is None:
            return "active"

        age_days = max(
            0,
            (
                now - last_interaction_at
            ).total_seconds() / 86400
        )

        if age_days > INACTIVE_DAYS:
            return "inactive"

        if age_days > LONG_TERM_DAYS:
            return "declining"

        if (
            interaction_count <= 2
            and recent_count > 0
        ):
            return "emerging"

        return "active"

    # ==========================================
    # 6. CREATE A NEW SEMANTIC INTEREST
    # ==========================================

    def create_new_interest(
        self,
        cursor,
        user_identifier,
        interaction,
        embedding
    ):

        topic = (
            interaction.get("title")
            or "Emerging interest"
        )

        topic = str(topic).strip()[:250]

        profile_id = self.storage.create_profile(
            cursor=cursor,
            user_identifier=user_identifier,
            topic=topic,
            keywords=[],
            embedding=embedding,
            embedding_model=EMBEDDING_MODEL,
            sources=[interaction["source"]]
        )

        return {
            "id": profile_id,
            "topic": topic,
            "keywords": [],
            "embedding": embedding.tolist(),
            "embedding_model": EMBEDDING_MODEL,
            "interaction_count": 0,
            "status": "emerging",
            "sources": [interaction["source"]]
        }

    # ==========================================
    # 7. REFRESH AFFECTED INTEREST CENTROIDS
    # ==========================================

    def refresh_profile_centroid(
        self,
        profile,
        interactions
    ):

        texts = [
            self.build_interaction_text(item)
            for item in interactions
        ]

        texts = [
            text for text in texts
            if text
        ]

        if not texts:

            profile["embedding"] = None
            profile["embedding_model"] = EMBEDDING_MODEL

            return

        vectors = np.asarray(
            _embed_texts(texts),
            dtype=np.float32
        )

        centroid = self.normalize_embedding(
            vectors.mean(axis=0)
        )

        profile["embedding"] = (
            centroid.tolist()
            if centroid is not None
            else None
        )

        profile["embedding_model"] = EMBEDDING_MODEL

    # ==========================================
    # 8. BUILD QUERY-COMPATIBLE TOPIC GROUPS
    # ==========================================

    @staticmethod
    def build_topic_groups(
        profiles,
        grouped_interactions
    ):

        groups = []

        for profile in profiles:

            interactions = grouped_interactions.get(
                profile["id"], []
            )

            if not interactions:
                continue

            sources = sorted({
                item["source"]
                for item in interactions
                if item.get("source")
            })

            groups.append({
                "profile_id": profile["id"],

                "topic": profile["topic"],

                "count": len(interactions),

                "sources": sources,

                "interactions": interactions,

                "confidence": None,

                "method": "persistent_semantic_profile"
            })

        return groups

    # ==========================================
    # 9. REUSE OR REFRESH INTEREST KEYWORDS
    # ==========================================

    def build_interest_profiles(
        self,
        topic_groups,
        profiles,
        affected_profile_ids
    ):

        profile_map = {
            profile["id"]: profile
            for profile in profiles
        }

        interest_profiles = []

        for group in topic_groups:

            profile_id = group["profile_id"]

            stored_profile = profile_map[
                profile_id
            ]

            keywords = stored_profile.get(
                "keywords"
            ) or []

            if (
                profile_id in affected_profile_ids
                or not keywords
            ):

                extracted = extract_interests(
                    [group],
                    top_n=MAX_KEYWORDS
                )

                if extracted:

                    keywords = extracted[0].get(
                        "interests", []
                    )

            interest_profiles.append({
                "profile_id": profile_id,

                "topic": group["topic"],

                "interests": keywords,

                "count": group["count"],

                "sources": group["sources"],

                "confidence": group["confidence"],

                "titles": [
                    item.get("title", "")
                    for item in group["interactions"]
                ]
            })

        return interest_profiles

    # ==========================================
    # 10. MAIN INCREMENTAL UPDATE PIPELINE
    # ==========================================

    def update_interests(
        self,
        user_identifier,
        incoming_interactions
    ):

        now = datetime.now(timezone.utc)

        with self.storage.transaction(
            user_identifier
        ) as cursor:

            # ----------------------------------
            # Load existing persistent state
            # ----------------------------------

            profiles = self.storage.load_profiles(
                cursor,
                user_identifier
            )

            stored_interactions = (
                self.storage.load_processed_interactions(
                    cursor,
                    user_identifier
                )
            )

            initial_profile_count = len(profiles)

            changes = (
                self.storage.detect_interaction_changes(
                    incoming_interactions,
                    stored_interactions
                )
            )

            new_interactions = changes[
                "new_interactions"
            ]

            changed_interactions = changes[
                "changed_interactions"
            ]

            pending_interactions = (
                new_interactions
                + changed_interactions
            )

            # ----------------------------------
            # Identify semantic processing needs
            # ----------------------------------

            semantic_interactions = [

                item for item in pending_interactions

                if (
                    not item.get("existing_profile_id")
                    or item.get("content_changed", False)
                )
            ]

            embeddings = self.embed_interactions(
                semantic_interactions
            )

            affected_profile_ids = set()

            created_profiles = 0
            matched_interactions = 0
            reused_assignments = 0
            skipped_interactions = 0

            # ----------------------------------
            # Process new and changed interactions
            # ----------------------------------

            for interaction in pending_interactions:

                identity = interaction[
                    "canonical_identity"
                ]

                previous_profile_id = interaction.get(
                    "existing_profile_id"
                )

                requires_semantic_matching = (
                    not previous_profile_id
                    or interaction.get(
                        "content_changed", False
                    )
                )

                if not requires_semantic_matching:

                    self.storage.upsert_interaction(
                        cursor,
                        user_identifier,
                        interaction
                    )

                    reused_assignments += 1

                    continue

                embedding = embeddings.get(identity)

                if embedding is None:

                    skipped_interactions += 1

                    continue

                interaction_id = (
                    self.storage.upsert_interaction(
                        cursor,
                        user_identifier,
                        interaction
                    )
                )

                profile, similarity = (
                    self.find_matching_profile(
                        embedding,
                        profiles
                    )
                )

                if profile is None:

                    profile = self.create_new_interest(
                        cursor,
                        user_identifier,
                        interaction,
                        embedding
                    )

                    profiles.append(profile)

                    created_profiles += 1

                    similarity = None

                else:

                    matched_interactions += 1

                profile_id = profile["id"]

                self.storage.assign_interaction(
                    cursor=cursor,
                    user_identifier=user_identifier,
                    profile_id=profile_id,
                    interaction_id=interaction_id,
                    similarity_score=similarity
                )

                affected_profile_ids.add(
                    profile_id
                )

                if previous_profile_id:

                    affected_profile_ids.add(
                        previous_profile_id
                    )

            # ----------------------------------
            # Reload updated interaction assignments
            # ----------------------------------

            updated_interactions = (
                self.storage.load_processed_interactions(
                    cursor,
                    user_identifier
                )
            )

            grouped_interactions = defaultdict(list)

            for stored_item in updated_interactions:

                profile_id = stored_item.get(
                    "interest_profile_id"
                )

                if profile_id is None:
                    continue

                grouped_interactions[
                    profile_id
                ].append(
                    self.prepare_stored_interaction(
                        stored_item
                    )
                )

            # ----------------------------------
            # Refresh affected semantic centroids
            # ----------------------------------

            for profile in profiles:

                profile_id = profile["id"]

                if profile_id not in affected_profile_ids:
                    continue

                self.refresh_profile_centroid(
                    profile,
                    grouped_interactions.get(
                        profile_id, []
                    )
                )

            # ----------------------------------
            # Build topic groups and interests
            # ----------------------------------

            topic_groups = self.build_topic_groups(
                profiles,
                grouped_interactions
            )

            interest_profiles = (
                self.build_interest_profiles(
                    topic_groups,
                    profiles,
                    affected_profile_ids
                )
            )

            # ----------------------------------
            # Recalculate adaptive preference scores
            # ----------------------------------

            preference_result = weight_preferences(
                topic_groups,
                interest_profiles,
                now=now
            )

            weighted_profiles = preference_result[
                "profiles"
            ]

            weighted_map = {
                profile["profile_id"]: profile
                for profile in weighted_profiles
            }

            # ----------------------------------
            # Persist updated interest profiles
            # ----------------------------------

            lifecycle_counts = {
                "active": 0,
                "emerging": 0,
                "declining": 0,
                "inactive": 0
            }

            for profile in profiles:

                profile_id = profile["id"]

                interactions = grouped_interactions.get(
                    profile_id, []
                )

                weighted = weighted_map.get(
                    profile_id, {}
                )

                timestamps = [

                    self.storage.normalize_timestamp(
                        item.get("timestamp")
                    )

                    for item in interactions
                ]

                timestamps = [
                    timestamp
                    for timestamp in timestamps
                    if timestamp is not None
                ]

                last_interaction_at = (
                    max(timestamps)
                    if timestamps
                    else None
                )

                status = self.determine_profile_status(
                    interaction_count=len(interactions),

                    recent_count=weighted.get(
                        "recent_count", 0
                    ),

                    last_interaction_at=last_interaction_at,

                    now=now
                )

                lifecycle_counts[status] += 1

                profile.update({

                    "keywords": weighted.get(
                        "interests", []
                    ),

                    "interaction_count": len(
                        interactions
                    ),

                    "recent_count": weighted.get(
                        "recent_count", 0
                    ),

                    "long_term_count": weighted.get(
                        "long_term_count", 0
                    ),

                    "historical_count": weighted.get(
                        "historical_count", 0
                    ),

                    "unknown_count": weighted.get(
                        "unknown_count", 0
                    ),

                    "preference_score": weighted.get(
                        "preference_score", 0
                    ),

                    "sources": sorted({
                        item["source"]
                        for item in interactions
                        if item.get("source")
                    }),

                    "status": status,

                    "last_interaction_at": (
                        last_interaction_at
                    )
                })

                self.storage.update_profile(
                    cursor,
                    user_identifier,
                    profile_id,
                    profile
                )

                if profile_id in weighted_map:

                    weighted_map[profile_id][
                        "status"
                    ] = status

                    weighted_map[profile_id][
                        "last_interaction_at"
                    ] = (
                        last_interaction_at.isoformat()
                        if last_interaction_at
                        else None
                    )

            # ----------------------------------
            # Return recommendation-compatible data
            # ----------------------------------

            summary = {

                "status": (
                    "partial_success"
                    if (
                        skipped_interactions
                        or changes["summary"][
                            "unidentified_count"
                        ]
                    )
                    else "success"
                ),

                "mode": "persistent_incremental",

                "initial_profile_count": (
                    initial_profile_count
                ),

                "total_profile_count": len(profiles),

                "created_profiles": created_profiles,

                "matched_interactions": (
                    matched_interactions
                ),

                "reused_assignments": (
                    reused_assignments
                ),

                "affected_profiles": len(
                    affected_profile_ids
                ),

                "semantic_interactions": len(
                    semantic_interactions
                ),

                "generated_embeddings": len(
                    embeddings
                ),

                "skipped_interactions": (
                    skipped_interactions
                ),

                "stored_interaction_count": len(
                    updated_interactions
                ),

                "match_threshold": MATCH_THRESHOLD,

                "embedding_model": EMBEDDING_MODEL,

                "lifecycle_counts": lifecycle_counts,

                "change_summary": changes["summary"]
            }

            return {

                "topic_groups": topic_groups,

                "interest_profiles": weighted_profiles,

                "preference_summary": (
                    preference_result["summary"]
                ),

                "stored_interactions": [
                    self.prepare_stored_interaction(item)
                    for item in updated_interactions
                ],

                "summary": summary
            }
