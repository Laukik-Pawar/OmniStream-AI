
import os
import json
import hashlib
import logging

from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg2
from psycopg2.extras import RealDictCursor, Json


logger = logging.getLogger(__name__)


class PersistentInterestService:

    def __init__(self):
        self.database_url = os.getenv("DATABASE_URL")

        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not configured.")

    # ==========================================
    # 1. DATABASE CONNECTION AND TRANSACTIONS
    # ==========================================

    @contextmanager
    def transaction(self, user_identifier):

        self.validate_user_identifier(user_identifier)

        connection = psycopg2.connect(self.database_url)

        try:
            with connection.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                # Serialize profile updates for the same user.
                cursor.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    )
                    """,
                    (f"interest_profiles:{user_identifier}",)
                )

                yield cursor

            connection.commit()

        except Exception:
            connection.rollback()
            logger.exception("Interest profile transaction failed.")
            raise

        finally:
            connection.close()

    @staticmethod
    def validate_user_identifier(user_identifier):

        if (
            not isinstance(user_identifier, str)
            or not user_identifier.strip()
            or user_identifier.strip().lower() == "youtube_user"
        ):
            raise ValueError("Invalid user identifier.")

    # ==========================================
    # 2. INTERACTION NORMALIZATION
    # ==========================================

    @staticmethod
    def normalize_timestamp(value):

        if not value:
            return None

        try:

            if isinstance(value, datetime):
                timestamp = value

            else:
                timestamp = datetime.fromisoformat(
                    str(value).replace("Z", "+00:00")
                )

            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(
                    tzinfo=timezone.utc
                )

            timestamp = timestamp.astimezone(timezone.utc)

            if timestamp > datetime.now(timezone.utc):
                return None

            return timestamp

        except (ValueError, TypeError, OverflowError):
            return None

    @staticmethod
    def calculate_content_hash(interaction):

        payload = {
            "source": interaction.get("source") or "",
            "title": interaction.get("title") or "",
            "content": interaction.get("content") or "",
            "url": interaction.get("url") or ""
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    # ==========================================
    # 3. LOAD EXISTING INTEREST PROFILES
    # ==========================================

    def load_profiles(
        self,
        cursor,
        user_identifier
    ):

        self.validate_user_identifier(user_identifier)

        cursor.execute(
            """
            SELECT *
            FROM user_interest_profiles
            WHERE user_identifier = %s
            ORDER BY preference_score DESC, id ASC
            """,
            (user_identifier,)
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    # ==========================================
    # 4. LOAD PREVIOUSLY PROCESSED INTERACTIONS
    # ==========================================

    def load_processed_interactions(
        self,
        cursor,
        user_identifier
    ):

        self.validate_user_identifier(user_identifier)

        cursor.execute(
            """
            SELECT
                p.*,
                a.interest_profile_id,
                a.similarity_score
            FROM processed_interactions p
            LEFT JOIN interest_profile_interactions a
                ON p.user_identifier = a.user_identifier
                AND p.id = a.processed_interaction_id
            WHERE p.user_identifier = %s
            ORDER BY
                p.interaction_timestamp DESC NULLS LAST,
                p.id ASC
            """,
            (user_identifier,)
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    # ==========================================
    # 5. DETECT NEW AND CHANGED INTERACTIONS
    # ==========================================

    def detect_interaction_changes(
        self,
        incoming_interactions,
        stored_interactions
    ):

        stored_map = {
            item["canonical_identity"]: item
            for item in stored_interactions
        }

        new_interactions = []
        changed_interactions = []
        unchanged_interactions = []
        unidentified_interactions = []

        for interaction in incoming_interactions:

            item = dict(interaction)

            identity = item.get("canonical_identity")

            if not identity:
                unidentified_interactions.append(item)
                continue

            item["content_hash"] = (
                self.calculate_content_hash(item)
            )

            existing = stored_map.get(identity)

            if existing is None:
                new_interactions.append(item)
                continue

            incoming_timestamp = self.normalize_timestamp(
                item.get("timestamp")
            )

            existing_timestamp = self.normalize_timestamp(
                existing.get("interaction_timestamp")
            )

            incoming_origins = set(
                item.get("history_origins") or []
            )

            existing_origins = set(
                existing.get("history_origins") or []
            )

            content_changed = (
                existing.get("content_hash")
                != item["content_hash"]
            )

            timestamp_changed = (
                incoming_timestamp != existing_timestamp
            )

            timestamp_basis_changed = (
                item.get("timestamp_basis")
                != existing.get("timestamp_basis")
            )

            provenance_changed = (
                not incoming_origins.issubset(
                    existing_origins
                )
            )

            if (
                content_changed
                or timestamp_changed
                or timestamp_basis_changed
                or provenance_changed
                or existing.get("interest_profile_id") is None
            ):

                item["existing_interaction_id"] = existing["id"]

                item["existing_profile_id"] = existing.get(
                    "interest_profile_id"
                )

                item["content_changed"] = content_changed

                changed_interactions.append(item)

            else:
                unchanged_interactions.append(item)

        return {
            "new_interactions": new_interactions,

            "changed_interactions": changed_interactions,

            "unchanged_interactions": unchanged_interactions,

            "unidentified_interactions": unidentified_interactions,

            "summary": {
                "incoming_count": len(incoming_interactions),
                "stored_count": len(stored_interactions),
                "new_count": len(new_interactions),
                "changed_count": len(changed_interactions),
                "unchanged_count": len(unchanged_interactions),
                "unidentified_count": len(
                    unidentified_interactions
                )
            }
        }

    # ==========================================
    # 6. CREATE OR UPDATE PROCESSED INTERACTION
    # ==========================================

    def upsert_interaction(
        self,
        cursor,
        user_identifier,
        interaction
    ):

        self.validate_user_identifier(user_identifier)

        identity = interaction.get("canonical_identity")

        if not identity:
            raise ValueError(
                "Canonical interaction identity is required."
            )

        source = interaction.get("source")

        if source not in ("reddit", "youtube"):
            raise ValueError("Unsupported interaction source.")

        timestamp = self.normalize_timestamp(
            interaction.get("timestamp")
        )

        content_hash = self.calculate_content_hash(
            interaction
        )

        origins = interaction.get("history_origins") or []

        cursor.execute(
            """
            INSERT INTO processed_interactions (
                user_identifier,
                canonical_identity,
                source,
                title,
                content,
                url,
                interaction_timestamp,
                timestamp_basis,
                history_origins,
                content_hash
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
            ON CONFLICT (
                user_identifier,
                canonical_identity
            )
            DO UPDATE SET
                title = EXCLUDED.title,
                content = EXCLUDED.content,
                url = EXCLUDED.url,

                interaction_timestamp = CASE
                    WHEN EXCLUDED.interaction_timestamp IS NULL
                    THEN processed_interactions.interaction_timestamp
                    ELSE EXCLUDED.interaction_timestamp
                END,

                timestamp_basis = CASE
                    WHEN EXCLUDED.interaction_timestamp IS NULL
                    THEN processed_interactions.timestamp_basis
                    ELSE EXCLUDED.timestamp_basis
                END,

                history_origins = (
                    SELECT COALESCE(
                        jsonb_agg(DISTINCT origin),
                        '[]'::jsonb
                    )
                    FROM jsonb_array_elements(
                        processed_interactions.history_origins
                        || EXCLUDED.history_origins
                    ) AS origins(origin)
                ),

                content_hash = EXCLUDED.content_hash,
                processed_at = NOW()

            RETURNING id
            """,
            (
                user_identifier,
                identity,
                source,
                interaction.get("title") or "",
                interaction.get("content") or "",
                interaction.get("url") or "",
                timestamp,
                interaction.get("timestamp_basis"),
                Json(origins),
                content_hash
            )
        )

        return cursor.fetchone()["id"]

    # ==========================================
    # 7. CREATE NEW INTEREST PROFILE
    # ==========================================

    def create_profile(
        self,
        cursor,
        user_identifier,
        topic,
        keywords=None,
        embedding=None,
        embedding_model=None,
        sources=None
    ):

        self.validate_user_identifier(user_identifier)

        if not topic or not str(topic).strip():
            raise ValueError("Interest topic is required.")

        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        cursor.execute(
            """
            INSERT INTO user_interest_profiles (
                user_identifier,
                topic,
                keywords,
                embedding,
                embedding_model,
                sources,
                status
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, 'emerging'
            )
            RETURNING id
            """,
            (
                user_identifier,
                str(topic).strip(),
                Json(keywords or []),
                Json(embedding) if embedding is not None else None,
                embedding_model,
                Json(sources or [])
            )
        )

        return cursor.fetchone()["id"]

    # ==========================================
    # 8. UPDATE EXISTING INTEREST PROFILE
    # ==========================================

    def update_profile(
        self,
        cursor,
        user_identifier,
        profile_id,
        profile
    ):

        self.validate_user_identifier(user_identifier)

        embedding = profile.get("embedding")

        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        cursor.execute(
            """
            UPDATE user_interest_profiles
            SET
                topic = %s,
                keywords = %s,
                embedding = %s,
                embedding_model = %s,
                interaction_count = %s,
                recent_count = %s,
                long_term_count = %s,
                historical_count = %s,
                unknown_count = %s,
                preference_score = %s,
                sources = %s,
                status = %s,
                last_interaction_at = %s,
                updated_at = NOW()
            WHERE user_identifier = %s
                AND id = %s
            """,
            (
                profile["topic"],
                Json(profile.get("keywords") or []),
                Json(embedding) if embedding is not None else None,
                profile.get("embedding_model"),
                int(profile.get("interaction_count", 0)),
                int(profile.get("recent_count", 0)),
                int(profile.get("long_term_count", 0)),
                int(profile.get("historical_count", 0)),
                int(profile.get("unknown_count", 0)),
                float(profile.get("preference_score", 0)),
                Json(profile.get("sources") or []),
                profile.get("status", "active"),
                self.normalize_timestamp(
                    profile.get("last_interaction_at")
                ),
                user_identifier,
                profile_id
            )
        )

        if cursor.rowcount != 1:
            raise ValueError("Interest profile not found.")

    # ==========================================
    # 9. ASSIGN INTERACTION TO INTEREST PROFILE
    # ==========================================

    def assign_interaction(
        self,
        cursor,
        user_identifier,
        profile_id,
        interaction_id,
        similarity_score=None
    ):

        self.validate_user_identifier(user_identifier)

        if similarity_score is not None:
            similarity_score = float(similarity_score)

            if not -1 <= similarity_score <= 1:
                raise ValueError("Invalid similarity score.")

        cursor.execute(
            """
            INSERT INTO interest_profile_interactions (
                user_identifier,
                interest_profile_id,
                processed_interaction_id,
                similarity_score
            )
            VALUES (%s, %s, %s, %s)

            ON CONFLICT (
                user_identifier,
                processed_interaction_id
            )

            DO UPDATE SET
                interest_profile_id =
                    EXCLUDED.interest_profile_id,

                similarity_score =
                    EXCLUDED.similarity_score,

                assigned_at = NOW()
            """,
            (
                user_identifier,
                profile_id,
                interaction_id,
                similarity_score
            )
        )

    # ==========================================
    # 10. LOAD INTERACTIONS FOR A PROFILE
    # ==========================================

    def load_profile_interactions(
        self,
        cursor,
        user_identifier,
        profile_id
    ):

        self.validate_user_identifier(user_identifier)

        cursor.execute(
            """
            SELECT
                p.*,
                a.similarity_score
            FROM interest_profile_interactions a

            JOIN processed_interactions p
                ON a.user_identifier = p.user_identifier
                AND a.processed_interaction_id = p.id

            WHERE a.user_identifier = %s
                AND a.interest_profile_id = %s

            ORDER BY
                p.interaction_timestamp DESC NULLS LAST,
                p.id ASC
            """,
            (
                user_identifier,
                profile_id
            )
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    # ==========================================
    # 11. LOAD PERSISTENT USER STATE
    # ==========================================

    def load_user_state(self, user_identifier):

        with self.transaction(user_identifier) as cursor:

            profiles = self.load_profiles(
                cursor,
                user_identifier
            )

            interactions = self.load_processed_interactions(
                cursor,
                user_identifier
            )

            assigned_count = sum(
                item.get("interest_profile_id") is not None
                for item in interactions
            )

            return {
                "profiles": profiles,

                "interactions": interactions,

                "summary": {
                    "status": "success",

                    "profile_count": len(profiles),

                    "processed_interaction_count": len(
                        interactions
                    ),

                    "assigned_interaction_count": assigned_count,

                    "unassigned_interaction_count": (
                        len(interactions) - assigned_count
                    ),

                    "active_profile_count": sum(
                        profile.get("status") == "active"
                        for profile in profiles
                    ),

                    "emerging_profile_count": sum(
                        profile.get("status") == "emerging"
                        for profile in profiles
                    ),

                    "declining_profile_count": sum(
                        profile.get("status") == "declining"
                        for profile in profiles
                    ),

                    "inactive_profile_count": sum(
                        profile.get("status") == "inactive"
                        for profile in profiles
                    )
                }
            }
