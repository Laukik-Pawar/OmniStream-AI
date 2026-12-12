
import os
import logging
import json
import math

from contextlib import contextmanager
from urllib.parse import urlsplit

import psycopg2

from psycopg2.extras import RealDictCursor, Json


logger = logging.getLogger(__name__)

DEFAULT_STALE_TIMEOUT_MINUTES = 120
DEFAULT_RETENTION_DAYS = 30
DEFAULT_PROTECTED_RUNS = 5


class RecommendationStorageService:

    def __init__(self):

        self.database_url = os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError("DATABASE_URL is not set")

    # ==========================================
    # 1. Database transaction
    # ==========================================

    @contextmanager
    def transaction(self):

        conn = psycopg2.connect(self.database_url)

        try:

            with conn.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                yield cursor

            conn.commit()

        except Exception:

            conn.rollback()
            raise

        finally:

            conn.close()

    # ==========================================
    # 2. Validation helpers
    # ==========================================

    @staticmethod
    def validate_user(user_identifier):

        if (
            not isinstance(user_identifier, str)
            or not user_identifier.strip()
            or user_identifier.strip().lower() == "youtube_user"
        ):

            raise ValueError("Invalid user identifier")

    @staticmethod
    def normalize_score(value):

        try:

            value = float(value)

            return value if math.isfinite(value) else None

        except (TypeError, ValueError, OverflowError):

            return None

    @staticmethod
    def json_value(value):

        return Json(
            value,
            dumps=lambda obj: json.dumps(
                obj,
                ensure_ascii=False,
                allow_nan=False
            )
        )

    @staticmethod
    def valid_url(value):

        if not isinstance(value, str):
            return False

        try:

            parsed = urlsplit(value)

            return (
                parsed.scheme.lower() in ("http", "https")
                and bool(parsed.hostname)
                and not parsed.username
                and not parsed.password
            )

        except ValueError:

            return False

    # ==========================================
    # 3. Start recommendation generation
    # ==========================================

    def start_run(
        self,
        user_identifier,
        trigger_type="manual"
    ):

        self.validate_user(user_identifier)

        if trigger_type not in ("manual", "scheduled"):
            raise ValueError("Invalid trigger type")

        with self.transaction() as cursor:

            cursor.execute(
                """
                INSERT INTO recommendation_runs (
                    user_identifier,
                    trigger_type,
                    status
                )
                VALUES (%s, %s, 'running')

                ON CONFLICT (user_identifier)
                WHERE status = 'running'
                DO NOTHING

                RETURNING id
                """,
                (
                    user_identifier,
                    trigger_type
                )
            )

            row = cursor.fetchone()

            if not row:

                return {
                    "status": "already_running",
                    "run_id": None
                }

            return {
                "status": "running",
                "run_id": row["id"]
            }

    # ==========================================
    # 4. Prepare recommendations for storage
    # ==========================================

    def prepare_recommendations(
        self,
        recommendations
    ):

        prepared = []
        seen = set()

        for item in recommendations or []:

            if not isinstance(item, dict):
                continue

            identity = item.get("canonical_identity")
            title = item.get("title")
            url = item.get("url")

            if (
                not isinstance(identity, str)
                or not identity.strip()
                or not isinstance(title, str)
                or not title.strip()
                or not self.valid_url(url)
            ):
                continue

            identity = identity.strip()

            if identity in seen:
                continue

            seen.add(identity)

            interests = item.get("interests")

            if not isinstance(interests, list):
                interests = []

            metadata = {
                "search_rank": item.get("search_rank"),
                "retrieval_method": item.get("retrieval_method"),
                "original_final_score": self.normalize_score(
                    item.get("original_final_score")
                ),
                "freshness_adjustment": self.normalize_score(
                    item.get("freshness_adjustment")
                ),
                "language_adjustment": self.normalize_score(
                    item.get("language_adjustment")
                ),
                "language_status": item.get("language_status"),
                "requested_language": item.get("requested_language"),
                "publication_date": item.get("publication_date"),
                "publication_date_source": item.get(
                    "publication_date_source"
                ),
                "group_id": item.get("group_id")
            }

            prepared.append({

                "canonical_identity": identity,

                "title": title.strip(),

                "url": url,

                "snippet": item.get("snippet"),

                "image_url": (
                    item.get("image_url")
                    if self.valid_url(item.get("image_url"))
                    else None
                ),

                "source_domain": item.get("source_domain"),

                "matched_query": item.get("matched_query"),

                "topic": item.get("topic"),

                "interests": interests,

                "personalized_rank": len(prepared) + 1,

                "preference_score": self.normalize_score(
                    item.get("preference_score")
                ),

                "semantic_score": self.normalize_score(
                    item.get("semantic_score")
                ),

                "final_score": self.normalize_score(
                    item.get("final_score")
                ),

                "metadata": metadata
            })

        return prepared

    # ==========================================
    # 5. Atomically publish a completed feed
    # ==========================================

    def complete_run(
        self,
        user_identifier,
        run_id,
        recommendations,
        personalization_mode="stateless",
        interaction_count=0,
        profile_count=0,
        query_count=0,
        diagnostics=None,
        status="success"
    ):

        self.validate_user(user_identifier)

        if status not in ("success", "partial_success"):
            raise ValueError("Invalid completion status")

        prepared = self.prepare_recommendations(
            recommendations
        )

        diagnostics = dict(diagnostics or {})

        diagnostics["storage_summary"] = {
            "received_count": len(recommendations or []),
            "stored_count": len(prepared),
            "discarded_count": (
                len(recommendations or []) - len(prepared)
            )
        }

        if not prepared:
            status = "partial_success"

        elif len(prepared) < len(recommendations or []):
            status = "partial_success"

        with self.transaction() as cursor:

            # Lock the run before publishing.

            cursor.execute(
                """
                SELECT id, status
                FROM recommendation_runs
                WHERE user_identifier = %s
                AND id = %s
                FOR UPDATE
                """,
                (
                    user_identifier,
                    run_id
                )
            )

            run = cursor.fetchone()

            if not run:
                raise ValueError("Recommendation run not found")

            if run["status"] != "running":
                raise ValueError("Run is no longer active")

            # Store ranked recommendations.

            for item in prepared:

                cursor.execute(
                    """
                    INSERT INTO personalized_recommendations (
                        user_identifier,
                        run_id,
                        canonical_identity,
                        title,
                        url,
                        snippet,
                        image_url,
                        source_domain,
                        matched_query,
                        topic,
                        interests,
                        personalized_rank,
                        preference_score,
                        semantic_score,
                        final_score,
                        metadata
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        user_identifier,
                        run_id,
                        item["canonical_identity"],
                        item["title"],
                        item["url"],
                        item["snippet"],
                        item["image_url"],
                        item["source_domain"],
                        item["matched_query"],
                        item["topic"],
                        self.json_value(item["interests"]),
                        item["personalized_rank"],
                        item["preference_score"],
                        item["semantic_score"],
                        item["final_score"],
                        self.json_value(item["metadata"])
                    )
                )

            # Mark the run complete in the same transaction.

            cursor.execute(
                """
                UPDATE recommendation_runs
                SET
                    status = %s,
                    personalization_mode = %s,
                    interaction_count = %s,
                    profile_count = %s,
                    query_count = %s,
                    recommendation_count = %s,
                    diagnostics = %s,
                    completed_at = NOW()
                WHERE user_identifier = %s
                AND id = %s
                AND status = 'running'
                """,
                (
                    status,
                    personalization_mode,
                    interaction_count,
                    profile_count,
                    query_count,
                    len(prepared),
                    self.json_value(diagnostics),
                    user_identifier,
                    run_id
                )
            )

            if cursor.rowcount != 1:
                raise RuntimeError("Unable to complete run")

        return {
            "status": status,
            "run_id": run_id,
            "recommendation_count": len(prepared),
            "published": bool(prepared)
        }

    # ==========================================
    # 6. Mark a failed generation
    # ==========================================

    def fail_run(
        self,
        user_identifier,
        run_id,
        error_message="Recommendation generation failed",
        diagnostics=None
    ):

        self.validate_user(user_identifier)

        with self.transaction() as cursor:

            cursor.execute(
                """
                UPDATE recommendation_runs
                SET
                    status = 'failed',
                    error_message = %s,
                    diagnostics = %s,
                    completed_at = NOW()
                WHERE user_identifier = %s
                AND id = %s
                AND status = 'running'
                """,
                (
                    str(error_message)[:2000],
                    self.json_value(diagnostics or {}),
                    user_identifier,
                    run_id
                )
            )

            updated = cursor.rowcount == 1

        return {
            "status": "failed" if updated else "not_updated",
            "run_id": run_id
        }

    # ==========================================
    # 7. Retrieve latest successful feed
    # ==========================================

    def get_latest_feed(
        self,
        user_identifier,
        limit=20,
        offset=0
    ):

        self.validate_user(user_identifier)

        limit = max(1, min(int(limit), 100))
        offset = max(0, int(offset))

        with self.transaction() as cursor:
            cursor.execute("""
                SELECT * FROM recommendation_runs
                WHERE user_identifier = %s
                  AND status IN ('success', 'partial_success')
                ORDER BY completed_at DESC, id DESC
                LIMIT 1
            """, (user_identifier,))
            latest_analysis = cursor.fetchone()
            if latest_analysis:
                latest_analysis = dict(latest_analysis)
                for field in ("started_at", "completed_at"):
                    if latest_analysis.get(field):
                        latest_analysis[field] = latest_analysis[field].isoformat()


            cursor.execute(
                """
                SELECT *
                FROM recommendation_runs
                WHERE user_identifier = %s
                AND status IN (
                    'success',
                    'partial_success'
                )
                AND recommendation_count > 0
                ORDER BY completed_at DESC, id DESC
                LIMIT 1
                """,
                (user_identifier,)
            )

            run = cursor.fetchone()

            if not run:

                return {
                    "status": "no_feed",
                    "latest_analysis": latest_analysis,
                    "run": None,
                    "recommendations": [],
                    "total_count": 0,
                    "has_more": False
                }

            cursor.execute(
                """
                SELECT *
                FROM personalized_recommendations
                WHERE user_identifier = %s
                AND run_id = %s
                ORDER BY personalized_rank ASC
                LIMIT %s OFFSET %s
                """,
                (
                    user_identifier,
                    run["id"],
                    limit,
                    offset
                )
            )

            rows = cursor.fetchall()

        recommendations = []

        for row in rows:

            item = dict(row)

            metadata = item.pop("metadata", {}) or {}

            # Preserve database fields if metadata contains
            # conflicting keys.

            item = {
                **metadata,
                **item
            }

            if item.get("created_at"):

                item["created_at"] = (
                    item["created_at"].isoformat()
                )

            recommendations.append(item)

        run = dict(run)

        for field in ("started_at", "completed_at"):

            if run.get(field):
                run[field] = run[field].isoformat()

        total_count = run["recommendation_count"]

        return {
            "status": "success",
            "latest_analysis": latest_analysis,
            "run": run,
            "recommendations": recommendations,
            "total_count": total_count,
            "returned_count": len(recommendations),
            "offset": offset,
            "limit": limit,
            "has_more": (
                offset + len(recommendations) < total_count
            )
        }

    # ==========================================
    # 8. Retrieve recommendation run history
    # ==========================================

    def get_run_history(
        self,
        user_identifier,
        limit=10
    ):

        self.validate_user(user_identifier)

        limit = max(1, min(int(limit), 100))

        with self.transaction() as cursor:

            cursor.execute(
                """
                SELECT
                    id,
                    trigger_type,
                    status,
                    personalization_mode,
                    interaction_count,
                    profile_count,
                    query_count,
                    recommendation_count,
                    started_at,
                    completed_at
                FROM recommendation_runs
                WHERE user_identifier = %s
                ORDER BY started_at DESC, id DESC
                LIMIT %s
                """,
                (
                    user_identifier,
                    limit
                )
            )

            rows = cursor.fetchall()

        history = []

        for row in rows:

            item = dict(row)

            for field in ("started_at", "completed_at"):

                if item.get(field):
                    item[field] = item[field].isoformat()

            history.append(item)

        return {
            "status": "success",
            "run_count": len(history),
            "runs": history
        }

    # ==========================================
    # Recover stale recommendation runs
    # ==========================================

    def recover_stale_runs(
        self,
        user_identifier,
        timeout_minutes=DEFAULT_STALE_TIMEOUT_MINUTES
    ):

        self.validate_user(user_identifier)

        timeout_minutes = max(
            120,
            int(timeout_minutes)
        )

        with self.transaction() as cursor:

            cursor.execute(
                """
                SELECT recover_stale_recommendation_runs(
                    %s,
                    %s
                ) AS recovered_count
                """,
                (
                    user_identifier,
                    timeout_minutes
                )
            )

            row = cursor.fetchone()

            recovered_count = int(
                row["recovered_count"]
            )

        logger.info(
            "Stale recommendation runs recovered: %s",
            recovered_count
        )

        return {
            "status": "success",
            "recovered_count": recovered_count,
            "timeout_minutes": timeout_minutes
        }

    # ==========================================
    # Remove expired recommendation runs
    # ==========================================

    def cleanup_old_runs(
        self,
        user_identifier,
        retention_days=DEFAULT_RETENTION_DAYS,
        keep_successful_runs=DEFAULT_PROTECTED_RUNS
    ):

        self.validate_user(user_identifier)

        retention_days = max(
            7,
            int(retention_days)
        )

        keep_successful_runs = max(
            1,
            int(keep_successful_runs)
        )

        with self.transaction() as cursor:

            cursor.execute(
                """
                SELECT cleanup_old_recommendation_runs(
                    %s,
                    %s,
                    %s
                ) AS deleted_count
                """,
                (
                    user_identifier,
                    retention_days,
                    keep_successful_runs
                )
            )

            row = cursor.fetchone()

            deleted_count = int(
                row["deleted_count"]
            )

        logger.info(
            "Expired recommendation runs deleted: %s",
            deleted_count
        )

        return {
            "status": "success",
            "deleted_count": deleted_count,
            "retention_days": retention_days,
            "protected_successful_runs": (
                keep_successful_runs
            )
        }

    # ==========================================
    # Execute recommendation maintenance
    # ==========================================

    def run_maintenance(
        self,
        user_identifier,
        recover_stale=False
    ):

        self.validate_user(user_identifier)

        maintenance_enabled = (
            os.getenv(
                "ENABLE_RECOMMENDATION_MAINTENANCE",
                "false"
            ).lower() == "true"
        )

        storage_enabled = (
            os.getenv(
                "ENABLE_RECOMMENDATION_STORAGE",
                "false"
            ).lower() == "true"
        )

        allowed_user = os.getenv(
            "PERSISTENT_INTEREST_TEST_USER",
            ""
        ).strip()

        account_verified = (
            os.getenv(
                "SCHEDULED_ACCOUNT_VERIFIED",
                "false"
            ).lower() == "true"
        )

        history_verified = (
            os.getenv(
                "SCHEDULED_HISTORY_VERIFIED",
                "false"
            ).lower() == "true"
        )

        if (
            not maintenance_enabled
            or not storage_enabled
            or not account_verified
            or not history_verified
            or not allowed_user
            or user_identifier != allowed_user
        ):

            return {
                "status": "disabled",
                "recovered_count": 0,
                "deleted_count": 0
            }

        timeout_minutes = int(
            os.getenv(
                "RECOMMENDATION_STALE_TIMEOUT_MINUTES",
                str(DEFAULT_STALE_TIMEOUT_MINUTES)
            )
        )

        retention_days = int(
            os.getenv(
                "RECOMMENDATION_RETENTION_DAYS",
                str(DEFAULT_RETENTION_DAYS)
            )
        )

        protected_runs = int(
            os.getenv(
                "RECOMMENDATION_PROTECTED_RUNS",
                str(DEFAULT_PROTECTED_RUNS)
            )
        )

        recovery_result = {
            "status": "not_requested",
            "recovered_count": 0
        }

        cleanup_result = {
            "status": "not_requested",
            "deleted_count": 0
        }

        errors = []

        # Recovery must only be requested after
        # confirming the abandoned worker has stopped.

        if recover_stale:

            try:

                recovery_result = self.recover_stale_runs(
                    user_identifier=user_identifier,
                    timeout_minutes=timeout_minutes
                )

            except Exception:

                logger.error(
                    "Recommendation recovery failed"
                )

                recovery_result["status"] = "error"

                errors.append("recovery_failed")

        # Retention cleanup is independent of recovery.

        try:

            cleanup_result = self.cleanup_old_runs(
                user_identifier=user_identifier,
                retention_days=retention_days,
                keep_successful_runs=protected_runs
            )

        except Exception:

            logger.error(
                "Recommendation retention cleanup failed"
            )

            cleanup_result["status"] = "error"

            errors.append("cleanup_failed")

        if not errors:

            status = "success"

        elif cleanup_result["status"] == "success":

            status = "partial_success"

        elif recovery_result["status"] == "success":

            status = "partial_success"

        else:

            status = "failed"

        return {
            "status": status,
            "recovered_count": recovery_result.get(
                "recovered_count", 0
            ),
            "deleted_count": cleanup_result.get(
                "deleted_count", 0
            ),
            "recovery_summary": recovery_result,
            "cleanup_summary": cleanup_result,
            "errors": errors
        }
