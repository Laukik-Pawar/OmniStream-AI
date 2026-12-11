
import os
import logging

from contextlib import closing
from datetime import datetime, timezone, timedelta

import psycopg2
from psycopg2.extras import RealDictCursor


logger = logging.getLogger(__name__)

DEFAULT_LIMIT_PER_SOURCE = 100
MAX_LIMIT_PER_SOURCE = 250

RECENT_DAYS = 7
HISTORY_DAYS = 30

SUPPORTED_SOURCES = ("reddit", "youtube")


class HistoricalInteractionService:

    def __init__(self):
        self.db_url = os.environ.get("DATABASE_URL")

    def _get_connection(self):
        if not self.db_url:
            raise ValueError(
                "DATABASE_URL environment variable is missing."
            )

        return psycopg2.connect(self.db_url)

    @staticmethod
    def _normalize_timestamp(value):

        if not isinstance(value, datetime):
            return None

        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)

        return value.astimezone(timezone.utc)

    @staticmethod
    def _validate_user_identifier(user_identifier):

        if not isinstance(user_identifier, str):
            raise ValueError("Invalid user identifier.")

        if not user_identifier.strip():
            raise ValueError("User identifier is required.")

        if user_identifier.strip().lower() == "youtube_user":
            raise ValueError(
                "Historical retrieval is disabled for "
                "the shared YouTube identity."
            )

    def _normalize_record(self, row):

        source = str(row.get("source") or "").lower()

        timestamp = self._normalize_timestamp(
            row.get("timestamp")
        )

        return {
            "source": source,

            "type": (
                "Submission"
                if source == "reddit"
                else "Video"
            ),

            "title": row.get("title") or "",

            "content": row.get("content") or "",

            "url": row.get("url") or "",

            "timestamp": (
                timestamp.isoformat()
                if timestamp is not None
                else None
            ),

            "time_block": row.get("time_block"),

            "ml_genre": row.get("ml_genre"),

            "signal": (
                "upvoted"
                if source == "reddit"
                else "liked"
            ),

            "history_origin": "database",

            "timestamp_basis": "stored_timestamp_proxy"
        }

    def _build_summary(self, interactions):

        now = datetime.now(timezone.utc)

        recent_cutoff = now - timedelta(
            days=RECENT_DAYS
        )

        history_cutoff = now - timedelta(
            days=HISTORY_DAYS
        )

        summary = {
            "status": "success",
            "total_interactions": len(interactions),
            "reddit_count": 0,
            "youtube_count": 0,
            "recent_7_days": 0,
            "previous_8_to_30_days": 0,
            "total_last_30_days": 0,
            "older_than_30_days": 0,
            "missing_timestamps": 0,
            "future_timestamps": 0,
            "timestamp_basis": "stored_timestamp_proxy"
        }

        for item in interactions:

            source = item.get("source")

            if source == "reddit":
                summary["reddit_count"] += 1

            elif source == "youtube":
                summary["youtube_count"] += 1

            raw_timestamp = item.get("timestamp")

            if not raw_timestamp:
                summary["missing_timestamps"] += 1
                continue

            try:
                timestamp = datetime.fromisoformat(
                    raw_timestamp.replace("Z", "+00:00")
                )

                timestamp = self._normalize_timestamp(
                    timestamp
                )

            except (ValueError, TypeError):
                summary["missing_timestamps"] += 1
                continue

            if timestamp > now:

                summary["future_timestamps"] += 1

            elif timestamp >= recent_cutoff:

                summary["recent_7_days"] += 1
                summary["total_last_30_days"] += 1

            elif timestamp >= history_cutoff:

                summary["previous_8_to_30_days"] += 1
                summary["total_last_30_days"] += 1

            else:

                summary["older_than_30_days"] += 1

        return summary

    def fetch_history(
        self,
        user_identifier,
        limit_per_source=DEFAULT_LIMIT_PER_SOURCE
    ):

        self._validate_user_identifier(
            user_identifier
        )

        limit_per_source = max(
            1,
            min(
                int(limit_per_source),
                MAX_LIMIT_PER_SOURCE
            )
        )

        query = """
            SELECT
                source,
                title,
                content,
                url,
                timestamp,
                time_block,
                ml_genre

            FROM item_mappings

            WHERE user_identifier = %s
              AND LOWER(source) = %s

            ORDER BY timestamp DESC NULLS LAST,
                     url ASC

            LIMIT %s;
        """

        interactions = []

        try:

            with closing(self._get_connection()) as conn:

                conn.set_session(readonly=True)

                with conn.cursor(
                    cursor_factory=RealDictCursor
                ) as cursor:

                    for source in SUPPORTED_SOURCES:

                        cursor.execute(
                            query,
                            (
                                user_identifier,
                                source,
                                limit_per_source
                            )
                        )

                        rows = cursor.fetchall()

                        for row in rows:

                            interactions.append(
                                self._normalize_record(row)
                            )

            interactions.sort(
                key=lambda item: (
                    item.get("timestamp") or ""
                ),
                reverse=True
            )

            summary = self._build_summary(
                interactions
            )

            summary["limit_per_source"] = (
                limit_per_source
            )

            return {
                "interactions": interactions,
                "summary": summary
            }

        except psycopg2.Error:

            logger.exception(
                "Failed to retrieve historical interactions."
            )

            summary = self._build_summary([])

            summary["status"] = "database_error"

            return {
                "interactions": [],
                "summary": summary
            }


    def fetch_verified_history(self, user_identifier, limit_per_source=100, youtube_account_id=None):
        self._validate_user_identifier(user_identifier)
        limit = max(1, min(int(limit_per_source), 250))
        interactions = []
        with closing(self._get_connection()) as conn:
            conn.set_session(readonly=True)
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                for source in SUPPORTED_SOURCES:
                    if source == "youtube" and not youtube_account_id:
                        continue
                    account_id = youtube_account_id if source == "youtube" else ""
                    cursor.execute("""
                        SELECT source, title, content, url, timestamp,
                               time_block, ml_genre, timestamp_basis, platform_item_id, post_created_at
                        FROM verified_interactions
                        WHERE user_identifier = %s AND source = %s AND platform_account_id = %s
                        ORDER BY timestamp DESC NULLS LAST, url
                        LIMIT %s
                    """, (user_identifier, source, account_id, limit))
                    for row in cursor.fetchall():
                        item = self._normalize_record(row)
                        item["timestamp_basis"] = row.get("timestamp_basis") or "stored_timestamp_proxy"
                        if source == "reddit":
                            item["post_id"] = row.get("platform_item_id")
                            if item["timestamp_basis"] != "first_seen_proxy":
                                item["timestamp"] = None
                        interactions.append(item)
        return {"interactions": interactions, "summary": self._build_summary(interactions)}

    def store_verified_history(self, user_identifier, interactions, youtube_account_id=None):
        self._validate_user_identifier(user_identifier)
        with closing(self._get_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    for item in interactions:
                        if item.get("history_origin") != "live" or item.get("source") not in SUPPORTED_SOURCES or not item.get("url"):
                            continue
                        if item["source"] == "reddit":
                            continue  # Lambda owns Reddit detection timestamps.
                        if item["source"] == "youtube" and not youtube_account_id:
                            continue
                        account_id = youtube_account_id if item["source"] == "youtube" else ""
                        timestamp = item.get("timestamp")
                        if isinstance(timestamp, str):
                            try:
                                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                            except ValueError:
                                timestamp = None
                        timestamp = self._normalize_timestamp(timestamp)
                        cursor.execute("""
                            INSERT INTO verified_interactions
                            (user_identifier, source, platform_account_id, url, title, content, timestamp, timestamp_basis, ml_genre)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                            ON CONFLICT (user_identifier, source, platform_account_id, url) DO UPDATE SET
                                title = EXCLUDED.title, content = EXCLUDED.content,
                                timestamp = COALESCE(EXCLUDED.timestamp, verified_interactions.timestamp),
                                timestamp_basis = COALESCE(EXCLUDED.timestamp_basis, verified_interactions.timestamp_basis),
                                ml_genre = COALESCE(EXCLUDED.ml_genre, verified_interactions.ml_genre),
                                verified_at = NOW()
                        """, (user_identifier, item["source"], account_id, item["url"], item.get("title"), item.get("content"), timestamp, item.get("timestamp_basis"), item.get("native_genre")))
