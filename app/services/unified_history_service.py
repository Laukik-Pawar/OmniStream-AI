
import logging

from app.services.reddit_service import RedditService
from app.services.youtube_service import YouTubeService
from app.services.historical_interaction_service import (
    HistoricalInteractionService
)


logger = logging.getLogger(__name__)

DEFAULT_LIVE_LIMIT = 50
DEFAULT_HISTORY_LIMIT = 100


class UnifiedHistoryService:

    @staticmethod
    def _prepare_interactions(
        interactions,
        source,
        origin,
        timestamp_basis
    ):

        prepared = []

        for interaction in interactions or []:

            if not isinstance(interaction, dict):
                continue

            item = dict(interaction)

            item["source"] = source
            item["history_origin"] = origin
            item["timestamp_basis"] = timestamp_basis

            item["title"] = item.get("title") or ""
            item["content"] = item.get("content") or ""
            item["url"] = item.get("url") or ""

            prepared.append(item)

        return prepared

    def fetch_history(
        self,
        user_identifier,
        reddit_credentials,
        youtube_credentials=None,
        live_limit=DEFAULT_LIVE_LIMIT,
        history_limit=DEFAULT_HISTORY_LIMIT
    ):

        # Use the existing Reddit-first identity.
        # Authentication logic remains unchanged.

        if not isinstance(user_identifier, str):
            raise ValueError("Invalid user identifier.")

        if not user_identifier.strip():
            raise ValueError("User identifier is required.")

        if user_identifier.strip().lower() == "youtube_user":
            raise ValueError(
                "Shared YouTube identity is not supported."
            )

        if not reddit_credentials:
            raise ValueError(
                "Reddit credentials are required."
            )

        reddit_username = (
            reddit_credentials.get("username")
            or reddit_credentials.get("reddit_username")
        )

        if reddit_username != user_identifier:
            raise ValueError(
                "Reddit identity does not match user identifier."
            )

        live_limit = max(
            1,
            min(int(live_limit), 50)
        )

        history_limit = max(
            1,
            min(int(history_limit), 250)
        )

        reddit_history = []
        youtube_history = []
        database_history = []

        errors = []

        source_status = {
            "reddit_live": "not_requested",
            "youtube_live": "not_connected",
            "database": "not_requested"
        }

        # --------------------------------------
        # 1. Fetch live Reddit interactions
        # --------------------------------------

        try:

            reddit_service = RedditService(
                reddit_credentials
            )

            raw_reddit = reddit_service.fetch_history(
                limit=live_limit
            ) or []

            reddit_history = self._prepare_interactions(
                interactions=raw_reddit,
                source="reddit",
                origin="live",
                timestamp_basis="post_creation_proxy"
            )

            source_status["reddit_live"] = (
                "success"
                if reddit_history
                else "empty_or_unavailable"
            )

        except Exception:

            logger.exception(
                "Live Reddit history retrieval failed."
            )

            source_status["reddit_live"] = "error"
            errors.append("reddit_live_failed")

        # --------------------------------------
        # 2. Fetch live YouTube interactions
        # --------------------------------------

        if youtube_credentials:

            try:

                raw_youtube = (
                    YouTubeService.fetch_liked_videos(
                        youtube_credentials,
                        limit=live_limit
                    ) or []
                )

                youtube_history = (
                    self._prepare_interactions(
                        interactions=raw_youtube,
                        source="youtube",
                        origin="live",
                        timestamp_basis="playlist_added_at"
                    )
                )

                source_status["youtube_live"] = (
                    "success"
                    if youtube_history
                    else "empty"
                )

            except Exception:

                logger.exception(
                    "Live YouTube history retrieval failed."
                )

                source_status["youtube_live"] = "error"
                errors.append("youtube_live_failed")

        # --------------------------------------
        # 3. Fetch historical Neon interactions
        # --------------------------------------

        historical_summary = {}

        try:

            historical_service = (
                HistoricalInteractionService()
            )

            historical_result = (
                historical_service.fetch_history(
                    user_identifier=user_identifier,
                    limit_per_source=history_limit
                )
            )

            database_history = historical_result.get(
                "interactions", []
            )

            historical_summary = historical_result.get(
                "summary", {}
            )

            source_status["database"] = (
                historical_summary.get(
                    "status", "unknown"
                )
            )

            if source_status["database"] != "success":
                errors.append(
                    "database_history_failed"
                )

        except Exception:

            logger.exception(
                "Historical data retrieval failed."
            )

            source_status["database"] = "error"
            errors.append("database_history_failed")

        # --------------------------------------
        # 4. Merge all available interactions
        # --------------------------------------

        combined_history = (
            reddit_history
            + youtube_history
            + database_history
        )

        # Deduplication will be added in Step 24.8.

        historical_reddit_count = sum(
            1
            for item in database_history
            if item.get("source") == "reddit"
        )

        historical_youtube_count = sum(
            1
            for item in database_history
            if item.get("source") == "youtube"
        )

        if not combined_history:
            status = "no_data"

        elif errors or (
            source_status["reddit_live"]
            == "empty_or_unavailable"
        ):
            status = "partial_success"

        else:
            status = "success"

        # --------------------------------------
        # 5. Build retrieval summary
        # --------------------------------------

        summary = {
            "status": status,

            "live_reddit_count": len(
                reddit_history
            ),

            "live_youtube_count": len(
                youtube_history
            ),

            "total_live_count": (
                len(reddit_history)
                + len(youtube_history)
            ),

            "historical_reddit_count": (
                historical_reddit_count
            ),

            "historical_youtube_count": (
                historical_youtube_count
            ),

            "total_historical_count": len(
                database_history
            ),

            "combined_count": len(
                combined_history
            ),

            "reddit_count": (
                len(reddit_history)
                + historical_reddit_count
            ),

            "youtube_count": (
                len(youtube_history)
                + historical_youtube_count
            ),

            "live_limit_per_source": live_limit,

            "history_limit_per_source": (
                history_limit
            ),

            "deduplication_applied": False,

            "source_status": source_status,

            "errors": errors,

            "historical_summary": (
                historical_summary
            )
        }

        return {
            "interactions": combined_history,
            "summary": summary
        }
