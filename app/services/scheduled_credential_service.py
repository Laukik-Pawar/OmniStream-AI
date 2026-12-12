
import os
import logging

from contextlib import closing

import psycopg2
import praw

from psycopg2.extras import RealDictCursor


logger = logging.getLogger(__name__)


class ScheduledCredentialService:

    def __init__(self):

        self.database_url = os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError("DATABASE_URL is not configured")

    # ==========================================
    # 1. Validate scheduled execution
    # ==========================================

    @staticmethod
    def authorized_users():
        if os.getenv("ENABLE_DATABASE_SCHEDULED_ENROLLMENT", "false").lower() == "true":
            with closing(psycopg2.connect(os.environ["DATABASE_URL"])) as conn:
                conn.set_session(readonly=True)
                with conn.cursor() as cursor:
                    cursor.execute("""
                        SELECT p.user_identifier
                        FROM recommendation_schedule_preferences p
                        JOIN user_oauth_tokens t
                          ON t.user_identifier = p.user_identifier
                        WHERE p.enabled = TRUE
                          AND t.reddit_token IS NOT NULL
                          AND lower(p.user_identifier) <> 'youtube_user'
                          AND NOT EXISTS (
                              SELECT 1 FROM account_deletion_requests d
                              WHERE d.user_identifier = p.user_identifier
                          )
                        ORDER BY p.user_identifier
                    """)
                    return [row[0] for row in cursor.fetchall()]
        configured = os.getenv("SCHEDULED_RECOMMENDATION_USERS", "").strip()
        if not configured:
            configured = os.getenv("PERSISTENT_INTEREST_TEST_USER", "")
        return list(dict.fromkeys(
            name.strip() for name in configured.split(",")
            if name.strip() and name.strip().lower() != "youtube_user"
        ))

    @staticmethod
    def validate_configuration(user_identifier):

        scheduler_enabled = (
            os.getenv(
                "ENABLE_SCHEDULED_RECOMMENDATIONS",
                "false"
            ).lower() == "true"
        )

        storage_enabled = (
            os.getenv(
                "ENABLE_RECOMMENDATION_STORAGE",
                "false"
            ).lower() == "true"
        )

        verified_account = (
            os.getenv(
                "SCHEDULED_ACCOUNT_VERIFIED",
                "false"
            ).lower() == "true"
        )

        allowed_user = os.getenv(
            "PERSISTENT_INTEREST_TEST_USER",
            ""
        ).strip()

        if not scheduler_enabled:
            raise PermissionError(
                "Scheduled execution is disabled"
            )

        if not storage_enabled:
            raise PermissionError(
                "Recommendation storage is disabled"
            )

        if not verified_account:
            raise PermissionError(
                "Account ownership has not been verified"
            )

        if (
            not isinstance(user_identifier, str)
            or user_identifier not in ScheduledCredentialService.authorized_users()
            or user_identifier.lower() == "youtube_user"
        ):
            raise PermissionError(
                "Account is not authorized for scheduled execution"
            )

    # ==========================================
    # 2. Load stored credentials
    # ==========================================

    def load_stored_credentials(
        self,
        user_identifier
    ):

        self.validate_configuration(
            user_identifier
        )

        with closing(
            psycopg2.connect(self.database_url)
        ) as conn:

            conn.set_session(readonly=True)

            with conn.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                cursor.execute(
                    """
                    SELECT
                        user_identifier,
                        reddit_token,
                        youtube_token
                    FROM user_oauth_tokens
                    WHERE user_identifier = %s
                    AND NOT EXISTS (
                        SELECT 1 FROM account_deletion_requests d
                        WHERE d.user_identifier = user_oauth_tokens.user_identifier
                    )
                    LIMIT 1
                    """,
                    (user_identifier,)
                )

                row = cursor.fetchone()

        if not row:

            raise ValueError(
                "No stored credentials found"
            )

        return dict(row)

    # ==========================================
    # 3. Validate Reddit credentials
    # ==========================================

    @staticmethod
    def validate_reddit_credentials(
        credentials,
        user_identifier
    ):

        if not isinstance(credentials, dict):

            raise ValueError(
                "Reddit credentials are missing"
            )

        username = (
            credentials.get("username")
            or credentials.get("reddit_username")
        )

        refresh_token = credentials.get(
            "refresh_token"
        )

        if username != user_identifier:

            raise PermissionError(
                "Stored Reddit identity mismatch"
            )

        if (
            not isinstance(refresh_token, str)
            or not refresh_token.strip()
        ):

            raise ValueError(
                "Reddit refresh token is missing"
            )

        return {
            "username": username,
            "refresh_token": refresh_token
        }

    # ==========================================
    # 4. Verify Reddit account ownership
    # ==========================================

    @staticmethod
    def verify_reddit_account(
        credentials,
        user_identifier
    ):

        client_id = os.getenv("REDDIT_CLIENT_ID")
        client_secret = os.getenv("REDDIT_CLIENT_SECRET")

        if not client_id or not client_secret:

            raise ValueError(
                "Reddit OAuth configuration is missing"
            )

        try:

            with praw.Reddit(
                client_id=client_id,
                client_secret=client_secret,
                refresh_token=credentials["refresh_token"],
                user_agent="web:omnistream-ai:v1.0"
            ) as reddit:

                account = reddit.user.me()

                actual_username = (
                    account.name if account else None
                )

        except Exception:

            raise RuntimeError(
                "Unable to verify Reddit account"
            ) from None

        if actual_username != user_identifier:

            raise PermissionError(
                "Reddit token ownership mismatch"
            )

    # ==========================================
    # 5. Prepare scheduled execution credentials
    # ==========================================

    def load_credentials(
        self,
        user_identifier
    ):

        row = self.load_stored_credentials(
            user_identifier
        )

        reddit_credentials = (
            self.validate_reddit_credentials(
                credentials=row.get("reddit_token"),
                user_identifier=user_identifier
            )
        )

        self.verify_reddit_account(
            credentials=reddit_credentials,
            user_identifier=user_identifier
        )

        youtube_credentials = None
        if os.getenv("ENABLE_SCHEDULED_YOUTUBE", "false").lower() == "true":
            token = row.get("youtube_token")
            if isinstance(token, dict) and all(
                isinstance(token.get(key), str) and token[key].strip()
                for key in ("channel_id", "refresh_token", "client_id", "client_secret")
            ) and token.get("token_uri") == "https://oauth2.googleapis.com/token":
                from google.oauth2.credentials import Credentials
                from google.auth.transport.requests import Request
                try:
                    creds = Credentials(
                        token=None,
                        refresh_token=token["refresh_token"],
                        token_uri=token["token_uri"],
                        client_id=token["client_id"],
                        client_secret=token["client_secret"],
                        scopes=["https://www.googleapis.com/auth/youtube.readonly"]
                    )
                    creds.refresh(Request())
                    youtube_credentials = dict(token, token=creds.token)
                except Exception:
                    logger.warning("Scheduled YouTube refresh failed; continuing with Reddit")
            else:
                logger.info("Scheduled YouTube requires verified channel linking")

        logger.info(
            "Scheduled Reddit credential verification completed"
        )

        return {
            "user_identifier": user_identifier,
            "reddit_credentials": reddit_credentials,
            "youtube_credentials": youtube_credentials
        }
