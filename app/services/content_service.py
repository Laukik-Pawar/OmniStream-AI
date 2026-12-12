import hashlib
import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import redis
from googleapiclient.errors import HttpError

from googleapiclient.discovery import build

from app.services.recommendation_engine import canonical_url

logger = logging.getLogger(__name__)


class ContentService:
    """Google Custom Search adapter with consistent, safe result normalization."""

    def __init__(self, user_identifier=None):
        self.user_identifier = user_identifier
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cse_id = os.getenv("GOOGLE_CSE_ID")
        self.service = None

        if self.api_key and self.cse_id:
            try:
                self.service = build(
                    "customsearch",
                    "v1",
                    developerKey=self.api_key,
                    cache_discovery=False,
                )
            except Exception:
                logger.warning("Failed to initialize Custom Search Service")
        else:
            logger.warning("Google API credentials missing. Search will be disabled.")

    def _quota(self):
        now = datetime.now(ZoneInfo("America/Los_Angeles"))
        tomorrow = (now + timedelta(days=1)).date()
        reset = datetime.combine(tomorrow, datetime.min.time(), tzinfo=now.tzinfo)
        ttl = max(1, int(reset.timestamp() - now.timestamp()) + 1)
        client = redis.Redis.from_url(os.getenv("SEARCH_QUOTA_REDIS_URL", "redis://redis:6379/0"), socket_timeout=2, socket_connect_timeout=2)
        key = "omnistream:cse:global:" + now.date().isoformat()
        return client, key, ttl

    def _account_daily_limit(self, global_limit, maximum, day):
        """Divide budget among connected accounts; rotate remainder by day."""
        if os.getenv("ENABLE_DYNAMIC_SEARCH_QUOTA", "false").lower() != "true":
            return maximum

        from contextlib import closing
        from datetime import date
        import psycopg2

        if not self.user_identifier:
            return 0
        with closing(psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=3)) as conn:
            conn.set_session(readonly=True)
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT DISTINCT user_identifier
                    FROM user_oauth_tokens
                    WHERE reddit_token IS NOT NULL
                      AND lower(user_identifier) <> 'youtube_user'
                    ORDER BY user_identifier
                """)
                accounts = [row[0] for row in cursor.fetchall()]
        if self.user_identifier not in accounts:
            return 0
        count = len(accounts)
        base, remainder = divmod(global_limit, count)
        start = (date.fromisoformat(day).toordinal() * max(1, remainder)) % count
        position = (accounts.index(self.user_identifier) - start) % count
        return min(maximum, base + int(position < remainder))

    def scrape_content(self, search_term, num_results=5, start=1):
        """Return only unique HTTP(S) results; an unavailable search returns []."""
        if not self.service or not isinstance(search_term, str) or not search_term.strip():
            return []

        try:
            client, key, ttl = self._quota()
            limit = max(0, min(90, int(os.getenv("GOOGLE_CSE_DAILY_BUDGET", "90"))))
            user_limit = max(0, min(limit, int(os.getenv("GOOGLE_CSE_PER_USER_DAILY_BUDGET", "20"))))
            user_limit = self._account_daily_limit(limit, user_limit, key.rsplit(":", 1)[-1])
            account = self.user_identifier or "unattributed"
            user_key = key + ":user:" + hashlib.sha256(account.encode("utf-8")).hexdigest()
            allowed = client.eval("""
                if redis.call('EXISTS', KEYS[2]) == 1 then return 0 end
                local n = tonumber(redis.call('GET', KEYS[1]) or '0')
                if n >= tonumber(ARGV[1]) then return 0 end
                local u = tonumber(redis.call('GET', KEYS[3]) or '0')
                if u >= tonumber(ARGV[3]) then return 0 end
                redis.call('INCR', KEYS[3])
                redis.call('EXPIRE', KEYS[3], ARGV[2])
                redis.call('INCR', KEYS[1])
                redis.call('EXPIRE', KEYS[1], ARGV[2])
                return 1
            """, 3, key, key + ":blocked", user_key, limit, ttl, user_limit)
            if not allowed:
                logger.info("Google Search budget unavailable")
                return []
        except Exception:
            logger.warning("Google Search quota guard unavailable; search skipped")
            return []

        try:
            response = self.service.cse().list(
                q=search_term.strip(),
                cx=self.cse_id,
                num=max(1, min(int(num_results), 10)),
                start=max(1, int(start)),
                safe="active",
            ).execute()
        except HttpError as exc:
            status = getattr(exc.resp, "status", None)
            if status in (403, 429):
                try:
                    client.set(key + ":blocked", "1", ex=ttl)
                except redis.RedisError:
                    logger.warning("Unable to persist Google Search block")
            logger.warning("Google Search request failed (HTTP %s)", status)
            return []
        except Exception:
            logger.warning("Google Search request failed")
            return []

        results = []
        seen = set()
        for item in response.get("items", []):
            url = item.get("link")
            normalized_url = canonical_url(url)
            if not normalized_url or normalized_url in seen:
                continue
            seen.add(normalized_url)

            pagemap = item.get("pagemap") or {}
            image_url = ""
            for image_type in ("cse_thumbnail", "cse_image"):
                images = pagemap.get(image_type) or []
                if images and isinstance(images[0], dict):
                    candidate_image = images[0].get("src", "")
                    if canonical_url(candidate_image):
                        image_url = candidate_image
                        break

            results.append({
                "title": item.get("title") or "Untitled result",
                "link": url,
                "url": url,
                "snippet": item.get("snippet") or "",
                "source_domain": item.get("displayLink") or "Web",
                "image_url": image_url,
            })
        return results
