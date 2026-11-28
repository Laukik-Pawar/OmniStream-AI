
import re
import hashlib
import unicodedata

from datetime import datetime, timezone
from urllib.parse import urlsplit, parse_qsl, urlencode


TRACKING_PARAMETERS = {
    "fbclid",
    "gclid",
    "igshid",
    "si",
    "feature",
    "ref",
    "ref_src"
}

TIMESTAMP_PRIORITY = {
    "playlist_added_at": 3,
    "stored_timestamp_proxy": 2,
    "post_creation_proxy": 1
}


def normalize_text(value):

    value = unicodedata.normalize(
        "NFKC", str(value or "")
    )

    return " ".join(
        value.casefold().split()
    )


def normalize_url(value):

    value = str(value or "").strip()

    if not value:
        return None

    try:

        parsed = urlsplit(value)

        if parsed.scheme.lower() not in (
            "http", "https"
        ):
            return None

        host = (parsed.hostname or "").lower()

        if not host:
            return None

        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        if port and not (
            (parsed.scheme == "https" and port == 443)
            or
            (parsed.scheme == "http" and port == 80)
        ):
            host = f"{host}:{port}"

        path = parsed.path.rstrip("/") or "/"

        query_parameters = []

        for key, val in parse_qsl(
            parsed.query,
            keep_blank_values=True
        ):

            if key.lower().startswith("utm_"):
                continue

            if key.lower() in TRACKING_PARAMETERS:
                continue

            query_parameters.append((key, val))

        query = urlencode(
            sorted(query_parameters)
        )

        canonical_url = host + path

        if query:
            canonical_url += "?" + query

        return canonical_url

    except (ValueError, TypeError):
        return None


def extract_youtube_id(url):

    try:

        parsed = urlsplit(str(url or ""))

        host = (parsed.hostname or "").lower()

        path = parsed.path.strip("/")

        video_id = None

        if host in ("youtu.be", "www.youtu.be"):

            video_id = path.split("/")[0]

        elif (
            host == "youtube.com"
            or host.endswith(".youtube.com")
        ):

            if path == "watch":

                video_id = dict(
                    parse_qsl(parsed.query)
                ).get("v")

            elif path.startswith(
                ("shorts/", "embed/", "live/")
            ):

                video_id = path.split("/")[1]

        if video_id and re.fullmatch(
            r"[A-Za-z0-9_-]{11}",
            video_id
        ):
            return video_id

    except (ValueError, TypeError):
        pass

    return None


def extract_reddit_id(item):

    post_id = item.get("post_id")

    if post_id:

        post_id = str(post_id).lower()

        if post_id.startswith("t3_"):
            post_id = post_id[3:]

        if re.fullmatch(r"[a-z0-9]+", post_id):
            return post_id

    for field in ("permalink", "url"):

        url = str(item.get(field) or "")

        if url.startswith("/r/"):
            url = "https://reddit.com" + url

        try:

            parsed = urlsplit(url)

            host = (parsed.hostname or "").lower()

            if host == "redd.it":

                post_id = parsed.path.strip("/")

                if re.fullmatch(
                    r"[a-zA-Z0-9]+", post_id
                ):
                    return post_id.lower()

            if (
                host == "reddit.com"
                or host.endswith(".reddit.com")
            ):

                match = re.search(
                    r"/comments/([a-zA-Z0-9]+)(?:/|$)",
                    parsed.path
                )

                if match:
                    return match.group(1).lower()

        except (ValueError, TypeError):
            continue

    return None


def get_interaction_identity(item):

    source = normalize_text(
        item.get("source")
    )

    url = item.get("url")

    if source == "youtube":

        video_id = extract_youtube_id(url)

        if video_id:
            return f"youtube:{video_id}"

    elif source == "reddit":

        post_id = extract_reddit_id(item)

        if post_id:
            return f"reddit:{post_id}"

    canonical_url = normalize_url(url)

    if canonical_url:

        if source == "reddit":

            # External links can be shared by
            # multiple different Reddit posts.
            title = normalize_text(item.get("title"))

            if not title:
                return None

            return (
                f"reddit:url:{canonical_url}:{title}"
            )

        return f"{source}:url:{canonical_url}"

    title = normalize_text(
        item.get("title")
    )

    content = normalize_text(
        item.get("content")
    )

    if title and content and content not in {
        "no description",
        "link post - no description"
    }:

        fingerprint = hashlib.sha256(
            f"{source}|{title}|{content}".encode(
                "utf-8"
            )
        ).hexdigest()

        return f"{source}:text:{fingerprint}"

    return None


def parse_timestamp(value):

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

        timestamp = timestamp.astimezone(
            timezone.utc
        )

        if timestamp > datetime.now(timezone.utc):
            return None

        return timestamp

    except (ValueError, TypeError, OverflowError):
        return None


def timestamp_priority(item):

    timestamp = parse_timestamp(
        item.get("timestamp")
    )

    if timestamp is None:
        return (0, 0)

    basis = item.get("timestamp_basis")

    return (
        TIMESTAMP_PRIORITY.get(basis, 1),
        timestamp.timestamp()
    )


def merge_duplicate_records(existing, incoming):

    # Prefer live metadata while preserving
    # useful fields from historical records.

    if (
        incoming.get("history_origin") == "live"
        and existing.get("history_origin") != "live"
    ):

        preferred = incoming
        secondary = existing

    else:

        preferred = existing
        secondary = incoming

    merged = dict(preferred)

    for key, value in secondary.items():

        if not merged.get(key) and value:
            merged[key] = value

    # Preserve the richer description.

    descriptions = [
        existing.get("content") or "",
        incoming.get("content") or ""
    ]

    descriptions = [
        text for text in descriptions
        if normalize_text(text) not in {
            "",
            "no description",
            "link post - no description"
        }
    ]

    if descriptions:
        merged["content"] = max(
            descriptions,
            key=len
        )

    # Prefer timestamps with stronger provenance.

    timestamp_record = max(
        (existing, incoming),
        key=timestamp_priority
    )

    merged["timestamp"] = timestamp_record.get(
        "timestamp"
    )

    merged["timestamp_basis"] = (
        timestamp_record.get("timestamp_basis")
    )

    origins = set()

    for item in (existing, incoming):

        origins.update(
            item.get("history_origins") or []
        )

        if item.get("history_origin"):
            origins.add(item["history_origin"])

    merged["history_origins"] = sorted(origins)

    merged["history_origin"] = (
        "live" if "live" in origins
        else "database"
    )

    merged["duplicate_count"] = (
        existing.get("duplicate_count", 1)
        + incoming.get("duplicate_count", 1)
    )

    return merged



def get_reddit_secondary_identity(item):

    if normalize_text(item.get("source")) != "reddit":
        return None

    canonical_url = normalize_url(
        item.get("url")
    )

    title = normalize_text(
        item.get("title")
    )

    if not canonical_url or not title:
        return None

    return f"reddit:secondary:{canonical_url}:{title}"


def deduplicate_interactions(interactions):

    records = []

    primary_index = {}
    secondary_index = {}

    removed_duplicates = 0
    invalid_records = 0
    secondary_matches = 0
    ambiguous_matches = 0

    valid_interactions = []

    for interaction in interactions or []:

        if not isinstance(interaction, dict):

            invalid_records += 1
            continue

        valid_interactions.append(
            dict(interaction)
        )

    # Process Reddit records with known IDs first.
    # This helps detect ambiguous external links.

    valid_interactions.sort(
        key=lambda item: (
            normalize_text(item.get("source"))
            == "reddit"
            and bool(extract_reddit_id(item))
        ),
        reverse=True
    )

    for item in valid_interactions:

        identity = get_interaction_identity(item)

        secondary_identity = (
            get_reddit_secondary_identity(item)
        )

        item["canonical_identity"] = identity
        item["duplicate_count"] = 1

        item["history_origins"] = (
            [item["history_origin"]]
            if item.get("history_origin")
            else []
        )

        matched_index = None

        # --------------------------------------
        # 1. Primary identity matching
        # --------------------------------------

        if identity and identity in primary_index:

            matched_index = primary_index[
                identity
            ]

        # --------------------------------------
        # 2. Secondary Reddit matching
        # --------------------------------------

        elif secondary_identity:

            candidates = secondary_index.get(
                secondary_identity,
                set()
            )

            incoming_post_id = extract_reddit_id(
                item
            )

            compatible_candidates = []

            for index in candidates:

                existing = records[index]

                existing_post_id = (
                    extract_reddit_id(existing)
                )

                # Never merge conflicting known IDs.

                if (
                    incoming_post_id
                    and existing_post_id
                    and incoming_post_id
                    != existing_post_id
                ):
                    continue

                compatible_candidates.append(
                    index
                )

            if len(compatible_candidates) == 1:

                matched_index = (
                    compatible_candidates[0]
                )

                secondary_matches += 1

            elif len(compatible_candidates) > 1:

                # Preserve ambiguous records instead
                # of risking an incorrect merge.

                ambiguous_matches += 1

        # --------------------------------------
        # 3. Merge or retain interaction
        # --------------------------------------

        if matched_index is not None:

            existing = records[matched_index]

            merged = merge_duplicate_records(
                existing,
                item
            )

            merged_identity = (
                get_interaction_identity(merged)
            )

            merged["canonical_identity"] = (
                merged_identity
            )

            records[matched_index] = merged

            removed_duplicates += 1

            index = matched_index

        else:

            index = len(records)

            records.append(item)

        # --------------------------------------
        # 4. Update identity indexes
        # --------------------------------------

        final_record = records[index]

        final_identity = (
            get_interaction_identity(final_record)
        )

        final_secondary = (
            get_reddit_secondary_identity(
                final_record
            )
        )

        if identity:

            primary_index[identity] = index

        if final_identity:

            primary_index[final_identity] = index

        for secondary_key in (
            secondary_identity,
            final_secondary
        ):

            if secondary_key:

                secondary_index.setdefault(
                    secondary_key,
                    set()
                ).add(index)

    # --------------------------------------
    # 5. Sort unique interactions
    # --------------------------------------

    unique_interactions = sorted(
        records,
        key=lambda item: (
            parse_timestamp(item.get("timestamp"))
            or datetime.min.replace(
                tzinfo=timezone.utc
            )
        ),
        reverse=True
    )

    total_input = len(interactions or [])

    unidentified_records = sum(
        not item.get("canonical_identity")
        for item in unique_interactions
    )

    # --------------------------------------
    # 6. Build diagnostic summary
    # --------------------------------------

    summary = {

        "status": "success",

        "input_count": total_input,

        "unique_count": len(
            unique_interactions
        ),

        "duplicates_removed": removed_duplicates,

        "invalid_records": invalid_records,

        "unidentified_records": (
            unidentified_records
        ),

        "reddit_count": sum(
            item.get("source") == "reddit"
            for item in unique_interactions
        ),

        "youtube_count": sum(
            item.get("source") == "youtube"
            for item in unique_interactions
        ),

        "secondary_matches": secondary_matches,

        "ambiguous_matches": ambiguous_matches,

        "live_database_overlap_count": sum(
            "live" in item.get("history_origins", [])
            and
            "database" in item.get(
                "history_origins", []
            )
            for item in unique_interactions
        ),

        "duplicate_removal_rate": round(
            removed_duplicates / total_input,
            4
        ) if total_input else 0.0
    }

    return {
        "interactions": unique_interactions,
        "summary": summary
    }
