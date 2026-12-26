# OmniStream-AI

**How can a recommendation system discover relevant, unfamiliar content when a user's interests are scattered across different platforms and change over time?**

OmniStream-AI is a personalized cross-platform content discovery application. It uses authorized Reddit and YouTube interaction history to infer interests, retrieve external content, and rank recommendations.

## The engineering problem

A person might upvote programming discussions on Reddit and like machine learning videos on YouTube, but each platform sees only part of that person's interests. Recommending articles from their combined activity introduces several challenges:

- Different platforms represent interactions differently.
- The same content can appear under different URLs or sources.
- A limited history is not always enough to build a useful interest profile.
- A failed API call or interrupted background job must not be mistaken for a successful recommendation update.
- Connected account credentials and recommendation data must stay associated with the correct user.

The aim is to make cross-platform discovery more relevant while addressing these reliability and identity constraints.

## Architecture

```mermaid
flowchart TD
    A[Authorized Reddit interactions] --> C[Unified history and deduplication]
    B[Optional authorized YouTube interactions] --> C
    C --> D[Topic groups and interest profiles]
    D --> E[Weighted search queries]
    E --> F[Google Custom Search candidates]
    F --> G[Semantic reranking]
    G --> H[Consumed-content filtering]
    H --> I[Context ranking and diversity]
    I --> J[Final recommendations]
    J --> K[Account-scoped feed storage]
    K --> L[Flask dashboard]
    M[Optional Airflow scheduler] --> C
    N[Stage-level evaluation] -.-> D
    N -.-> E
    N -.-> J
```

This diagram summarizes the personalized pipeline. Persistent interest evolution and scheduled generation are configuration-gated; the stateless pipeline remains available when persistence is disabled or unsuccessful.

## Design decisions

| Engineering challenge | Implemented approach |
|---|---|
| Merge activity from multiple sources | Normalize and deduplicate interactions, then cap the amount of history processed per run. |
| Discover topics instead of relying on exact keywords | Group interactions, extract interests, and weight preferences before generating external search queries. |
| Improve ranking beyond search order | Retrieve candidates, rerank semantically, filter previously consumed content, adjust for context, and diversify results. A ranking fallback is available if semantic processing fails. |
| Bound upstream work | Cap the personalized pipeline at five queries, ten results per query, and a configured top-K of up to 20. |
| Prevent a partially generated feed from appearing complete | Store recommendation runs in PostgreSQL, publish results and mark the run complete within one transaction, and expose the latest successful feed. |
| Keep account data associated with its owner | Validate the Reddit identity, bind the YouTube connection to it, and use Redis-backed server-side sessions. Scheduled credentials are revalidated before use. |
| Separate user requests from background refreshes | Support an optional Airflow scheduler and keep scheduled processing gated by account settings and configuration. |

## Evidence and validation

- [Recommendation engine tests](tests/test_recommendation_engine.py) cover URL validation, canonical URL deduplication, lexical ranking fallback, empty history, and the distinction between query labels and verified candidate genres.
- [GitHub Actions](https://github.com/Laukik-Pawar/OmniStream-AI/actions/runs/48991702957) reports a successful compile-and-test workflow on the main branch on December 12, 2026.
- The personalized pipeline records stage-level clustering, query and recommendation evaluation summaries, plus pipeline and evaluation latency.
- [Recommendation ranking documentation](docs/recommendation-engine.md) describes an earlier hybrid semantic/lexical ranking baseline and its untrained heuristic weights. It should not be confused with the newer multi-stage personalized pipeline.

**What this does not establish:** passing unit tests and internal evaluation summaries do not demonstrate improved user satisfaction or offline ranking quality. The next evaluation should use reviewed relevance labels, Precision@K, nDCG@K, duplicate rate and latency percentiles.

## Current status and limitations

Implemented application and experimental recommendation pipeline, with an account-identity and deployment-hardening change merged in [PR #2](https://github.com/Laukik-Pawar/OmniStream-AI/pull/2).

- Live availability depends on authorized API access, quotas, credentials and deployment configuration.
- No independent user study, end-to-end relevance benchmark, or production load test is established here.
- Persistent interest evolution is feature-gated. The available history may be insufficient; the personalized pipeline explicitly reports an empty-history error.
- The successful CI workflow is not proof of live OAuth, database migration correctness or production deployment safety. Review the release PR's outstanding deployment and verification requirements before enabling persistent or scheduled processing.

## Repository map

| Path | Responsibility |
|---|---|
| [app/services/](app/services/) | History, interest extraction, ranking, evaluation and storage |
| [app/blueprints/](app/blueprints/) | Authentication and dashboard routes |
| [dags/](dags/) | Optional scheduled recommendation generation |
| [migrations/](migrations/) | Database changes |
| [tests/](tests/) | Automated tests |
| [docs/recommendation-engine.md](docs/recommendation-engine.md) | Earlier hybrid ranking design |
| [docker-compose.yml](docker-compose.yml) | Web, Redis and optional Airflow services |

## Local verification

From the repository root, after installing the dependencies as specified in the [CI workflow](.github/workflows/recommendation-tests.yml), run:

```bash
python -m compileall -q app
python -m pytest -q tests
```

For a full application setup, configure an authorized Reddit/Google OAuth integration, PostgreSQL, Redis, search API access and a strong `FLASK_SECRET_KEY` of at least 32 characters. The checked-in `.env.example` is not a complete current deployment configuration; use the application configuration and Docker Compose file to review required variables. Never commit credentials or a populated environment file.

The Compose definition exposes the web service on the local host and provides an optional Airflow profile. Review migrations, OAuth callbacks, HTTPS and account-scoped access before using actual user data.

## Stack

Python, Flask, PostgreSQL, Redis, Airflow, Docker, scikit-learn and Hugging Face models.
