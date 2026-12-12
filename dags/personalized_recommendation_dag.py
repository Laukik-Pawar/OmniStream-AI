
import os
import logging

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.exceptions import AirflowSkipException


logger = logging.getLogger(__name__)

DAG_ID = "personalized_recommendation_generation"


# ==========================================
# 1. DAG configuration
# ==========================================

default_args = {
    "owner": "omnistream",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(minutes=45)
}


# ==========================================
# 2. Validate configuration
# ==========================================

def validate_scheduler_configuration():

    from app.services.scheduled_credential_service import (
        ScheduledCredentialService
    )

    user_identifier = os.getenv(
        "PERSISTENT_INTEREST_TEST_USER",
        ""
    ).strip()

    try:

        users = ScheduledCredentialService.authorized_users()
        if not users:
            raise PermissionError("No scheduled users configured")
        for user in users:
            ScheduledCredentialService.validate_configuration(user)

    except PermissionError:

        raise AirflowSkipException(
            "Scheduled recommendation generation is disabled "
            "or account verification is incomplete."
        ) from None

    history_verified = (
        os.getenv(
            "SCHEDULED_HISTORY_VERIFIED",
            "false"
        ).lower() == "true"
    )

    if not history_verified:

        raise AirflowSkipException(
            "Historical interaction ownership is not verified."
        )

    if not os.getenv("DATABASE_URL"):

        raise RuntimeError(
            "DATABASE_URL is not configured."
        )

    logger.info(
        "Scheduler configuration validation completed."
    )


# ==========================================
# Recommendation storage maintenance
# ==========================================

def maintain_recommendation_storage():

    from app.services.recommendation_storage_service import (
        RecommendationStorageService
    )

    user_identifier = os.getenv(
        "PERSISTENT_INTEREST_TEST_USER",
        ""
    ).strip()

    maintenance_enabled = (
        os.getenv(
            "ENABLE_RECOMMENDATION_MAINTENANCE",
            "false"
        ).lower() == "true"
    )

    if not maintenance_enabled:

        logger.info(
            "Recommendation maintenance is disabled."
        )

        return

    if not user_identifier:

        raise RuntimeError(
            "Maintenance account is not configured."
        )

    storage = RecommendationStorageService()

    result = storage.run_maintenance(

        user_identifier=user_identifier,

        # Automatic recovery remains disabled until
        # worker termination can be verified safely.

        recover_stale=False
    )

    status = result.get("status")

    if status == "disabled":

        logger.info(
            "Recommendation maintenance skipped."
        )

        return

    logger.info(
        "Recommendation maintenance status: %s",
        status
    )

    logger.info(
        "Recovered runs: %s",
        result.get("recovered_count", 0)
    )

    logger.info(
        "Deleted expired runs: %s",
        result.get("deleted_count", 0)
    )

    if status in ("failed", "partial_success"):

        raise RuntimeError(
            "Recommendation storage maintenance failed."
        )


# ==========================================
# 3. Generate personalized recommendations
# ==========================================

def generate_for_user(user_identifier):

    from app.services.scheduled_credential_service import (
        ScheduledCredentialService
    )

    from app.services.personalized_recommendation_service import (
        PersonalizedRecommendationService
    )

    # --------------------------------------
    # Load verified credentials
    # --------------------------------------

    try:

        identity = (
            ScheduledCredentialService().load_credentials(
                user_identifier
            )
        )

    except PermissionError:

        raise AirflowSkipException(
            "Scheduled account authorization failed."
        ) from None

    # --------------------------------------
    # Execute recommendation pipeline
    # --------------------------------------

    logger.info(
        "Starting scheduled recommendation generation."
    )

    service = PersonalizedRecommendationService()

    result = service.generate_and_store(

        user_identifier=identity["user_identifier"],

        reddit_credentials=identity["reddit_credentials"],

        youtube_credentials=None,

        trigger_type="scheduled"
    )

    # --------------------------------------
    # Handle skipped generation
    # --------------------------------------

    status = result.get("status")

    if status in (
        "already_running",
        "storage_disabled",
        "scheduled_disabled",
        "history_not_verified"
    ):

        raise AirflowSkipException(
            f"Recommendation generation skipped: {status}"
        )

    # --------------------------------------
    # Handle generation failure
    # --------------------------------------

    if not result.get("success"):

        raise RuntimeError(
            "Scheduled recommendation generation failed."
        )

    # --------------------------------------
    # Validate publication
    # --------------------------------------

    storage_summary = result.get(
        "storage_summary",
        {}
    )

    if not storage_summary.get("published"):

        raise AirflowSkipException(
            "No new recommendations published. "
            "Previous successful feed retained."
        )

    # --------------------------------------
    # Log safe aggregate metrics
    # --------------------------------------

    logger.info(
        "Recommendation generation completed."
    )

    logger.info(
        "Run ID: %s",
        result.get("run_id")
    )

    logger.info(
        "Personalization mode: %s",
        result.get("personalization_mode")
    )

    logger.info(
        "Processed interactions: %s",
        result.get("processed_interaction_count", 0)
    )

    logger.info(
        "Interest profiles: %s",
        len(result.get("interest_profiles", []))
    )

    logger.info(
        "Generated queries: %s",
        len(result.get("queries", []))
    )

    logger.info(
        "Published recommendations: %s",
        storage_summary.get("recommendation_count", 0)
    )

    logger.info(
        "Publication status: %s",
        storage_summary.get("status")
    )


# ==========================================
# 4. Define DAG
# ==========================================

def generate_personalized_recommendations():
    from app.services.scheduled_credential_service import ScheduledCredentialService

    completed = failed = skipped = 0
    for user in ScheduledCredentialService.authorized_users():
        try:
            generate_for_user(user)
            completed += 1
        except AirflowSkipException:
            skipped += 1
        except Exception as exc:
            failed += 1
            logger.warning("Scheduled account failed: %s", type(exc).__name__)
    logger.info("Scheduled batch: completed=%s failed=%s skipped=%s", completed, failed, skipped)
    if failed:
        raise RuntimeError("One or more scheduled accounts failed")
    if not completed:
        raise AirflowSkipException("No scheduled feeds published")


with DAG(

    dag_id=DAG_ID,

    description=(
        "Automatically generate and store "
        "personalized OmniStream recommendations"
    ),

    default_args=default_args,

    start_date=datetime(
        2026, 12, 1,
        tzinfo=timezone.utc
    ),

    schedule_interval="0 */6 * * *",

    catchup=False,

    max_active_runs=1,

    is_paused_upon_creation=True,

    tags=[
        "omnistream",
        "recommendations",
        "personalization",
        "machine-learning"
    ]

) as dag:

    validate_configuration = PythonOperator(

        task_id="validate_configuration",

        python_callable=validate_scheduler_configuration,

        do_xcom_push=False
    )

    generate_recommendations = PythonOperator(

        task_id="generate_personalized_recommendations",

        python_callable=generate_personalized_recommendations,

        retries=0,
        do_xcom_push=False
    )

    
    maintain_storage = PythonOperator(

        task_id="maintain_recommendation_storage",

        python_callable=maintain_recommendation_storage,

        do_xcom_push=False,

        retries=1,

        retry_delay=timedelta(minutes=5),

        execution_timeout=timedelta(minutes=5)
    )

    validate_configuration >> maintain_storage

    validate_configuration >> generate_recommendations

