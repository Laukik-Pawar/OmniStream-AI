
import os
import logging

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.exceptions import AirflowSkipException


logger = logging.getLogger(__name__)


DAG_ID = "personalized_recommendation_generation"


# ==========================================
# 1. Configuration
# ==========================================

default_args = {
    "owner": "omnistream",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(minutes=45)
}


# ==========================================
# 2. Validate scheduler configuration
# ==========================================

def validate_scheduler_configuration():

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

    test_user = os.getenv(
        "PERSISTENT_INTEREST_TEST_USER",
        ""
    ).strip()

    if not scheduler_enabled:

        raise AirflowSkipException(
            "Scheduled recommendation generation is disabled."
        )

    if not storage_enabled:

        raise AirflowSkipException(
            "Recommendation storage is disabled."
        )

    if not test_user or test_user.lower() == "youtube_user":

        raise AirflowSkipException(
            "No valid development test account configured."
        )

    if not os.getenv("DATABASE_URL"):

        raise RuntimeError(
            "DATABASE_URL is not configured."
        )

    logger.info(
        "Scheduler configuration validation completed."
    )


# ==========================================
# 3. Scheduled generation entry point
# ==========================================

def generate_personalized_recommendations():

    # Import inside the task to avoid loading
    # ML dependencies during DAG parsing.

    from app.services.personalized_recommendation_service import (
        PersonalizedRecommendationService
    )

    from app.services.recommendation_storage_service import (
        RecommendationStorageService
    )

    # Initialize services to validate configuration.

    PersonalizedRecommendationService()
    RecommendationStorageService()

    # Credential loading will be connected after
    # verifying account ownership and isolation.

    raise AirflowSkipException(
        "Scheduled generation is awaiting secure "
        "credential integration."
    )


# ==========================================
# 4. Define Airflow DAG
# ==========================================

with DAG(

    dag_id=DAG_ID,

    description=(
        "Generate and store personalized "
        "OmniStream recommendations"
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

        do_xcom_push=False

    )

    validate_configuration >> generate_recommendations

