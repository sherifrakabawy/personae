# SPDX-License-Identifier: AGPL-3.0-or-later
"""Celery beat task for refreshing the World State Service snapshot."""
import logging
from personae.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(name="personae.tasks.wss_refresh.refresh_world_state")
def refresh_world_state():
    logger.info("WSS refresh task triggered — live fetchers not yet implemented.")
