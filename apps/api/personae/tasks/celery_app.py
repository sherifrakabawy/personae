# SPDX-License-Identifier: AGPL-3.0-or-later
import os

try:
    from celery import Celery as _Celery

    celery_app = _Celery(
        "personae",
        broker=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        backend=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    )

    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
    )

except ImportError:
    # Celery not installed — stub for DEV_MODE and testing.
    class _StubCelery:
        def task(self, *args, **kwargs):
            def decorator(fn):
                fn.delay = lambda *a, **kw: None
                return fn
            return decorator

    celery_app = _StubCelery()
