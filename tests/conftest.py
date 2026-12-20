# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test configuration and fixtures."""
import os
import tempfile
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="function")
async def test_engine():
    # File-based SQLite so all connections (including get_session_context inside
    # _run_async) share the same database regardless of how they were opened.
    fd, db_path = tempfile.mkstemp(suffix=".test.db")
    os.close(fd)
    db_url = f"sqlite+aiosqlite:///{db_path}"

    # Import models before create_all so SQLModel.metadata is fully populated.
    import personae.db.models  # noqa: F401

    engine = create_async_engine(db_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    yield engine
    await engine.dispose()
    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest_asyncio.fixture(scope="function")
async def test_session(test_engine):
    AsyncTestSession = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with AsyncTestSession() as session:
        yield session


@pytest_asyncio.fixture(scope="function")
async def client(test_engine):
    import personae.db.session as db_session_module
    from personae.main import app
    from personae.db.session import get_session
    from sqlmodel import SQLModel

    # Swap the module-level engine so that:
    # 1. get_session_context() used by _run_async hits the test DB
    # 2. Any other module using db_session.engine hits the test DB
    original_engine = db_session_module.engine
    db_session_module.engine = test_engine
    db_session_module._rebuild_session_factory()

    # Explicitly create all tables now that models are imported and engine is swapped.
    # This makes the test independent of what the lifespan does.
    async with test_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    AsyncTestSession = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_session():
        async with AsyncTestSession() as session:
            yield session

    app.dependency_overrides[get_session] = override_get_session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
    db_session_module.engine = original_engine
    db_session_module._rebuild_session_factory()
