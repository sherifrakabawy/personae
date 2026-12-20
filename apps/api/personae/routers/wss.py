# SPDX-License-Identifier: AGPL-3.0-or-later
from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.post("/snapshots", status_code=501)
async def upload_wss_snapshot():
    raise HTTPException(status_code=501, detail="Not implemented")
