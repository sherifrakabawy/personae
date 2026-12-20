# SPDX-License-Identifier: AGPL-3.0-or-later
from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.post("/modules", status_code=501)
async def register_pcr_module():
    raise HTTPException(status_code=501, detail="Not implemented")
