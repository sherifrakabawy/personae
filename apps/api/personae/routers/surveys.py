# SPDX-License-Identifier: AGPL-3.0-or-later
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from personae.db.session import get_session
from personae.db.models import Survey, Question
from personae.schemas.survey import SurveyCreate, SurveyRead

router = APIRouter()


@router.post("", response_model=SurveyRead, status_code=201)
async def create_survey(payload: SurveyCreate, session: AsyncSession = Depends(get_session)):
    questions_data = payload.questions or []
    survey = Survey(
        title=payload.title,
        description=payload.description,
        pages=payload.pages,
        logic=payload.logic,
        settings=payload.settings,
        subject=payload.subject.model_dump() if payload.subject else None,
    )
    session.add(survey)
    await session.flush()

    for q_data in questions_data:
        question = Question(
            survey_id=survey.id,
            **q_data.model_dump(),
        )
        session.add(question)

    await session.commit()
    await session.refresh(survey)
    return survey


@router.get("/{survey_id}", response_model=SurveyRead)
async def get_survey(survey_id: str, session: AsyncSession = Depends(get_session)):
    from uuid import UUID
    survey = await session.get(Survey, UUID(survey_id))
    if not survey:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Survey not found")
    return survey
