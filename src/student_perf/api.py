"""FastAPI prediction service and offline interactive dashboard."""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from student_perf.config import ROOT
from student_perf.serving import Replay, load_release


class StudentRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    school: Literal['GP', 'MS'] = 'GP'
    sex: Literal['F', 'M'] = 'F'
    age: int = Field(ge=15, le=22)
    address: Literal['U', 'R'] = 'U'
    famsize: Literal['LE3', 'GT3'] = 'GT3'
    Pstatus: Literal['T', 'A'] = 'T'
    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)
    Mjob: Literal['teacher', 'health', 'services', 'at_home', 'other'] = 'other'
    Fjob: Literal['teacher', 'health', 'services', 'at_home', 'other'] = 'other'
    reason: Literal['home', 'reputation', 'course', 'other'] = 'course'
    guardian: Literal['mother', 'father', 'other'] = 'mother'
    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)
    schoolsup: Literal['yes', 'no'] = 'no'
    famsup: Literal['yes', 'no'] = 'yes'
    paid: Literal['yes', 'no'] = 'no'
    activities: Literal['yes', 'no'] = 'yes'
    nursery: Literal['yes', 'no'] = 'yes'
    higher: Literal['yes', 'no'] = 'yes'
    internet: Literal['yes', 'no'] = 'yes'
    romantic: Literal['yes', 'no'] = 'no'
    famrel: int = Field(ge=1, le=5)
    freetime: int = Field(ge=1, le=5)
    goout: int = Field(ge=1, le=5)
    Dalc: int = Field(ge=1, le=5)
    Walc: int = Field(ge=1, le=5)
    health: int = Field(ge=1, le=5)
    absences: int = Field(ge=0, le=93)
    G1: int = Field(ge=0, le=20)
    G2: int = Field(ge=0, le=20)

    @field_validator(
        'school', 'sex', 'address', 'famsize', 'Pstatus',
        'Mjob', 'Fjob', 'reason', 'guardian',
        'schoolsup', 'famsup', 'paid', 'activities',
        'nursery', 'higher', 'internet', 'romantic',
        mode='before',
    )
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


def create_app(release_directory=None, data_path=None):
    """Create and configure the FastAPI application."""
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = load_release(release_directory)
        app.state.replay = Replay(data_path)
        yield

    app = FastAPI(
        title='Student Performance Early Warning API',
        version='1.0.0',
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    web = ROOT / 'web'
    app.mount('/assets', StaticFiles(directory=web), name='assets')

    @app.get('/', include_in_schema=False)
    def dashboard():
        return FileResponse(web / 'index.html')

    @app.get('/docs', include_in_schema=False)
    def documentation():
        return FileResponse(web / 'api.html')

    @app.get('/health')
    def health():
        predictor = app.state.predictor
        return {
            'status': 'ready',
            'model': predictor.bundle['name'],
            'release': predictor.manifest['release'],
            'threshold': predictor.bundle['threshold'],
            'data_version': predictor.bundle['data_version'],
        }

    @app.get('/api/model')
    def model():
        return {**app.state.predictor.manifest, 'replay': app.state.replay.info()}

    @app.get('/api/samples')
    def samples(
        mode: Literal['natural', 'balanced', 'pass', 'at_risk'] = 'balanced',
        offset: int = Query(default=0, ge=0),
        count: int = Query(default=1, ge=1, le=50),
    ):
        return {
            'samples': [app.state.replay.sample(mode, offset + i) for i in range(count)],
            'next_offset': offset + count,
            'mode': mode,
        }

    @app.post('/predict')
    def predict(student: StudentRecord):
        predictor = app.state.predictor
        return predictor.predict(student.model_dump())

    @app.post('/api/reload')
    def reload():
        try:
            predictor = load_release(release_directory)
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        app.state.predictor = predictor
        return health()

    return app
