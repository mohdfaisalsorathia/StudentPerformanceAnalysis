"""Launch the local FastAPI dashboard and prediction server."""
import uvicorn
from student_perf.config import ROOT


def main():
    if not (ROOT / 'models/deployed/active.json').exists():
        raise FileNotFoundError(
            'No active model found in models/deployed. '
            'Run scripts/train_pipeline.py and scripts/deploy_model.py first.'
        )
    uvicorn.run(
        'student_perf.api:create_app',
        factory=True,
        host='127.0.0.1',
        port=8765,
        reload=False,
    )


if __name__ == '__main__':
    main()
