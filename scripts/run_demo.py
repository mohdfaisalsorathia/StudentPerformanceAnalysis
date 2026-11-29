"""Launch the local FastAPI dashboard and prediction server."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import uvicorn  # noqa: E402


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
