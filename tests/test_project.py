from student_perf.config import ROOT


def test_required_project_files_exist():
    required = [
        'config.yaml',
        'pyproject.toml',
        'Dockerfile',
        'compose.yaml',
        'requirements.txt',
        'requirements-serving.txt',
        'data/student_performance.csv',
        '.github/workflows/ci.yml',
        '.github/workflows/publish-image.yml',
        'web/index.html',
    ]
    for rel in required:
        assert (ROOT / rel).exists(), f'Missing required file: {rel}'
