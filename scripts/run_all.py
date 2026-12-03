"""Execute both Jupyter notebooks in fresh kernels and save outputs."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / 'notebooks/01_student_performance_eda_and_modeling.ipynb',
    ROOT / 'notebooks/02_mlops_mlflow_and_deployment.ipynb',
]


def main():
    for path in NOTEBOOKS:
        print(f'Executing {path.name}...', flush=True)
        nb = nbf.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=180,
            kernel_name='python3',
            resources={'metadata': {'path': str(path.parent)}},
        )
        client.execute()
        nbf.write(nb, path)
        print(f'PASS {path.name}', flush=True)


if __name__ == '__main__':
    main()
