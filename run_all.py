from pathlib import Path
import subprocess
import sys


def run_notebook(notebook_path: Path) -> None:
    print(f"\n{'=' * 60}\n[RUNNING NOTEBOOK]: {notebook_path}\n{'=' * 60}")
    command = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        str(notebook_path),
    ]
    result = subprocess.run(command)
    if result.returncode != 0:
        print("[ERROR] Notebook execution failed. Ensure jupyter/nbconvert is installed.")
        sys.exit(1)
    print("[SUCCESS] Notebook executed successfully.\n")


if __name__ == "__main__":
    notebook = Path("main.ipynb")
    if not notebook.exists():
        print(f"[ERROR] Notebook not found: {notebook.resolve()}")
        sys.exit(1)

    run_notebook(notebook)
    print("[ALL DONE] The end-to-end notebook pipeline completed successfully.")