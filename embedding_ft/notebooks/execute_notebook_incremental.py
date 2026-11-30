"""Run a notebook from the repository root and save a separate execution copy."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.notebook.resolve() == args.output.resolve():
        parser.error("--output must differ from the source notebook")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(args.notebook, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(args.workdir.resolve())}},
    )
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                try:
                    client.execute_cell(cell, index)
                finally:
                    nbformat.write(notebook, args.output)
                print(f"Saved cell {index + 1}/{len(notebook.cells)}", flush=True)


if __name__ == "__main__":
    main()
