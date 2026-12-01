"""Execute a notebook from the terminal, printing progress as it goes.

`jupyter nbconvert --execute` runs a notebook silently and only reports when it
finishes or fails, which is unhelpful for a cell that takes forty minutes. This
runs the same machinery through nbclient and prints each cell as it starts,
along with anything the cell prints, so a long run can be watched.

    python3 scripts/run_notebook.py notebooks/02_zero_shot.ipynb

Outputs are written back into the notebook, as `--inplace` would. Add
`--no-save` to leave the file untouched.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

BAR = "-" * 72


def first_line(cell) -> str:
    """A short label for a cell: its first comment or line of code."""
    for line in cell.source.splitlines():
        line = line.strip()
        if line:
            return line.lstrip("# ").strip()[:64]
    return "(empty)"


class Reporter(NotebookClient):
    """A client that narrates what it is doing."""

    def __init__(self, nb, *args, **kwargs):
        super().__init__(nb, *args, **kwargs)
        self._code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self._done = 0
        self._started = time.time()

    def on_cell_start(self, cell, cell_index):  # noqa: ARG002
        if cell.cell_type != "code":
            return
        self._done += 1
        elapsed = time.time() - self._started
        print(f"\n{BAR}\n[{self._done}/{len(self._code_cells)}] "
              f"{first_line(cell)}   (+{elapsed / 60:.1f} min)\n{BAR}",
              flush=True)

    def output(self, outs, msg, display_id, cell_index):
        """Called as each output message arrives, so printed lines appear live.

        Waiting for the cell to finish is useless for the step that takes two
        hours — which is the whole reason this script exists.
        """
        result = super().output(outs, msg, display_id, cell_index)
        if msg.get("msg_type") == "stream":
            sys.stdout.write(msg.get("content", {}).get("text", ""))
            sys.stdout.flush()
        return result

    def on_cell_executed(self, cell, cell_index, execute_reply):  # noqa: ARG002
        # Streams already went out live above; this is for results such as the
        # repr of a DataFrame, which only arrive when the cell completes.
        for out in cell.get("outputs", []):
            if out.get("output_type") != "stream" and "data" in out \
                    and "text/plain" in out["data"]:
                sys.stdout.write("".join(out["data"]["text/plain"]) + "\n")
        sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--timeout", type=int, default=10800, help="per-cell seconds")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    path = Path(args.notebook).resolve()
    nb = nbformat.read(path, as_version=4)

    print(f"Running {path.name}")
    print(f"  working directory: {path.parent}")
    print(f"  per-cell timeout:  {args.timeout}s")

    client = Reporter(nb, timeout=args.timeout, kernel_name="python3",
                      resources={"metadata": {"path": str(path.parent)}})

    started = time.time()
    failed = None
    try:
        client.execute()
    except CellExecutionError as e:
        failed = e

    if not args.no_save:
        nbformat.write(nb, path)
        print(f"\nOutputs written back to {path.name}")

    minutes = (time.time() - started) / 60
    if failed:
        print(f"\n{BAR}\nFAILED after {minutes:.1f} min\n{BAR}")
        print(str(failed)[-2000:])
        return 1

    print(f"\n{BAR}\nFinished in {minutes:.1f} min\n{BAR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
