"""Execute a Jupyter notebook (.ipynb) in-process via IPython InteractiveShell.

Captures stdout/stderr streams, display() rich MIME outputs (including pandas HTML tables),
execute_result outputs, and matplotlib figures as inline PNG display_data cells — with no
ZMQ socket overhead.
"""

import base64
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.io import capture_output
from traitlets.config import Config


def _format_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True) if text else []


def _format_mime_bundle(data: dict) -> dict:
    out = {}
    for k, v in data.items():
        if isinstance(v, bytes):
            out[k] = base64.b64encode(v).decode("ascii")
        elif isinstance(v, str) and not k.startswith("image/"):
            out[k] = _format_lines(v)
        else:
            out[k] = v
    return out


def execute_notebook(nb_path: Path, cwd: Path | None = None) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    orig_cwd = Path.cwd()
    if cwd is not None:
        os.chdir(cwd)

    cfg = Config()
    cfg.HistoryManager.enabled = False
    cfg.HistoryAccessor.enabled = False
    shell = InteractiveShell(config=cfg)
    # Collect display() calls and matplotlib plt.show() figures per cell
    cell_displays: list[dict] = []

    orig_publish = shell.display_pub.publish

    def capture_publish(data, metadata=None, source=None, *, transient=None, update=False, **kwargs):
        cell_displays.append({
            "output_type": "display_data",
            "data": _format_mime_bundle(data),
            "metadata": metadata or {},
        })

    shell.display_pub.publish = capture_publish

    def custom_display(*objs, **kwargs):
        for obj in objs:
            data, metadata = shell.display_formatter.format(obj)
            cell_displays.append({
                "output_type": "display_data",
                "data": _format_mime_bundle(data),
                "metadata": metadata or {},
            })

    shell.user_ns["display"] = custom_display

    def capture_plt_show(*args, **kwargs):
        for fig_num in list(plt.get_fignums()):
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
            buf.seek(0)
            png_b64 = base64.b64encode(buf.read()).decode("ascii")
            cell_displays.append({
                "output_type": "display_data",
                "data": {
                    "image/png": png_b64,
                    "text/plain": [f"<Figure size {fig.get_size_inches()[0]:.1f}x{fig.get_size_inches()[1]:.1f} with {len(fig.axes)} Axes>"],
                },
                "metadata": {},
            })
            plt.close(fig)

    plt.show = capture_plt_show
    shell.user_ns["plt"] = plt

    try:
        exec_count = 0
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            exec_count += 1
            source = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else cell.get("source", "")
            cell["outputs"] = []
            cell["execution_count"] = exec_count
            if not source.strip():
                continue

            cell_displays.clear()
            with capture_output(stdout=True, stderr=True, display=False) as io_cap:
                result = shell.run_cell(source, store_history=True)
                # Ensure plt.show stays patched if cell imported matplotlib.pyplot
                if "plt" in shell.user_ns and shell.user_ns["plt"].show is not capture_plt_show:
                    shell.user_ns["plt"].show = capture_plt_show

            outputs = []
            if io_cap.stdout:
                outputs.append({
                    "output_type": "stream",
                    "name": "stdout",
                    "text": _format_lines(io_cap.stdout),
                })
            if io_cap.stderr:
                outputs.append({
                    "output_type": "stream",
                    "name": "stderr",
                    "text": _format_lines(io_cap.stderr),
                })

            outputs.extend(cell_displays)

            if result.result is not None:
                data, metadata = shell.display_formatter.format(result.result)
                outputs.append({
                    "output_type": "execute_result",
                    "execution_count": exec_count,
                    "data": _format_mime_bundle(data),
                    "metadata": metadata or {},
                })

            if not result.success:
                err = result.error_in_exec or result.error_before_exec
                outputs.append({
                    "output_type": "error",
                    "ename": type(err).__name__ if err else "Error",
                    "evalue": str(err) if err else "Execution failed",
                    "traceback": [str(err)],
                })
                cell["outputs"] = outputs
                nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                raise RuntimeError(f"Cell {idx} (In [{exec_count}]) failed: {type(err).__name__}: {err}")

            cell["outputs"] = outputs
            print(f"Executed cell {idx} (In [{exec_count}]): {len(outputs)} outputs", flush=True)

        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Successfully executed and saved {nb_path}", flush=True)
    finally:
        shell.display_pub.publish = orig_publish
        os.chdir(orig_cwd)


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    workdir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else target.parent
    execute_notebook(target, cwd=workdir)
