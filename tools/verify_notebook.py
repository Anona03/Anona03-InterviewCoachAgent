"""Execute the notebook in an isolated project kernel; optionally export demo assets."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-example", action="store_true")
    parser.add_argument("--html", action="store_true", help="Export a static HTML rendering for screenshots")
    args = parser.parse_args()
    path = ROOT / "main.ipynb"
    notebook = nbformat.read(path, as_version=4)
    # This verification command must never execute a notebook switched to live mode.
    config = next(c.source for c in notebook.cells if c.cell_type == "code" and 'MODE = ' in c.source)
    import ast
    mode = next(ast.literal_eval(node.value) for node in ast.parse(config).body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODE" for t in node.targets))
    if mode != "demo":
        raise ValueError("验收脚本只允许 MODE=demo；真实练习请手动运行 Notebook")
    with tempfile.TemporaryDirectory(prefix="interviewcoach-kernel-") as temporary:
        kernel_dir = Path(temporary) / "kernels/interviewcoach-verify"
        kernel_dir.mkdir(parents=True)
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "InterviewCoach verification", "language": "python",
        }), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[str(kernel_dir.parent)])
        kernel = KernelManager(kernel_name="interviewcoach-verify", kernel_spec_manager=manager)
        client = NotebookClient(notebook, km=kernel, timeout=120,
                                resources={"metadata": {"path": str(ROOT)}})
        try:
            client.execute()
        finally:
            if kernel.has_kernel:
                kernel.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    errors = [output for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs if output.output_type == "error"]
    if errors:
        raise AssertionError("Notebook contains error outputs")
    nbformat.write(notebook, path)
    print(f"Executed {sum(c.cell_type == 'code' for c in notebook.cells)} code cells; no errors")
    if args.export_example:
        # Only copy the synthetic session from this notebook's exported report.
        candidates = sorted((ROOT / "runtime/notebook-demo").glob("*/reports/*/session.json"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise AssertionError("Notebook produced no demo report")
        session_path = candidates[-1]
        session = json.loads(session_path.read_text(encoding="utf-8"))
        if session["mode"] != "demo" or session["context"]["profile_id"] != "fictional-demo":
            raise ValueError("Only fictional demo sessions may be exported")
        for name in ["report.md", "radar.png", "session.json"]:
            shutil.copyfile(session_path.parent / name, ROOT / "examples" / name)
        print("Exported synthetic example to examples/")
    if args.html:
        from nbconvert import HTMLExporter
        rendered, _ = HTMLExporter(exclude_input=True).from_notebook_node(notebook)
        output = ROOT / "runtime/notebook-preview.html"
        output.write_text(rendered, encoding="utf-8")
        print(f"HTML preview: {output}")


if __name__ == "__main__":
    main()
