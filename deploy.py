"""Package source only. All execution and output storage happen on Kaggle.

python deploy.py --dry-run DIR writes the notebook files to DIR and uploads nothing.
"""

import argparse
import ast
import json
from pathlib import Path
import subprocess
import tempfile

PACKAGE = Path(__file__).parent / "src" / "aviation_overkill"
LOCAL_ONLY = {"synthetic.py"}  # made-up data is never needed on Kaggle


def build(folder, slug="aviation-overkill", smoke=False, resume=None):
    """Write run.py (all modules inside one script) and its metadata to a folder."""
    files = {
        p.name: p.read_text()
        for p in sorted(PACKAGE.glob("*.py"))
        if p.name not in LOCAL_ONLY
    }
    for name, code in files.items():
        ast.parse(code, filename=name)
    metadata = dict(
        id="adi4r86/" + slug,
        title=slug.replace("-", " ").title(),
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
        competition_sources=["aviation-forecasting-challenge"],
        dataset_sources=[],
        kernel_sources=[resume] if resume else [],
    )
    script = f"""import os, sys, pathlib
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
root=pathlib.Path('/kaggle/working/aviation_overkill')
root.mkdir(exist_ok=True)
for name,source in {files!r}.items():
    (root/name).write_text(source)
sys.path.insert(0,str(root.parent))
from aviation_overkill.master_pipeline import run
run({smoke})
"""
    (Path(folder) / "kernel-metadata.json").write_text(json.dumps(metadata))
    (Path(folder) / "run.py").write_text(script)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", help="Kaggle kernel source with completed checkpoints")
    parser.add_argument("--slug", default="aviation-overkill")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", metavar="DIR", help="write the files here, upload nothing")
    args = parser.parse_args()
    if args.dry_run:
        Path(args.dry_run).mkdir(parents=True, exist_ok=True)
        build(args.dry_run, args.slug, args.smoke, args.resume)
        print("wrote", args.dry_run, "- nothing was uploaded")
        return
    with tempfile.TemporaryDirectory() as folder:
        build(folder, args.slug, args.smoke, args.resume)
        subprocess.run(["kaggle", "kernels", "push", "-p", folder], check=True)


if __name__ == "__main__":
    main()
