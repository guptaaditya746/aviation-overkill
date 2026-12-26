"""Package source only. All execution and output storage happen on Kaggle."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--resume", help="Kaggle kernel source with completed checkpoints")
parser.add_argument("--slug", default="aviation-overkill")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
files = {p.name: p.read_text() for p in sorted(Path("src").glob("*.py"))}
for name, code in files.items():
    ast.parse(code, filename=name)
metadata = dict(id="adi4r86/"+args.slug, title=args.slug.replace("-", " ").title(),
                code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=["aviation-forecasting-challenge"], dataset_sources=[],
                kernel_sources=[args.resume] if args.resume else [])
script = f"""import os, sys, pathlib
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
root=pathlib.Path('/kaggle/working/aviation_overkill')
root.mkdir(exist_ok=True)
for name,source in {files!r}.items():
    (root/name).write_text(source)
sys.path.insert(0,str(root))
from master_pipeline import run
run({args.smoke})
"""
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)
    (path/"kernel-metadata.json").write_text(json.dumps(metadata))
    (path/"run.py").write_text(script)
    subprocess.run(["kaggle","kernels","push","-p",folder],check=True)
