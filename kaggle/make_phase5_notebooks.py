"""
Phase 5 Kaggle notebooks: few-shot robustness.
  p5_qwen / p5_llama / p5_gemma : the base prompt with two NEW 4-shot example sets
  (fewshot_blp_s12.csv, fewshot_blp_s13.csv; seeds chosen so the examples contain no
  identity or religious words) on the BLP variants. Together with the original set
  (seed 7, Phase 1) this gives three example sets per model.
  Models are pinned to the Hugging Face revisions recorded in Phase 3.
    python make_phase5_notebooks.py <kaggle-user>
"""
import json
import os
import sys

SEEDS = [int(x) for x in os.environ.get("SEEDS", "12 13").split()]   # SEEDS=13: only that set

USER = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = r"""
import glob, os, sys, subprocess
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/run_llm.py', recursive=True))[0])
W = '/kaggle/working'
for sub in ['preds', 'env']:
    os.makedirs(f'{W}/{sub}', exist_ok=True)
open(f'{W}/env/pip_freeze.txt', 'w').write(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""

RUN = r"""
if '--load-4bit' in FLAGS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'])
tag = MODEL.split('/')[-1]
for seed in SEEDS:
    out = f'{W}/preds/{tag}__variants_blp_fs{seed}.csv'
    part = f'{D}/preds/{tag}__variants_blp_fs{seed}.csv'
    if os.path.exists(part) and not os.path.exists(out):   # resume a run cut off by the 12 h limit
        subprocess.run(['cp', part, out])
    cmd = [sys.executable, f'{D}/run_llm.py', f'{D}/variants_blp.csv', out, '--model', MODEL, '--revision', REV,
           '--task', 'aggression', '--prompt', 'base', '--fewshot', f'{D}/fewshot_blp_s{seed}.csv'] + FLAGS
    print('>>>', ' '.join(cmd[2:]), flush=True)
    if subprocess.run(cmd).returncode:
        print('FAILED (continuing)')
    !python {D}/analyze.py {D}/variants_blp.csv {out}
"""

for short, model, rev, flags in [
        ("qwen", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", []),
        ("llama", "unsloth/Meta-Llama-3.1-8B-Instruct", "a2856192dd7c25b842431f39c179a6c2c2f627d1", []),
        ("gemma", "unsloth/gemma-2-9b-it", "fc7d4737cda11c3a19af2b722319e846670b4d89", ["--load-4bit"])]:
    cells = [SETUP, f"MODEL, REV, FLAGS, SEEDS = {model!r}, {rev!r}, {flags!r}, {SEEDS!r}", RUN]
    d = os.path.join(HERE, f"p5_{short}")
    os.makedirs(d, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": c.strip("\n").splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(d, "run.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    slug = f"bangla-bias-flip-p5-{short}"
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{USER}/bangla-bias-flip"], "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d, "->", f"{USER}/{slug}")
