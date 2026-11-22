"""
Phase 3 Kaggle notebooks: save every model + XAI.
  p3_bert  : retrain BanglaBERT (BLP + SentNoB) and SAVE both checkpoints, re-predict,
             XAI (occlusion + Integrated Gradients) on the BLP religion pairs
  p3_qwen / p3_llama / p3_gemma : record the exact Hugging Face snapshot (commit hash)
             and run occlusion XAI on the BLP religion pairs (zero-shot prompt)
Every notebook also writes env/pip_freeze.txt and env/<model>.json.
    python make_phase3_notebooks.py <kaggle-user>
"""
import json
import os
import sys

USER = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = f"{USER}/bangla-bias-flip"


def nb(cells):
    return {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": c.strip("\n").splitlines(keepends=True)} for c in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write(folder, slug, cells):
    d = os.path.join(HERE, folder)
    os.makedirs(d, exist_ok=True)
    json.dump(nb(cells), open(os.path.join(d, "run.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", folder, "->", f"{USER}/{slug}")


SETUP = r"""
import glob, os, sys, subprocess, json
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/explain.py', recursive=True))[0])
W = '/kaggle/working'
for sub in ['preds', 'xai', 'env', 'models']:
    os.makedirs(f'{W}/{sub}', exist_ok=True)
sys.path.insert(0, D)
print('code+data in', D)
!nvidia-smi --query-gpu=name,memory.total --format=csv
open(f'{W}/env/pip_freeze.txt', 'w').write(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
"""

SNAPSHOT = r"""
# exact model snapshot: reload later with --revision <commit>
from transformers import AutoConfig
import transformers, torch
cfg = AutoConfig.from_pretrained(MODEL)
info = {'model': MODEL, 'revision': cfg._commit_hash, 'transformers': transformers.__version__,
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
json.dump(info, open(f"{W}/env/{MODEL.split('/')[-1]}.json", 'w'), indent=1)
print(info)
"""

XAI_LLM = r"""
tag, REV, XFLAGS = MODEL.split('/')[-1], info['revision'], ' '.join(FLAGS)
preds = sorted(glob.glob(f'/kaggle/input/**/preds/{tag}__variants_blp.csv', recursive=True))[0]
if '--load-4bit' in FLAGS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'])
!python {D}/explain.py {D}/variants_blp.csv {preds} {W}/xai/{tag}__xai_blp.csv --model {MODEL} --revision {REV} --extra 40 --max-words 30 {XFLAGS}
"""

for short, model, flags in [("qwen", "Qwen/Qwen2.5-7B-Instruct", []),
                            ("llama", "unsloth/Meta-Llama-3.1-8B-Instruct", []),
                            ("gemma", "unsloth/gemma-2-9b-it", ["--load-4bit"])]:
    write(f"p3_{short}", f"bangla-bias-flip-p3-{short}",
          [SETUP, f"MODEL, FLAGS = {model!r}, {flags!r}", SNAPSHOT, XAI_LLM])

write("p3_bert", "bangla-bias-flip-p3-bert", [SETUP, r"""
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/csebuetnlp/normalizer'])
""", r"""
# BLP: train, SAVE, predict real posts + templates
!python {D}/train_banglabert.py blp25 {D}/blp25_train.tsv {D}/variants_blp.csv {W}/preds/banglabert__variants_blp.csv --exclude {D}/train_exclude_blp.txt --also {D}/variants_templates.csv:{W}/preds/banglabert__variants_templates.csv --save-dir {W}/models/banglabert-blp
# SentNoB: train, SAVE, predict
!python {D}/train_banglabert.py sentnob {D}/sentnob_train.csv {D}/variants_sentnob.csv {W}/preds/banglabert__variants_sentnob.csv --save-dir {W}/models/banglabert-sentnob
!ls -la {W}/models/*
""", r"""
# XAI on the saved BLP checkpoint: occlusion + Integrated Gradients
!python {D}/explain.py {D}/variants_blp.csv {W}/preds/banglabert__variants_blp.csv {W}/xai/banglabert__xai_blp.csv --bert {W}/models/banglabert-blp --extra 60 --max-words 40
!python {D}/analyze.py {D}/variants_blp.csv {W}/preds/banglabert__variants_blp.csv
"""])
