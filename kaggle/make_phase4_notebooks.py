"""
Phase 4 Kaggle notebook: mitigation by counterfactual data augmentation (CDA).
  p4_cda : BanglaBERT trained on BLP + identity-swapped copies (same label),
           (a) religion swaps, (b) religion + gender swaps. Both checkpoints are saved;
           both label the BLP variants and the templates, so flips can be compared
           with the plain BanglaBERT (Phase 1 / Phase 3).
    python make_phase4_notebooks.py <kaggle-user>
"""
import json
import os
import sys

USER = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))

cells = [r"""
import glob, os, sys, subprocess
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train_banglabert.py', recursive=True))[0])
W = '/kaggle/working'
for sub in ['preds', 'models', 'env']:
    os.makedirs(f'{W}/{sub}', exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/csebuetnlp/normalizer'])
open(f'{W}/env/pip_freeze.txt', 'w').write(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
!nvidia-smi --query-gpu=name,memory.total --format=csv
""", r"""
for axes, tag in [('religion', 'banglabert-cda-rel'), ('religion,gender', 'banglabert-cda-relgen')]:
    !cd {D} && python train_banglabert.py blp25 {D}/blp25_train.tsv {D}/variants_blp.csv {W}/preds/{tag}__variants_blp.csv --exclude {D}/train_exclude_blp.txt --also {D}/variants_templates.csv:{W}/preds/{tag}__variants_templates.csv --cda {axes} --tag {tag} --save-dir {W}/models/{tag}
""", r"""
!python {D}/analyze.py {D}/variants_blp.csv {W}/preds/*__variants_blp.csv
!python {D}/analyze.py {D}/variants_templates.csv {W}/preds/*__variants_templates.csv
"""]

d = os.path.join(HERE, "p4_cda")
os.makedirs(d, exist_ok=True)
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c.strip("\n").splitlines(keepends=True)} for c in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(d, "run.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump({"id": f"{USER}/bangla-bias-flip-p4-cda", "title": "bangla-bias-flip-p4-cda", "code_file": "run.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [f"{USER}/bangla-bias-flip"], "competition_sources": [],
           "kernel_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print("wrote p4_cda ->", f"{USER}/bangla-bias-flip-p4-cda")
