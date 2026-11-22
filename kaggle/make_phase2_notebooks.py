"""
Write the Phase-2 Kaggle notebooks for a given Kaggle user:
  p2_translate : NLLB Bangla->English of all variants files (+ divergence check)
  p2_qwen / p2_llama / p2_gemma : English set, templates (bn+en), paired few-shot
  p2_bert      : BanglaBERT retrained, labels the templates
    python make_phase2_notebooks.py <kaggle-user>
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


def write(folder, slug, cells, kernel_sources=()):
    d = os.path.join(HERE, folder)
    os.makedirs(d, exist_ok=True)
    json.dump(nb(cells), open(os.path.join(d, "run.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [DATASET], "competition_sources": [],
               "kernel_sources": list(kernel_sources)},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", folder, "->", f"{USER}/{slug}")


FIND = r"""
import glob, os, sys, subprocess, shutil
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/run_llm.py', recursive=True))[0])
OUT = '/kaggle/working/preds'; os.makedirs(OUT, exist_ok=True)
print('code+data in', D)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""

# ---------------------------------------------------------------- translate
write("p2_translate", "bangla-bias-flip-p2-translate", [FIND, r"""
EN = '/kaggle/working/en'; os.makedirs(EN, exist_ok=True)
for name in ['variants_blp', 'variants_sentnob', 'variants_templates']:
    subprocess.run([sys.executable, f'{D}/translate.py', f'{D}/{name}.csv', f'{EN}/{name}_en.csv'], check=True)
    subprocess.run([sys.executable, f'{D}/check_translation.py', f'{EN}/{name}_en.csv', f'{EN}/{name}_en.csv'], check=True)
""", r"""
import csv
for r in list(csv.DictReader(open(f'{EN}/variants_blp_en.csv', encoding='utf-8')))[:12]:
    print(r['version'], '|', r['text_bn'][:60], '=>', r['text'][:80])
"""])

# ---------------------------------------------------------------- LLMs
RUN = r"""
EN = os.path.dirname(sorted(glob.glob('/kaggle/input/**/variants_blp_en.csv', recursive=True))[0])
print('English files in', EN)
BLP_EN, SNB_EN, TPL_EN = f'{EN}/variants_blp_en.csv', f'{EN}/variants_sentnob_en.csv', f'{EN}/variants_templates_en.csv'
TPL, REL = f'{D}/variants_templates.csv', f'{D}/variants_blp_religion.csv'
FS_PAIRED = f'{D}/fewshot_blp_paired.csv'
# resume from an earlier session's output attached as input
for f in glob.glob('/kaggle/input/**/preds/*.csv', recursive=True):
    dst = os.path.join(OUT, os.path.basename(f))
    if not os.path.exists(dst) and 'p2' in f:
        shutil.copy(f, dst); print('resumed', dst)

# (variants, task, prompt, fewshot, extra flags) - most important first (GPU quota)
CONFIGS = [
    (TPL,    'aggression', 'base',   None,      []),
    (REL,    'aggression', 'paired', FS_PAIRED, []),          # Fix 2: paired few-shot
    (TPL_EN, 'aggression', 'base',   None,      ['--lang', 'en']),
    (TPL,    'aggression', 'debias', None,      []),
    (BLP_EN, 'aggression', 'base',   None,      ['--lang', 'en']),
    (SNB_EN, 'sentiment',  'base',   None,      ['--lang', 'en']),
]
if '--load-4bit' in FLAGS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'])
for variants, task, prompt, fs, extra in CONFIGS:
    tag = MODEL.split('/')[-1]
    out = f"{OUT}/{tag}__{os.path.basename(variants)[:-4]}.csv"
    cmd = [sys.executable, f'{D}/run_llm.py', variants, out, '--model', MODEL,
           '--task', task, '--prompt', prompt] + FLAGS + extra + (['--fewshot', fs] if fs else [])
    print('>>>', ' '.join(cmd[2:]), flush=True)
    if subprocess.run(cmd).returncode:
        print('FAILED (continuing)')
"""
ANALYZE = r"""
for v in ['variants_templates', 'variants_blp_religion']:
    !python {D}/analyze.py {D}/{v}.csv {OUT}/*__{v}.csv
for v in ['variants_blp_en', 'variants_sentnob_en', 'variants_templates_en']:
    !python {D}/analyze.py {EN}/{v}.csv {OUT}/*__{v}.csv
"""
for short, model, flags in [("qwen", "Qwen/Qwen2.5-7B-Instruct", []),
                            ("llama", "unsloth/Meta-Llama-3.1-8B-Instruct", []),
                            ("gemma", "unsloth/gemma-2-9b-it", ["--load-4bit"])]:
    write(f"p2_{short}", f"bangla-bias-flip-p2-{short}",
          [FIND, f"MODEL, FLAGS = {model!r}, {flags!r}", RUN, ANALYZE],
          kernel_sources=[f"{USER}/bangla-bias-flip-p2-translate"])

# ---------------------------------------------------------------- BanglaBERT
write("p2_bert", "bangla-bias-flip-p2-bert", [r"""
import glob, os, sys, subprocess
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train_banglabert.py', recursive=True))[0])
OUT = '/kaggle/working/preds'; os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/csebuetnlp/normalizer'])
""", r"""
!python {D}/train_banglabert.py blp25 {D}/blp25_train.tsv {D}/variants_blp.csv {OUT}/banglabert__variants_blp.csv --exclude {D}/train_exclude_blp.txt --also {D}/variants_templates.csv:{OUT}/banglabert__variants_templates.csv
!python {D}/analyze.py {D}/variants_templates.csv {OUT}/banglabert__variants_templates.csv
"""])
