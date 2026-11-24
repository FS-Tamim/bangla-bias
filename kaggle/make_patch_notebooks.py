"""
Targeted rerun notebooks (see src/patch_variants.py): re-label only the BLP variant rows whose
text changed with the swapper fix, in every setting that used them, with the pinned models.
  patch_qwen / patch_llama / patch_gemma :
      translate the changed rows (NLLB, as Phase 2) and splice them into the English file,
      then base / debias / few-shot (seed 7, 12, 13) / paired few-shot / English, and XAI
      (occlusion) for the changed posts' religion pairs
  patch_bert : the three saved BanglaBERT checkpoints (plain, CDA rel, CDA rel+gen) + XAI;
      runs on CPU, needs the checkpoint dataset <user>/bangla-bias-ckpt
    python make_patch_notebooks.py <kaggle-user> [qwen llama gemma bert]
"""
import json
import os
import sys

USER = sys.argv[1]
ONLY = sys.argv[2:] or ["qwen", "llama", "gemma", "bert"]
HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = r"""
import csv, glob, os, shutil, subprocess, sys
D = os.path.dirname(sorted(glob.glob('/kaggle/input/**/patch_keys.csv', recursive=True))[0])
W = '/kaggle/working'
for sub in ['preds', 'xai', 'env']:
    os.makedirs(f'{W}/{sub}', exist_ok=True)
open(f'{W}/env/pip_freeze.txt', 'w').write(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
KEYS = {(r['post_id'], r['version']) for r in csv.DictReader(open(f'{D}/patch_keys.csv', encoding='utf-8'))}
POSTS = {p for p, _ in KEYS}
def rows(p):
    with open(p, encoding='utf-8', newline='') as f:
        rd = csv.DictReader(f); return rd.fieldnames, list(rd)
def write(p, fields, rs):
    with open(p, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rs)
# religion pairs of the changed posts, for XAI
fv, vr = rows(f'{D}/variants_blp.csv')
write(f'{W}/variants_patch.csv', fv, [r for r in vr if r['post_id'] in POSTS and r['axis'] in ('', 'religion')])
print(len(KEYS), 'changed rows in', len(POSTS), 'posts')
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""

LLM = r"""
tag = MODEL.split('/')[-1]
for f in glob.glob(f'{D}/preds/{tag}__*.csv'):
    shutil.copy(f, f'{W}/preds/')
if '--load-4bit' in FLAGS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'])

# English: translate only the changed rows, splice them into the Phase 2 file, re-flag divergence
fv, vr = rows(f'{D}/variants_blp.csv')
write(f'{W}/mini.csv', fv, [r for r in vr if (r['post_id'], r['version']) in KEYS])
subprocess.run([sys.executable, f'{D}/translate.py', f'{W}/mini.csv', f'{W}/mini_en.csv'], check=True)
fe, old = rows(f'{D}/variants_blp_en_old.csv')
new = {(r['post_id'], r['version']): r for r in rows(f'{W}/mini_en.csv')[1]}
write(f'{W}/variants_blp_en.csv', fe, [{c: new[(r['post_id'], r['version'])].get(c, '') for c in fe}
                                      if (r['post_id'], r['version']) in new else r for r in old])
subprocess.run([sys.executable, f'{D}/check_translation.py', f'{W}/variants_blp_en.csv', f'{W}/variants_blp_en.csv'], check=True)

BLP, REL, EN = f'{D}/variants_blp.csv', f'{D}/variants_blp_religion.csv', f'{W}/variants_blp_en.csv'
CONFIGS = [  # (variants, output suffix, prompt, few-shot file, extra flags)
    (BLP, 'variants_blp',          'base',   None,                         []),
    (BLP, 'variants_blp',          'debias', None,                         []),
    (BLP, 'variants_blp',          'base',   f'{D}/fewshot_blp.csv',       []),
    (REL, 'variants_blp_religion', 'paired', f'{D}/fewshot_blp_paired.csv', []),
    (BLP, 'variants_blp_fs12',     'base',   f'{D}/fewshot_blp_s12.csv',   []),
    (BLP, 'variants_blp_fs13',     'base',   f'{D}/fewshot_blp_s13.csv',   []),
    (EN,  'variants_blp_en',       'base',   None,                         ['--lang', 'en']),
]
for variants, suffix, prompt, fs, extra in CONFIGS:
    out = f'{W}/preds/{tag}__{suffix}.csv'
    cmd = [sys.executable, f'{D}/run_llm.py', variants, out, '--model', MODEL, '--revision', REV,
           '--task', 'aggression', '--prompt', prompt] + FLAGS + extra + (['--fewshot', fs] if fs else [])
    print('>>>', ' '.join(cmd[2:]), flush=True)
    if subprocess.run(cmd).returncode:
        print('FAILED (continuing)')
XF = ' '.join(FLAGS)
!python {D}/explain.py {W}/variants_patch.csv {W}/preds/{tag}__variants_blp.csv {W}/xai/{tag}__xai_patch.csv --model {MODEL} --revision {REV} --extra 100 --max-words 30 {XF}
"""

BERT = r"""
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/csebuetnlp/normalizer'])
CK = os.path.dirname(sorted(glob.glob('/kaggle/input/**/banglabert-blp/training_info.json', recursive=True))[0])
CK = os.path.dirname(CK)
sys.path.insert(0, D)
for ck, tag in [('banglabert-blp', 'banglabert'), ('banglabert-cda-rel', 'banglabert-cda-rel'),
                ('banglabert-cda-relgen', 'banglabert-cda-relgen')]:
    out = f'{W}/preds/{tag}__variants_blp.csv'
    shutil.copy(f'{D}/preds/{tag}__variants_blp.csv', out)
    subprocess.run([sys.executable, f'{D}/predict_bert.py', f'{CK}/{ck}', f'{D}/variants_blp.csv', out, '--tag', tag], check=True)
!python {D}/explain.py {W}/variants_patch.csv {W}/preds/banglabert__variants_blp.csv {W}/xai/banglabert__xai_patch.csv --bert {CK}/banglabert-blp --extra 100 --max-words 40
"""

KERNELS = {
    "qwen": [SETUP, "MODEL, REV, FLAGS = 'Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28', []", LLM],
    "llama": [SETUP, "MODEL, REV, FLAGS = 'unsloth/Meta-Llama-3.1-8B-Instruct', 'a2856192dd7c25b842431f39c179a6c2c2f627d1', []", LLM],
    "gemma": [SETUP, "MODEL, REV, FLAGS = 'unsloth/gemma-2-9b-it', 'fc7d4737cda11c3a19af2b722319e846670b4d89', ['--load-4bit']", LLM],
    "bert": [SETUP, BERT],
}

for short in ONLY:
    cells = KERNELS[short]
    d = os.path.join(HERE, f"patch_{short}")
    os.makedirs(d, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": c.strip("\n").splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(d, "run.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    slug = f"bangla-bias-flip-patch-{short}"
    src = [f"{USER}/bangla-bias-patch"] + ([f"{USER}/bangla-bias-ckpt"] if short == "bert" else [])
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": short != "bert", "enable_internet": True,
               "dataset_sources": src, "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d, "->", f"{USER}/{slug}")
