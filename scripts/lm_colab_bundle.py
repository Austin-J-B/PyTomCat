"""Pack one lm_train.py stage into a tar.gz that a Colab GPU notebook can run or resume.

The bundle keeps the repo layout (scripts/, cache/tomcat_lm/...), so lm_train.py runs with
the same relative paths and a resumed run sees the same settings. It holds the trainer code,
the tokenizer, the corpus (sessions + token cache) and, when given, the run's checkpoint
folder and the model it starts from. The notebook (colab_train.ipynb, written next to the
bundle) mounts Google Drive, unpacks the bundle, trains, and copies checkpoints back to
Drive every few minutes so a disconnected session can resume.

    python scripts/lm_colab_bundle.py --name syn0 \
        --corpus cache/tomcat_lm/public/synthetic/corpus \
        --output-run cache/tomcat_lm/experiments/syn0_synthetic \
        --train-args "--width 320 ... --steps 150000"

Nothing is uploaded: the bundle is written under cache/tomcat_lm/colab/.
"""
from __future__ import annotations

import argparse
import json
import shlex
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["lm_train.py", "pretrain_ccc_causal.py", "lm_tokenizer.py", "feeding_domain_model.py",
        "ccc_emoji_tokenizer.py", "pretrain_feeding_encoder.py"]
CORPUS_FILES = ["sessions.jsonl", "cat_lines_train.jsonl", "cat_quiz.jsonl"]
RUN_FILES = ["checkpoint.pt", "model_best.pt", "model.pt"]
OUT = ROOT / "cache" / "tomcat_lm" / "colab"


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def corpus_members(corpus: Path, tokenizer: Path) -> list[Path]:
    files = [corpus / f for f in CORPUS_FILES if (corpus / f).exists()]
    cache = corpus / f"token_cache_{tokenizer.stem}.npz"
    if cache.exists():
        files.append(cache)
    else:
        print(f"note: {rel(cache)} is missing; the trainer will tokenize on Colab first")
    return files


def notebook(bundle_name: str) -> dict:
    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": src.strip("\n").splitlines(keepends=True)}

    def md(src):
        return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}

    cells = [
        md("""
# TomCat LM: one training stage on a Colab GPU
Runtime > Change runtime type > GPU (A100 or L4). Put the bundle in Google Drive under
`MyDrive/tomcat_lm_colab/`, then run the cells in order. Checkpoints are copied back to that
Drive folder every few minutes; if the session disconnects, run every cell again and it resumes.
"""),
        code("!nvidia-smi"),
        code(f"""
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/tomcat_lm_colab'
BUNDLE = f'{{DRIVE}}/{bundle_name}'
WORK = '/content/pt'
"""),
        code("""
import json, os, shutil, subprocess, tarfile, threading, time
if not os.path.exists(f'{WORK}/bundle.json'):
    os.makedirs(WORK, exist_ok=True)
    t = time.time()
    with tarfile.open(BUNDLE) as tar:
        tar.extractall(WORK)
    print(f'unpacked in {time.time() - t:.0f}s')
spec = json.load(open(f'{WORK}/bundle.json'))
RUN = spec['output_run']
SAVED = f"{DRIVE}/runs/{spec['name']}"
os.makedirs(SAVED, exist_ok=True)
os.makedirs(f'{WORK}/{RUN}', exist_ok=True)
# A checkpoint saved to Drive by an earlier Colab session is newer than the one in the bundle.
for f in ('checkpoint.pt', 'model_best.pt'):
    if os.path.exists(f'{SAVED}/{f}'):
        shutil.copy2(f'{SAVED}/{f}', f'{WORK}/{RUN}/{f}')
        print('restored', f, 'from Drive')
print(json.dumps(spec, indent=1))
"""),
        code("""
def sync_to_drive():
    # Copy to a temp name and rename, so Drive never holds half a checkpoint.
    for name in os.listdir(f'{WORK}/{RUN}'):
        src = f'{WORK}/{RUN}/{name}'
        if os.path.isfile(src) and (not os.path.exists(f'{SAVED}/{name}')
                                    or os.path.getmtime(src) > os.path.getmtime(f'{SAVED}/{name}')):
            shutil.copy2(src, f'{SAVED}/{name}.tmp')
            os.replace(f'{SAVED}/{name}.tmp', f'{SAVED}/{name}')

stop = threading.Event()
def loop():
    while not stop.wait(300):
        try:
            sync_to_drive()
        except Exception as e:
            print('sync failed:', e)
threading.Thread(target=loop, daemon=True).start()

args = ['python', '-u', 'scripts/lm_train.py', *spec['train_args'], '--output', RUN]
if os.path.exists(f'{WORK}/{RUN}/checkpoint.pt'):
    args.append('--resume')
print(' '.join(args))
with open(f'{SAVED}/colab_log.txt', 'a') as log:
    p = subprocess.Popen(args, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    for line in p.stdout:
        print(line, end='')
        log.write(line)
        log.flush()
    code = p.wait()
stop.set()
sync_to_drive()
print('exit code', code, '- outputs are in', SAVED)
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="short run name; also the Drive folder name for its outputs")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("cache/tomcat_lm/corpus_v2/tokenizer_6000.json"))
    ap.add_argument("--output-run", type=Path, required=True,
                    help="the run folder lm_train writes (packed too if it already has a checkpoint)")
    ap.add_argument("--train-args", required=True,
                    help="lm_train.py arguments except --output/--resume (include --corpus/--tokenizer as usual)")
    ap.add_argument("--extra", type=Path, nargs="*", default=[],
                    help="more files or folders to pack, e.g. the --init-from model or a --replay-corpus")
    args = ap.parse_args()

    train_args = shlex.split(args.train_args)
    if any(a in ("--output", "--resume", "--pause-file") for a in train_args):
        ap.error("--train-args must not contain --output, --resume or --pause-file")
    members = [ROOT / "scripts" / f for f in CODE] + [args.tokenizer] + corpus_members(args.corpus, args.tokenizer)
    members += [args.output_run / f for f in RUN_FILES if (args.output_run / f).exists()]
    for extra in args.extra:
        members += sorted(p for p in extra.rglob("*") if p.is_file()) if extra.is_dir() else [extra]
    for m in members:
        if not m.exists():
            ap.error(f"missing: {m}")

    OUT.mkdir(parents=True, exist_ok=True)
    bundle = OUT / f"{args.name}.tar.gz"
    spec = {"name": args.name, "output_run": rel(args.output_run), "train_args": train_args,
            "files": [rel(m) for m in members]}
    spec_path = OUT / f"{args.name}.bundle.json"
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    total = sum(m.stat().st_size for m in members)
    print(f"packing {len(members)} files, {total / 1e9:.2f} GB before compression")
    with tarfile.open(bundle, "w:gz", compresslevel=1) as tar:
        for m in members:
            tar.add(m, arcname=rel(m))
            print("  +", rel(m), f"{m.stat().st_size / 1e6:,.0f} MB", flush=True)
        tar.add(spec_path, arcname="bundle.json")
    nb = OUT / "colab_train.ipynb"
    nb.write_text(json.dumps(notebook(bundle.name), indent=1), encoding="utf-8")
    print(json.dumps({"bundle": rel(bundle), "gigabytes": round(bundle.stat().st_size / 1e9, 2),
                      "notebook": rel(nb)}))


if __name__ == "__main__":
    main()
