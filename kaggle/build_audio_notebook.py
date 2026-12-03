"""Build kaggle/audio.ipynb from the repo's audio source files (run after editing them).

    python kaggle/build_audio_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["vlm/layers.py", "vlm/audio_model.py", "vlm/audio.py", "train_audio.py", "eval_audio.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# tiny-vision v2.0 audio model: training on Kaggle

One Conformer encoder (~21M params, all our own weights) with a CTC speech head (BPE-256) and a
200-class FSD50K sound head. Trained on LibriSpeech 960 h (CC BY 4.0), Common Voice v1 English (CC0)
and the CC0/CC BY clips of FSD50K.

**Run it with "Save Version → Save & Run All (Commit)"** so it trains in the background for up to 12 h.
Every session continues from the newest `last.pt` it finds (in `/kaggle/working` or in a previous
version's output attached as an input). See `kaggle/README.md` for click-by-click steps.
"""),
code("""
# ---- settings (keep STEPS the same in every session: it defines the LR schedule)
STEPS = 120_000          # total optimizer steps for the whole run, across sessions
SESSION_HOURS = 11.5     # Kaggle kills a session at 12 h; we stop and save before that
import time, os, glob, subprocess
T0 = time.time()
!pip install -q av
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
NGPU = torch.cuda.device_count()
print("GPUs:", NGPU, "| CPUs:", os.cpu_count())
"""),
code("""
# ---- find the attached datasets (paths differ between Kaggle mount layouts, so search)
def find_dir(marker, max_depth=4):
    for depth in range(1, max_depth + 1):
        hits = glob.glob("/kaggle/input/" + "/".join(["*"] * depth))
        for h in hits:
            if os.path.basename(h) == marker:
                return os.path.dirname(h)
    return None

LS = find_dir("train-other-500")
FSD = find_dir("FSD50K.ground_truth")
CV = find_dir("cv-valid-train.csv")
LS = os.path.dirname(LS) if LS and os.path.basename(LS) == "LibriSpeech" else LS
print("LibriSpeech:", LS, "\\nFSD50K:", FSD, "\\nCommon Voice:", CV)
assert LS and FSD, "attach the LibriSpeech and FSD50K datasets (see kaggle/README.md)"
DATA = f"--librispeech {LS} --fsd50k {FSD}" + (f" --common-voice {CV}" if CV else "")
"""),
md("## Code (written from the repo by `kaggle/build_audio_notebook.py`)"),
code("""
os.makedirs("vlm", exist_ok=True)
open("vlm/__init__.py", "w").close()   # only the audio modules are needed here
""")]

for f in FILES:
    src = (ROOT / f).read_text()
    cells.append(code(f"%%writefile {f}\n" + src))

cells += [
md("## 1. Prepare (scan data, measure durations, train BPE-256); skipped when a previous manifest is attached"),
code("""
prev = sorted(glob.glob("/kaggle/input/*/manifest.json.gz") + glob.glob("/kaggle/input/*/*/manifest.json.gz"))
if prev and not os.path.exists("/kaggle/working/manifest.json.gz"):
    import shutil; shutil.copy(prev[-1], "/kaggle/working/manifest.json.gz"); print("reusing", prev[-1])
!python train_audio.py {DATA} --out /kaggle/working --prepare-only --resume
"""),
md("## 2. Train (resumes automatically; stops and saves `last.pt` before the 12 h limit)"),
code("""
left_h = SESSION_HOURS - (time.time() - T0) / 3600 - 0.6   # keep ~35 min for saving + the eval cell
launcher = f"torchrun --standalone --nproc_per_node={NGPU}" if NGPU > 1 else "python"
print(f"training for at most {left_h:.2f} h with {launcher}")
!{launcher} train_audio.py {DATA} --out /kaggle/working --resume --steps {STEPS} --time-limit-h {left_h:.3f}
"""),
md("## 3. Evaluate when the whole run has finished (WER test-clean/test-other, FSD50K mAP)"),
code("""
ck = torch.load("/kaggle/working/last.pt", map_location="cpu", weights_only=True)
print("step", ck["step"], "of", STEPS)
if ck["step"] >= STEPS:
    !python eval_audio.py --ckpt /kaggle/working/model.pt {DATA} --cpu-minutes 15 --out /kaggle/working/eval_audio.json
    !cat /kaggle/working/eval_audio.json
else:
    print("not finished yet: run another session (Save Version → Save & Run All) with this version's output attached")
!tail -n 5 /kaggle/working/eval_log.jsonl
!ls -la /kaggle/working
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle" / "audio.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", out)
