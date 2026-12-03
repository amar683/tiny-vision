# tiny-vision v2.0 vision on Kaggle

Everything runs from one notebook, [`vision.ipynb`](vision.ipynb), on Kaggle's free GPUs. It costs nothing.

All stages run in order:
- prep
- teacher features
- distill
- caption
- SCST
- eval

Each stage saves its progress and stops cleanly before Kaggle's 12-hour limit. If a session ends before training finishes, start a new one with the previous output attached, and it carries on where it stopped.

DINOv2 is downloaded during training only, as a teacher. The final model contains only our own weights.

## One-time setup

1. **Get the code onto Kaggle.** Use one of these:
   - **GitHub:** push the v2 code to the repo, and set `BRANCH` in the notebook's first code cell if it isn't `main`.
   - **Kaggle dataset:**
     1. Zip this repo folder, without `runs/`, `.venv/` or `dist/`.
     2. Go to kaggle.com → **Create → New Dataset**, upload the zip, and name it `tiny-vision-code`.
     3. In the notebook, add it as an input (step 4). The notebook finds it by itself.
2. **Create the notebook.** Go to kaggle.com → **Create → New Notebook**, then **File → Import Notebook** and upload `kaggle/vision.ipynb`.
3. **Settings** (right-hand panel, **Session options**):
   - **Accelerator:** set it to **GPU T4 x2**. P100 also works with a single GPU, but recent PyTorch builds may not support it, so prefer T4 x2.
   - **Internet:** turn it **on**. It's needed to download the DINOv2 teacher, the v1.0 model for comparison and, if you use GitHub, the code. Kaggle asks you to verify your phone number once to enable it.
   - **Persistence:** you can leave it off.
4. **Add the data.** Click **+ Add Input → Datasets**, search for each of these, and click **+**:

   | Dataset | What it gives | Size |
   |---|---|---|
   | `shtvkumar/karpathy-splits` | Karpathy split JSONs (`dataset_coco.json`, `dataset_flickr30k.json`) | ~0.2 GB |
   | `awsaf49/coco-2017-dataset` | COCO train2017 + val2017 images (= all 2014 train/val images) | ~27 GB |
   | `hsankesara/flickr-image-dataset` | Flickr30k images | ~9 GB |

   Inputs are mounted read-only and don't count toward your disk space. The notebook searches all inputs for the JSONs and images, so the folder names don't matter. If an image dataset is missing, the prep stage stops with a clear message.

## Run (and resume)

5. Click **Save Version** (top right). Choose **Save & Run All (Commit)**, then **Save**. The run continues even if you close the browser, and the GPU hours count toward your weekly quota.
6. When the version finishes, open it and click the **Output** tab, then look at the log at the end:
   - **`all stages done`**: go to step 8.
   - **`paused by the time limit ... attach its output and Save & Run All again`**: go to step 7.
7. **Resume:**
   1. In the notebook editor, click **+ Add Input → Your Work → Notebooks**.
   2. Pick this notebook (it attaches the latest version's output).
   3. Click **Save Version → Save & Run All** again.

   The pipeline finds the previous `tv2/` folder, copies what it still needs, and continues. Repeat this until it finishes.
8. **Download the model.** In the finished version's **Output** tab, download:
   - `tv2/final/`: `ckpt.pt`, `tokenizer.json` and `config.json`. This is the v2 model, about 60 MB.
   - `tv2/results.json`: COCO test CIDEr for v2 and v1.0, clean and with subtitles, plus the parameter count.
   - The log.

   Unzip it into `runs/v2_kaggle/` locally. Then `python eval.py --run runs/v2_kaggle --dataset jxie/coco_captions [--overlay]` and `python bench.py --model tiny-vision --run runs/v2_kaggle --device cpu` give the official numbers.

## Time and quota

These are estimates for T4 x2. The real speed is printed in the log as `img/s`.

| Stage | Time | Output size |
|---|---|---|
| prep (resize 155k images into shards) | ~15–25 min, CPU | ~4.5 GB |
| features (DINOv2, 2 views) | ~15–25 min | ~7.7 GB, deleted after distill |
| distill (40 epochs × 142k images) | ~3–5 h | 0.1 GB |
| caption (20 epochs of COCO) | ~1.5–2.5 h | 0.2 GB |
| SCST (8 epochs) | ~2–3 h | 0.2 GB |
| eval (5000 test images × 4) | ~10 min | — |

That's roughly 8–12 GPU hours in all: one session, or two if it pauses. The free weekly quota is about 30 GPU hours, and the audio model shares it. You can check how much is left under **Settings → Accelerator quota** on your Kaggle profile.

The output stays under Kaggle's 20 GB limit. Peak use is about 12.5 GB, during distillation.

## Knobs

Set them in `EXTRA_ARGS` in the notebook's first code cell:
- `--distill-epochs 30`, `--caption-epochs 15`, `--scst-epochs 5`: make the stages shorter if the quota is tight.
- `--caption-sources coco flickr30k`: also train the captioner on Flickr30k captions. By default only COCO is used, since the evaluation is on COCO.
- `--arch vit-10m`: the ~10M-parameter ViT fallback, if v2 misses the CIDEr gate. It's ~19M in total, and it needs a fresh distill. Use a new notebook, or delete `tv2/runs`.
- `--skip-v1-eval`: skip the v1.0 comparison eval.

## Local dry run

This runs the same code on tiny fake data on the CPU, a few steps per stage:

```bash
python kaggle/make_fake_inputs.py /tmp/tv_fake
```

```bash
python kaggle/pipeline.py --dry-run --input /tmp/tv_fake --work /tmp/tv_work/tv2 --device cpu
```
