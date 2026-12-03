"""Build a tiny fake /kaggle/input for a local dry run of kaggle/pipeline.py.

Same layout quirks as the real datasets: Karpathy JSONs with COCO 2014 file names, COCO
images under 2017 names (000000xxxxxx.jpg in train2017/val2017, plus an ignored test2017),
Flickr30k images as <id>.jpg. Images are the synthetic shapes from vlm/data.py.

  python kaggle/make_fake_inputs.py /tmp/fake_input
  python kaggle/pipeline.py --dry-run --input /tmp/fake_input --work /tmp/fake_work/tv2 --device cpu
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlm.data import make_shape_image  # noqa: E402

SPLITS = {"train": 48, "restval": 16, "val": 16, "test": 16}


def main(root):
    root = Path(root)
    rng = random.Random(0)
    coco, flickr = [], []
    for split, n in SPLITS.items():
        for _ in range(n):
            cid = len(coco) + 100
            img, cap = make_shape_image(rng, size=rng.choice([300, 360]))
            img = img.resize((img.width + rng.randint(0, 120), img.height))   # non-square, like photos
            sub = rng.choice(["train2017", "val2017"])
            p = root / "coco-2017-dataset" / "coco2017" / sub / f"{cid:012d}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            img.save(p)
            name = f"COCO_{'val' if sub == 'val2017' else 'train'}2014_{cid:012d}.jpg"
            coco.append({"filepath": sub.replace("2017", "2014"), "filename": name, "cocoid": cid, "split": split,
                         "sentences": [{"raw": cap.replace(" .", "."), "tokens": cap.split()} for _ in range(5)]})
        for _ in range(max(2, n // 4)):
            fid = 1000000 + len(flickr)
            img, cap = make_shape_image(rng, size=320)
            p = root / "flickr-image-dataset" / "flickr30k_images" / "flickr30k_images" / f"{fid}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            img.save(p)
            flickr.append({"filename": f"{fid}.jpg", "split": "train" if split == "restval" else split,
                           "sentences": [{"raw": cap, "tokens": cap.split()}] * 5})
    t = root / "coco-2017-dataset" / "coco2017" / "test2017"
    t.mkdir(parents=True, exist_ok=True)
    make_shape_image(rng)[0].save(t / "000000000100.jpg")   # same id as a train image: must be ignored
    k = root / "karpathy-splits"
    k.mkdir(parents=True, exist_ok=True)
    (k / "dataset_coco.json").write_text(json.dumps({"images": coco, "dataset": "coco"}))
    (k / "dataset_flickr30k.json").write_text(json.dumps({"images": flickr, "dataset": "flickr30k"}))
    print(f"fake inputs in {root}: {len(coco)} coco, {len(flickr)} flickr images")


if __name__ == "__main__":
    main(sys.argv[1])
