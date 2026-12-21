"""Embed exactly the inspected crop copies with the active production backend.

Run on the production host against /tmp inspection copies. Inference only;
does not modify encoder weights, active galleries, or original photos.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

root = Path.cwd()
if not (root / "tomcat").is_dir():
    root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from tomcat.vision.backend import ModalBackend, get_backend


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-prefix", default="review")
    parser.add_argument("--input-region", default="whole_cat")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    backend = get_backend()
    if not isinstance(backend, ModalBackend):
        raise RuntimeError("Require configured production Modal backend")
    ping = backend.ping()
    if ping.get("encoder_revision") != "R6":
        raise RuntimeError(f"Encoder revision differs from expected R6: {ping.get('encoder_revision')}")
    batches, hashes = [], {}
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start+args.batch_size]
        images = []
        for row in batch:
            path = args.image_dir / f"{args.image_prefix}_{row['review_id']:03d}.jpg"
            hashes[str(row["review_id"])] = sha(path)
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        vectors = np.asarray(backend.embed_crops(images), dtype=np.float32)
        if vectors.shape != (len(batch), 512) or not np.isfinite(vectors).all():
            raise ValueError("Invalid backend embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Zero backend embeddings")
        batches.append(vectors/norms)
        print(f"Embedded {start+len(batch)}/{len(rows)}", flush=True)
    metadata = {"manifest_sha256": sha(args.manifest), "encoder_revision": ping["encoder_revision"],
                "crop_sha256": hashes, "crop_policy": "exact saved inspection image",
                "input_region": args.input_region,
                "transport": "configured ModalBackend.embed_crops"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, review_ids=np.array([r["review_id"] for r in rows]),
                        embeddings=np.concatenate(batches), metadata_json=np.array(json.dumps(metadata)))


if __name__ == "__main__":
    main()
