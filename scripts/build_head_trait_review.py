"""Create head-only inspection copies from blind normalized head boxes."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localizations", type=Path, nargs="+", required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, seen = [], set()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.localizations:
        for row in json.loads(path.read_text(encoding="utf-8")):
            key = int(row["review_id"])
            if key in seen:
                raise ValueError(f"Duplicate localization {key}")
            seen.add(key)
            box = row["head_box"]
            if box is None:
                rows.append({**row, "head_image": None})
                continue
            if (len(box) != 4 or not 0 <= box[0] < box[2] <= 1
                    or not 0 <= box[1] < box[3] <= 1):
                raise ValueError(f"Invalid head box {key}")
            source = args.image_dir/f"review_{key:03d}.jpg"
            with Image.open(source) as im:
                image = im.convert("RGB")
            w, h = image.size
            x1, y1, x2, y2 = box
            # Add context so approximate localization does not cut off ear tips.
            px, py = (x2-x1)*.08, (y2-y1)*.08
            pixel_box = (int(max(0, x1-px)*w), int(max(0, y1-py)*h),
                         int(min(1, x2+px)*w), int(min(1, y2+py)*h))
            head = image.crop(pixel_box)
            target = args.output_dir/f"head_{key:03d}.jpg"
            head.save(target, quality=95)
            rows.append({**row, "head_image": target.name, "pixel_box": list(pixel_box),
                         "head_size": list(head.size), "source_crop_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "head_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    rows.sort(key=lambda r:r["review_id"])
    visible = [r for r in rows if r["head_image"]]
    for start in range(0, len(visible), 12):
        sheet = Image.new("RGB", (1200, 960), "#eeeeee")
        for i, row in enumerate(visible[start:start+12]):
            with Image.open(args.output_dir/row["head_image"]) as im:
                head = ImageOps.contain(im, (292, 286))
            x, y = (i % 4)*300, (i//4)*320
            sheet.paste(head, (x+(300-head.width)//2, y+28+(286-head.height)//2))
            ImageDraw.Draw(sheet).text((x+8, y+7), f"ID {row['review_id']:03d}", fill="black")
        sheet.save(args.output_dir/f"head_sheet_{start//12+1:02d}.jpg", quality=95)
    (args.output_dir/"head_review_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "head_crops": len(visible)}))


if __name__ == "__main__":
    main()
