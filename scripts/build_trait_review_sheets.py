"""Build numbered, name-blind visual review sheets from existing crop metadata.

Run against the production photo archive with a locally prepared manifest.
Only reads original photos; writes cropped inspection copies to output-dir.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--photo-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    photo_files = {p.stem.casefold(): p for p in args.photo_root.iterdir() if p.is_file()}
    width, height = 340, 340
    sheet = None
    missing = []
    for i, row in enumerate(rows):
        if i % 16 == 0:
            sheet = Image.new("RGB", (width * 4, height * 4), "#dddddd")
        source = photo_files.get(f"sn{row['serial']:04d}")
        if source is None:
            missing.append(row["review_id"])
            crop = Image.new("RGB", (320, 300), "#888888")
        else:
            with Image.open(source) as im:
                image = im.convert("RGB")
            cx, cy, w, h = [float(v) for v in row["box"].split()]
            iw, ih = image.size
            box = (max(0, int((cx-w/2)*iw)), max(0, int((cy-h/2)*ih)),
                   min(iw, int((cx+w/2)*iw)), min(ih, int((cy+h/2)*ih)))
            crop = image.crop(box)
            crop.save(args.output_dir / f"review_{row['review_id']:03d}.jpg", quality=95)
        tile = Image.new("RGB", (width, height), "#eeeeee")
        thumb = ImageOps.contain(crop, (width-8, height-30))
        tile.paste(thumb, ((width-thumb.width)//2, 26+(height-30-thumb.height)//2))
        ImageDraw.Draw(tile).text((10, 5), f"ID {row['review_id']:03d}", fill="black")
        sheet.paste(tile, ((i % 4)*width, ((i % 16)//4)*height))
        if i % 16 == 15 or i == len(rows)-1:
            sheet.save(args.output_dir / f"sheet_{i//16+1:02d}.jpg", quality=95)
    (args.output_dir / "missing.json").write_text(json.dumps(missing))
    print(json.dumps({"rows": len(rows), "missing": missing}))


if __name__ == "__main__":
    main()
