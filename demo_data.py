"""Build fictional collectible variants from public-domain woodblock prints."""

from pathlib import Path
import csv
import random
import tempfile

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
ART = (
    ("parrots", "Branch Parrots", "#a85134"),
    ("waxwing", "Waxwing & Maple", "#54705b"),
    ("egret", "Little Egret", "#455f64"),
    ("wagtail", "Wagtail & Lotus", "#7d6551"),
    ("owl", "Crescent Owl", "#354b52"),
    ("songbird", "Plum Songbird", "#7b545a"),
)
VARIANTS = ("Archive print", "Warm scan", "Cool scan", "Reference scan")


def make_scan(art: str, title: str, ink: str, plate: int, variant: int, dst: Path):
    width, height = 360, 490
    color = [(244, 232, 204), (254, 234, 197), (225, 235, 218), (238, 233, 217)][variant]
    card = Image.new("RGB", (width, height), color)
    style = ImageDraw.Draw(card)
    style.rectangle((6, 6, width - 7, height - 7), outline=ink, width=3)
    style.rectangle((12, 12, width - 13, height - 13), outline=ink, width=1)
    with Image.open(ROOT / "demo" / "art" / f"{art}.jpg") as image:
        image = image.convert("RGB")
    photo = ImageOps.fit(image, (318, 351), centering=(.5, .37))
    if variant == 1:
        photo = Image.blend(ImageEnhance.Contrast(photo).enhance(1.1),
                            Image.new("RGB", photo.size, "#daaa64"), .17)
    elif variant == 2:
        photo = Image.blend(photo, Image.new("RGB", photo.size, "#65918d"), .17)
    elif variant == 3:
        photo = ImageEnhance.Color(photo).enhance(.84)
        photo = photo.rotate(1.6, Image.Resampling.BICUBIC, fillcolor=color)
    card.paste(photo, (21, 56))
    style.rectangle((20, 55, 339, 407), outline=ink, width=1)
    sans = ROOT / "ui" / "fonts" / "dm-sans.ttf"
    title_font = ImageFont.truetype(str(ROOT / "ui" / "fonts" / "fraunces.ttf"), 27)
    metadata = ImageFont.truetype(str(sans), 13)
    style.text((21, 31), "A V I A R Y   P L A T E S", font=metadata, fill=ink)
    style.text((339, 31), f"№ {plate:02d}", font=metadata, anchor="ra", fill=ink)
    style.text((width / 2, 423), title, font=title_font, anchor="ma", fill="#242920")
    style.text((width / 2, 458), "FIELD INDEX COLLECTION", anchor="ma", font=metadata, fill=ink)
    if variant == 3:
        rng = random.Random(plate)
        card = card.rotate(rng.uniform(-2.3, -.8), resample=Image.Resampling.BICUBIC, fillcolor=color)
    card.save(dst, quality=90, optimize=True)


def prepare_demo(path: Path):
    if (path / "catalogue.csv").is_file() and (path / "queries.csv").is_file():
        return path / "catalogue.csv", path / "queries.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aviary-") as temp:
        stage = Path(temp) / "demo"
        images = stage / "images"
        images.mkdir(parents=True)
        cards, queries = [], []
        for plate, (group, title, ink) in enumerate(ART, 1):
            for index, variant in enumerate(VARIANTS):
                key = f"AV{plate:02d}-{('A', 'B', 'C', 'Q')[index]}"
                name = f"{key}.jpg"
                make_scan(group, title, ink, plate, index, images / name)
                row = (key, title, group, "Aviary Plates", variant, f"images/{name}")
                (queries if index == 3 else cards).append(row)
        for name, rows in (("catalogue.csv", cards), ("queries.csv", queries)):
            with (stage / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("id", "title", "group", "collection", "variant", "image"))
                writer.writerows(rows)
        try:
            stage.rename(path)
        except OSError:
            if not (path / "queries.csv").exists():
                raise
    return path / "catalogue.csv", path / "queries.csv"
