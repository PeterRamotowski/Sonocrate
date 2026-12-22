"""Generate reproducible artwork or use a catalog-local image selected by the user."""

from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw, UnidentifiedImageError

from sonocrate.catalog import Conflict

PALETTES = {
    "jade": ("#143330", "#73d8a2", "#f1eda1"),
    "amber": ("#652427", "#ff8661", "#ffe1aa"),
    "indigo": ("#28234f", "#aa9fff", "#f68a7a"),
}


def import_art(data, source):
    if len(source) > 8_000_000:
        raise Conflict("Choose a PNG or JPEG under 8 MB.")
    try:
        with Image.open(BytesIO(source), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 16_000_000:
                raise Conflict("Choose an image under 16 megapixels.")
            image.thumbnail((1800, 1800))
            buffer = BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=94)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise Conflict("Invalid cover image.") from exc
    payload = buffer.getvalue()
    key = sha256(payload).hexdigest()
    folder = data / "covers"
    folder.mkdir(exist_ok=True)
    file = folder / key
    if not file.exists():
        with file.open("xb") as f:
            f.write(payload)
    return key


def cover(data, title, style):
    seed = sha256(title.encode()).digest()
    if style == "auto":
        style = list(PALETTES)[seed[0] % len(PALETTES)]
    if style not in PALETTES:
        if len(style) != 64 or any(c not in "abcdef0123456789" for c in style):
            raise Conflict("Invalid artwork reference")
        path = data / "covers" / style
        if (
            not path.is_file()
            or path.is_symlink()
            or sha256(payload := path.read_bytes()).hexdigest() != style
        ):
            raise Conflict("Missing or modified cover image.")
        return payload
    bg, fg, accent = PALETTES[style]
    im = Image.new("RGB", (1200, 1200), bg)
    draw = ImageDraw.Draw(im)
    for i in range(32):
        x = 150 + 30 * i
        h = 90 + int(370 * seed[i] / 255)
        draw.rounded_rectangle(
            (x, 600 - h, x + 19, 600 + h), radius=10, fill=fg if i < 20 else accent
        )
    out = BytesIO()
    im.save(out, "JPEG", quality=95)
    return out.getvalue()
