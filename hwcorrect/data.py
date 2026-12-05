"""Image preprocessing, synthetic handwritten-equation rendering, augmentation and batching."""
import random
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

from .config import HEIGHT, WIDTH


# --------------------------------------------------------------------------- preprocessing
def preprocess_line(image):
    """Any line image -> HEIGHT x WIDTH uint8 array, white ink on black, left aligned.
    The same function is used for training data and for images read at inference time."""
    gray = np.asarray(ImageOps.exif_transpose(image).convert('L'), dtype=np.uint8)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    ink = 255 - gray if np.median(border) > 127 else gray.copy()   # light page -> invert
    yy, xx = np.where(ink > 50)
    if len(xx) < 8:
        raise ValueError('The image is blank or has insufficient contrast.')
    glyph = Image.fromarray(ink[yy.min():yy.max() + 1, xx.min():xx.max() + 1])
    scale = min((HEIGHT - 8) / glyph.height, (WIDTH - 8) / glyph.width)
    glyph = glyph.resize((max(1, round(glyph.width * scale)), max(1, round(glyph.height * scale))),
                         Image.Resampling.BILINEAR)
    canvas = Image.new('L', (WIDTH, HEIGHT), 0)
    canvas.paste(glyph, (4, (HEIGHT - glyph.height) // 2))
    return np.asarray(canvas, dtype=np.uint8).copy()


def fits_width(text):
    """CTC needs one time step per character plus a blank between repeated characters.
    The model outputs WIDTH // 4 time steps."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:])) <= WIDTH // 4


# --------------------------------------------------------------------------- synthetic lines
def draw_synthetic_line(text, digit_images, digit_labels, seed, digit_indices=None):
    """Render `text` like handwriting: MNIST images for digits, random pen strokes for
    x + - = %, variable gaps, uneven stroke width, crossed 7s and a random shear.
    Returns black ink on a white background."""
    rng = np.random.default_rng(seed)
    if digit_indices is None:
        digit_indices = {d: np.flatnonzero(digit_labels == d) for d in range(10)}
    widths = []
    for ch in text:
        if ch == '=':
            widths.append(int(rng.integers(24, 48)))
        elif ch in '+-':
            widths.append(int(rng.integers(16, 36)))
        elif ch == ' ':
            widths.append(int(rng.integers(20, 45)))   # word gap, no ink
        else:
            widths.append(int(rng.integers(18, 30)))
    gaps = []
    for a, b in zip(text, text[1:]):
        big = a in '=+-' or b in '=+-'
        lo, hi = (4, 40) if big else (0, 10)
        if rng.random() < 0.15:
            hi += 40                                      # occasional wide spacing, like real pages
        gaps.append(int(rng.integers(lo, hi + 1)))
    gaps.append(0)
    canvas = Image.new('L', (sum(widths) + sum(gaps) + 24, 48), 0)
    draw = ImageDraw.Draw(canvas)
    left = 8
    stroke_base = int(rng.integers(2, 5))
    base_mid = int(rng.integers(21, 28))

    def j(k=2):
        return int(rng.integers(-k, k + 1))

    for ch, width, gap in zip(text, widths, gaps):
        stroke = max(1, stroke_base + j(1))
        mid = base_mid + j(2)
        if ch.isdigit():
            glyph = Image.fromarray(digit_images[int(rng.choice(digit_indices[int(ch)]))])
            if rng.random() < 0.35:
                thinner = glyph.filter(ImageFilter.MinFilter(3))
                if np.asarray(thinner, np.float32).sum() > 0.15 * np.asarray(glyph, np.float32).sum():
                    glyph = thinner
            elif rng.random() < 0.3:
                glyph = glyph.filter(ImageFilter.MaxFilter(3))
            box = glyph.getbbox()
            if box:
                glyph = glyph.crop(box)
            height = int(rng.integers(24, 35))
            target_w = min(width - 2, max(8, round(glyph.width / glyph.height * height)))
            glyph = glyph.resize((target_w, height), Image.Resampling.BILINEAR)
            top = int(rng.integers(4, 12))
            x0 = left + (width - target_w) // 2
            canvas.paste(glyph, (x0, top), glyph)
            if ch == '7' and rng.random() < 0.35:      # European crossed seven
                cy = top + height // 2 + j(2)
                draw.line([(x0 + target_w * 0.2, cy), (x0 + target_w * 0.9, cy + j(2))], fill=255, width=stroke)
        elif ch == 'x':
            s = int(rng.integers(7, 12))
            draw.line([(left + 3 + j(), mid - s + j()), (left + width - 4 + j(), mid + s + j())], fill=255, width=stroke)
            draw.line([(left + width - 4 + j(), mid - s + j()), (left + 3 + j(), mid + s + j())], fill=255, width=stroke)
        elif ch in '+-':
            x1, x2 = left + 2 + j(), left + width - 3 + j()
            draw.line([(x1, mid + j(2)), (x2, mid + j(3))], fill=255, width=stroke)
            if ch == '+':
                cx = (x1 + x2) // 2 + j()
                s = int(rng.integers(7, 11))
                draw.line([(cx + j(), mid - s), (cx + j(), mid + s)], fill=255, width=stroke)
        elif ch == '=':
            sep = int(rng.integers(3, 8))
            tilt = j(3)
            for dy, shrink in [(-sep, rng.integers(0, 8)), (sep, rng.integers(0, 8))]:
                x1 = left + 2 + int(rng.integers(0, 6))
                x2 = left + width - 3 - int(shrink)
                draw.line([(x1, mid + dy + j(1)), (x2, mid + dy + tilt + j(1))], fill=255, width=stroke)
        elif ch == '%':
            r = int(rng.integers(3, 6))
            cx1 = left + 3 + j(1)
            cy1 = mid - 7 + j(1)
            draw.ellipse([cx1, cy1 - r, cx1 + 2 * r, cy1 + r], outline=255, width=max(1, stroke - 1))
            draw.line([(left + width - 4 + j(), mid - 11 + j()), (left + 3 + j(), mid + 11 + j())], fill=255, width=stroke)
            cx2 = left + width - 4 - 2 * r + j(1)
            cy2 = mid + 7 + j(1)
            draw.ellipse([cx2, cy2 - r, cx2 + 2 * r, cy2 + r], outline=255, width=max(1, stroke - 1))
        left += width + gap
    canvas = canvas.crop((0, 0, left + 8, 48))
    shear = float(rng.uniform(-0.25, 0.25))
    canvas = canvas.transform(canvas.size, Image.Transform.AFFINE, (1, shear, -shear * 24, 0, 1, 0),
                              resample=Image.Resampling.BILINEAR, fillcolor=0)
    return ImageOps.invert(canvas)


def draw_separator(ch, rng):
    """Black-on-white 48-px-high glyph for '/' or '·'."""
    w = int(rng.integers(6, 28)) if ch == '/' else int(rng.integers(10, 18))
    im = Image.new('L', (w, 48), 255)
    d = ImageDraw.Draw(im)
    s = int(rng.integers(2, 5))
    if ch == '/':
        d.line([(w - 3 + int(rng.integers(-2, 3)), int(rng.integers(2, 10))),
                (2 + int(rng.integers(-2, 3)), int(rng.integers(38, 46)))], fill=0, width=s)
    else:
        r = int(rng.integers(2, 4))
        cx = w // 2 + int(rng.integers(-2, 3))
        cy = int(rng.integers(20, 29))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=0)
    return im


def draw_line_ext(text, images, labels, seed, idx):
    """draw_synthetic_line for each chunk, with hand-drawn '/' and '·' between chunks."""
    rng = np.random.default_rng(seed)
    pieces = []
    for k, p in enumerate(re.split(r'([/·])', text)):
        if not p:
            continue
        im = draw_separator(p, rng) if p in ('/', '·') else draw_synthetic_line(p, images, labels, seed + k * 7919, idx)
        a = np.asarray(im.convert('L'))
        if a.shape[0] != 48:
            a = np.asarray(Image.fromarray(a).resize((a.shape[1], 48)))
        pieces.append(a)
    return Image.fromarray(np.hstack(pieces))


# --------------------------------------------------------------------------- synthetic texts
def generate_equations(count, seed, used=None):
    """Unique linear equations in x in eight forms, e.g. '3x+5=20', '7=-2x+1', '4x-3=2x+9'.
    `used` is shared between splits so train and validation never contain the same equation."""
    rng = np.random.default_rng(seed)
    used = set() if used is None else used
    result = []

    def term(value):
        return f'+{value}' if value >= 0 else str(value)

    while len(result) < count:
        a = int(rng.integers(1, 20))
        b = int(rng.integers(-30, 31))
        c = int(rng.integers(-50, 100))
        form = int(rng.integers(0, 8))
        if form == 0:
            text = f'{a}x{term(b)}={c}'
        elif form == 1:
            text = f'{c}={a}x{term(b)}'
        elif form == 2:
            other = int(rng.integers(1, 20))
            if a == other:
                continue
            text = f'{a}x{term(b)}={other}x{term(c)}'
        elif form == 3:
            text = f'{b}-{a}x={c}'
        elif form == 4:
            text = f'{b}+{a}x={c}'
        elif form == 5:
            text = f'{a}x={c}'
        elif form == 6:
            text = f'-{a}x{term(b)}={c}'
        else:
            text = f'{c}={b}-{a}x'
        if text in used:
            continue
        used.add(text)
        result.append(text)
    return result


def slash_texts(n, seed):
    """Lines with '/' and '·', plus fragments ('x=', '=3', '30') that look like pieces of
    stacked fractions."""
    r = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        a, b, c = [int(r.integers(1, 100)) for _ in range(3)]
        d = int(r.integers(1, 13))
        t = [f'{a}/{b}=x/{c}', f'x/{c}={a}/{b}', f'{a}/{b}={c}/x', f'x={a}·{c}', f'x={a}/{b}',
             f'{a}·{c}', f'{a}/{b}', f'{d}x={a}·{b}', f'{a}·{b}={c}x', f'x={a}·{b}={c}',
             f'{a}x/{b}={c}', 'x=', f'={d}', f'{a}', f'x={d}', f'{a}·{b}·{c}', f'x/1{d}',
             f'{a}/1{d}={b}/x', f'{a}/{b}=x/1{d}'][int(r.integers(0, 19))]
        if fits_width(t):
            out.append(t)
    return out


def percent_texts(n, seed):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a, b = int(r.integers(1, 100)), int(r.integers(1, 500))
        out.append([f'{a}%', f'{a}% {b}', f'{a}%={b}', f'{b} {a}%', f'x={a}%'][int(r.integers(0, 5))])
    return out


def synthetic_split(count, images, labels, seed, used):
    """`count` random equations rendered and preprocessed -> (arrays, texts)."""
    texts = generate_equations(count, seed, used)
    indices = {d: np.flatnonzero(labels == d) for d in range(10)}
    arrays = [preprocess_line(draw_synthetic_line(text, images, labels, seed + i * 17, indices))
              for i, text in enumerate(texts)]
    return np.stack(arrays), texts


def render_split(texts, images, labels, seed):
    """Render any list of texts (may contain '/' and '·') -> (arrays, texts)."""
    idx = {d: np.flatnonzero(labels == d) for d in range(10)}
    arrays = [preprocess_line(draw_line_ext(t, images, labels, seed + i * 13, idx)) for i, t in enumerate(texts)]
    return np.stack(arrays), texts


# --------------------------------------------------------------------------- augmentation
def augment_line(image):
    """mltu-style augmentation on a preprocessed line (white ink on black):
    random erode/dilate (pen width), blur/sharpen, scale, small rotate+shift, fainter ink, noise."""
    w, h = image.size
    r = random.random()
    if r < 0.3:
        image = image.filter(ImageFilter.MaxFilter(3))                    # dilate: thicker pen
    elif r < 0.5:
        thin = image.filter(ImageFilter.MinFilter(3))                     # erode: thinner pen
        if np.asarray(thin, np.float32).sum() > 0.3 * np.asarray(image, np.float32).sum():
            image = thin
    r = random.random()
    if r < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 0.9)))
    elif r < 0.4:
        image = image.filter(ImageFilter.SHARPEN)
    s = random.uniform(0.8, 1.08)                                         # scale around left-centre
    if abs(s - 1) > 0.01:
        box = image.getbbox()
        if box:
            g = image.crop(box)
            nw = max(1, min(w - 4, round(g.width * s)))
            nh = max(1, min(h - 2, round(g.height * s)))
            g = g.resize((nw, nh), Image.Resampling.BILINEAR)
            image = Image.new('L', (w, h), 0)
            image.paste(g, (4, (h - nh) // 2))
    image = image.rotate(random.uniform(-2.5, 2.5), resample=Image.Resampling.BILINEAR,
                         translate=(random.randint(-3, 3), random.randint(-2, 2)), fillcolor=0)
    a = np.asarray(image, np.float32) * random.uniform(0.55, 1.0)          # fainter ink
    if random.random() < 0.3:
        a = a + np.random.normal(0, random.uniform(3, 12), a.shape)         # scan noise
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- batching
def to_tensor(array):
    """uint8 HxW array -> float tensor 1xHxW in [-1, 1]."""
    return torch.from_numpy(np.asarray(array, dtype=np.float32) / 127.5 - 1).unsqueeze(0)


class LineDataset(Dataset):
    def __init__(self, arrays, texts, augment=False):
        self.arrays, self.texts, self.augment = arrays, texts, augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        image = Image.fromarray(self.arrays[index])
        if self.augment:
            image = augment_line(image)
        return to_tensor(np.array(image)), self.texts[index]


class Collate:
    """Stack images and encode labels for CTC (class 0 is the blank, so characters start at 1).
    A class (not a closure) so DataLoader workers can pickle it."""

    def __init__(self, alphabet):
        self.char_to_id = {c: i + 1 for i, c in enumerate(alphabet)}

    def __call__(self, batch):
        images, texts = zip(*batch)
        encoded = [torch.tensor([self.char_to_id[c] for c in text], dtype=torch.long) for text in texts]
        return torch.stack(images), torch.cat(encoded), torch.tensor([len(e) for e in encoded]), list(texts)


def make_batches(arrays, texts, alphabet, batch_size, shuffle=False, augment=False, num_workers=0):
    return DataLoader(LineDataset(arrays, texts, augment), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=Collate(alphabet),
                      persistent_workers=num_workers > 0)
