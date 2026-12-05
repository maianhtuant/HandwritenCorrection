"""Download and prepare the external datasets: MNIST (digit images only) and IAM Words."""
import concurrent.futures as cf
import multiprocessing as mp
import shutil
import tarfile
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .data import fits_width, preprocess_line

IAM_URL = 'https://git.io/J0fjL'   # IAM_Words.zip, the same source the mltu tutorial uses (~1 GB)


def _pool(workers):
    ctx = mp.get_context('fork') if 'fork' in mp.get_all_start_methods() else None
    return cf.ProcessPoolExecutor(workers, mp_context=ctx)


def load_mnist(root):
    """MNIST digits as numpy arrays: (train_images, train_labels, test_images, test_labels).
    Train digits build training lines and test digits build validation lines, so the two
    never share a digit image."""
    import torchvision
    tr = torchvision.datasets.MNIST(str(root), train=True, download=True)
    te = torchvision.datasets.MNIST(str(root), train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def ensure_iam(data_dir, zip_path=None):
    """Make sure IAM_Words is extracted under data_dir; download it once if needed."""
    data_dir = Path(data_dir)
    iam = data_dir / 'IAM_Words'
    if (iam / 'words.txt').is_file() and (iam / 'words').is_dir():
        return iam
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(zip_path) if zip_path else data_dir / 'IAM_Words.zip'
    if not zip_path.is_file():
        print('Downloading IAM_Words (about 1 GB, one time) ...', flush=True)
        with urllib.request.urlopen(IAM_URL) as r, open(zip_path, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
    zipfile.ZipFile(zip_path).extractall(data_dir)
    with tarfile.open(iam / 'words.tgz') as t:
        t.extractall(iam / 'words')
    return iam


def _word_path(iam, word_id):
    return iam / 'words' / word_id[:3] / '-'.join(word_id.split('-')[:2]) / (word_id + '.png')


def _prep(path):
    try:
        with Image.open(path) as im:
            return preprocess_line(im)
    except Exception:
        return None


def load_iam_words(data_dir, zip_path=None, workers=8):
    """All usable IAM word images, preprocessed once and cached as an .npz file.
    Returns (arrays, texts)."""
    cache = Path(data_dir) / 'iam_preprocessed_40x320.npz'
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        return z['a'], list(z['t'])
    iam = ensure_iam(data_dir, zip_path)
    rows = []
    for line in open(iam / 'words.txt'):
        if line.startswith('#'):
            continue
        s = line.split(' ')
        if len(s) < 9 or s[1] == 'err':          # 'err' = word segmentation marked wrong
            continue
        p = _word_path(iam, s[0])
        label = s[-1].rstrip('\n')
        if p.is_file() and label:
            rows.append((str(p), label))
    with _pool(workers) as ex:
        arrays = list(ex.map(_prep, [p for p, _ in rows], chunksize=256))
    keep = [i for i, a in enumerate(arrays) if a is not None]
    arrays = np.stack([arrays[i] for i in keep])
    texts = [rows[i][1] for i in keep]
    np.savez(cache, a=arrays, t=np.array(texts, dtype=object))
    return arrays, texts


def iam_split(texts, val_fraction=0.05, seed=42):
    """Fixed random train/validation split of IAM word indices (same split in every stage)."""
    order = np.random.default_rng(seed).permutation(len(texts))
    n_val = int(val_fraction * len(order))
    val = [i for i in order[:n_val] if fits_width(texts[i])]
    train = [i for i in order[n_val:] if fits_width(texts[i])]
    return train, val


def _compose(item):
    """Paste 2-4 consecutive IAM words at their original page positions -> one text line
    with real word gaps."""
    _, span = item
    try:
        x0 = min(w[2] for w in span); y0 = min(w[3] for w in span)
        x1 = max(w[2] + w[4] for w in span); y1 = max(w[3] + w[5] for w in span)
        if (x1 - x0) > 14 * (y1 - y0):
            return None
        canvas = np.full((y1 - y0, x1 - x0), 255, np.uint8)
        for _, p, x, y, w, h, _t in span:
            with Image.open(p) as im:
                a = np.asarray(im.convert('L'))
            a = a[:y1 - y, :x1 - x]
            yy, xx = y - y0, x - x0
            region = canvas[yy:yy + a.shape[0], xx:xx + a.shape[1]]
            canvas[yy:yy + a.shape[0], xx:xx + a.shape[1]] = np.minimum(region, a)
        return preprocess_line(Image.fromarray(canvas))
    except Exception:
        return None


def build_iam_lines(data_dir, zip_path=None, workers=8, seed=7):
    """Real handwritten lines that contain spaces, built from IAM word boxes.
    Whole forms are held out for validation. Returns ((train_arrays, texts), (val_arrays, texts))."""
    iam = ensure_iam(data_dir, zip_path)
    lines = defaultdict(list)
    for line in open(iam / 'words.txt'):
        if line.startswith('#'):
            continue
        s = line.rstrip('\n').split(' ')
        if len(s) < 9 or s[1] != 'ok':
            continue
        x, y, w, h = map(int, s[3:7])
        if w <= 0 or h <= 0:
            continue
        p = _word_path(iam, s[0])
        if p.is_file():
            lines['-'.join(s[0].split('-')[:3])].append((int(s[0].split('-')[3]), str(p), x, y, w, h, s[-1]))
    rng = np.random.default_rng(seed)
    spans = []
    for lid, ws in lines.items():
        ws.sort()
        for _ in range(3):
            if len(ws) < 2:
                break
            k = int(rng.integers(2, 5))
            st = int(rng.integers(0, max(1, len(ws) - k + 1)))
            span = ws[st:st + k]
            if len(span) >= 2:
                spans.append((lid, span))
    with _pool(workers) as ex:
        arrays = list(ex.map(_compose, spans, chunksize=128))
    train, val = ([], []), ([], [])
    for (lid, span), a in zip(spans, arrays):
        t = ' '.join(w[6] for w in span)
        if a is None or not fits_width(t):
            continue
        dest = val if zlib.crc32(lid.rsplit('-', 1)[0].encode()) % 20 == 0 else train   # hold out whole forms
        dest[0].append(a)
        dest[1].append(t)
    return (np.stack(train[0]), train[1]), (np.stack(val[0]), val[1])
