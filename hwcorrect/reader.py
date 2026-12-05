"""Page readers: turn a photo into a list of transcribed rows using one trained model.

  * read_page_2d  (default): works on the whole page, finds fraction bars, builds rows.
  * read_lines             : splits the page into horizontal strips first, then rebuilds
                             stacked fractions from three consecutive strips.
  * read_single_line       : the image is already one cropped line.
Each returns [{'line': n, 'image': PIL, 'prediction': str, 'changed': bool}].
"""
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from .decoding import read_line_best
from .grading import is_sensible
from .segmentation import (find_fractions, is_flat, page_components, render_mask,
                           segment_handwritten_lines, typical_height)

_TERM = r'-?(?:\d+x?|x)'


def _wrap(s):
    """Parenthesise a numerator/denominator unless it is a single term."""
    return s if re.fullmatch(_TERM, s) else f'({s})'


def _top_guess(model, image, device):
    """Most likely raw reading (no preference for a full equation: pieces like 'x=' are not)."""
    ranked = read_line_best(model, image, device, return_all=True)[1]
    return ranked[0][0] if ranked else ''


# --------------------------------------------------------------------------- single line
def read_single_line(image, model, device):
    image = image.convert('RGB')
    return [{'line': 1, 'image': image, 'prediction': read_line_best(model, image, device), 'changed': False}]


# --------------------------------------------------------------------------- line strips
def _line_parts(seg, index):
    arr = np.asarray(seg['image'].convert('L'))
    lab, _ = ndimage.label(arr < 140, structure=np.ones((3, 3)))
    L, T = seg['box'][0], seg['box'][1]
    parts = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or int((lab[sl] == k).sum()) < 8:
            continue
        sy, sx = sl
        parts.append({'line': index, 'k': k, 'x0': L + sx.start, 'y0': T + sy.start,
                      'x1': L + sx.stop, 'y1': T + sy.stop})
    return lab, parts


def _render_parts(items, segs, labs, pad=8):
    """White image with only the given components, at their page positions."""
    x0 = min(p['x0'] for p in items) - pad; y0 = min(p['y0'] for p in items) - pad
    x1 = max(p['x1'] for p in items) + pad; y1 = max(p['y1'] for p in items) + pad
    canvas = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    for p in items:
        src = np.asarray(segs[p['line']]['image'].convert('RGB'))
        L, T = segs[p['line']]['box'][:2]
        ys, xs = np.nonzero(labs[p['line']] == p['k'])
        canvas[ys + T - y0, xs + L - x0] = src[ys, xs]
    return Image.fromarray(canvas)


def read_lines(page, model, device):
    """Read line strips. A strip made only of flat strokes is a fraction bar: the strip above
    is the numerator, the strip below the denominator, and pieces left/right of the bar
    (like 'x=' and '=3') stay in the same row. A narrow stroke much taller than the digits
    is an upright '/', and the pieces between slashes are read separately."""
    segs = segment_handwritten_lines(page)
    labs, info = [], []
    for i, s in enumerate(segs):
        lab, parts = _line_parts(s, i)
        labs.append(lab)
        info.append(parts)
    hs = [p['y1'] - p['y0'] for ps in info for p in ps if p['y1'] - p['y0'] >= 8]
    typ = float(np.median(hs)) if hs else 15.0

    def flat(p):
        return (p['x1'] - p['x0']) >= 2.5 * (p['y1'] - p['y0']) and (p['y1'] - p['y0']) < 0.7 * typ

    def tall_slash(p):
        h = p['y1'] - p['y0']
        return h >= 1.35 * typ and (p['x1'] - p['x0']) < 0.5 * h

    def read(items):
        return _top_guess(model, _render_parts(items, segs, labs), device) if items else ''

    rows, i = [], 0
    while i < len(segs):
        if i + 2 < len(segs) and info[i] and info[i + 2] and info[i + 1] and all(flat(p) for p in info[i + 1]):
            bar = max(info[i + 1], key=lambda p: p['x1'] - p['x0'])
            tol = 0.3 * typ
            bl, br = bar['x0'] - tol, bar['x1'] + tol

            def cx(p):
                return (p['x0'] + p['x1']) / 2

            extra = [p for p in info[i + 1] if p is not bar]            # e.g. lower stroke of '='
            pool = info[i] + extra + [p for p in info[i + 2] if not bl <= cx(p) <= br]
            left = [p for p in pool if cx(p) < bl]
            right = [p for p in pool if cx(p) > br]
            num = [p for p in info[i] if bl <= cx(p) <= br]
            den = [p for p in info[i + 2] if bl <= cx(p) <= br]
            text = read(left) + _wrap(read(num)) + '/' + _wrap(read(den)) + read(right)
            image = _render_parts(info[i] + info[i + 1] + info[i + 2], segs, labs)
            i += 3
        else:
            image = segs[i]['image']
            parts = info[i]
            i += 1
            slashes = sorted([p for p in parts if tall_slash(p)], key=lambda p: p['x0'])
            if slashes:
                cuts = [(p['x0'] + p['x1']) / 2 for p in slashes]
                groups = [[] for _ in range(len(cuts) + 1)]
                for p in parts:
                    if p in slashes:
                        continue
                    c = (p['x0'] + p['x1']) / 2
                    groups[sum(c > x for x in cuts)].append(p)
                text = '/'.join(read(g) for g in groups)
            else:
                text = read_line_best(model, image, device)
        rows.append({'line': len(rows) + 1, 'image': image, 'prediction': text, 'changed': False})
    return rows


# --------------------------------------------------------------------------- 2-D page reader
def _read_alts(items, lab, model, device, k=5):
    """Top-k readings of a piece. Flat strokes are decided by geometry ('=' if two are
    stacked, else '-'), tall strokes are '/', the other symbols are read by the model."""
    groups = []
    for c in sorted(items, key=lambda c: c['cx']):
        kind = 'flat' if is_flat(c) else ('slash' if c.get('tall') else 'sym')
        if groups and groups[-1][0] == kind and kind != 'slash' and (
                kind == 'sym' or any(min(c['x1'], p['x1']) - max(c['x0'], p['x0']) > 0 for p in groups[-1][1])):
            groups[-1][1].append(c)
        else:
            groups.append((kind, [c]))
    alts = [('', 0.0)]
    for kind, cs in groups:
        if kind == 'flat':
            opts = [('=' if len(cs) >= 2 else '-', 0.0)]
        elif kind == 'slash':
            opts = [('/', 0.0)]
        else:
            ranked = read_line_best(model, render_mask(cs, lab), device, return_all=True)[1]
            opts = [(t, float(s)) for t, s in ranked[:k]] or [('', 0.0)]
        alts = sorted([(a + t, sa + st) for a, sa in alts for t, st in opts], key=lambda z: -z[1])[:k]
    if len(groups) > 1:      # also read the piece as a whole (context helps) and merge
        whole = read_line_best(model, render_mask(items, lab), device, return_all=True)[1]
        merged = {}
        for t, s in alts + [(t, float(s)) for t, s in whole[:k]]:
            merged[t] = max(s, merged.get(t, -1e9))
        alts = sorted(merged.items(), key=lambda z: -z[1])[:2 * k]
    return alts


def read_page_2d(page, model, device, verbose=True):
    """1. ink components  2. fraction bars (numerator above, denominator below)
    3. group fractions and symbols into rows, left to right  4. read each piece and join,
    e.g. '9/30=x/10'. If the most likely row is not mathematically sensible, take the most
    likely reading that is, but only within 5 log-prob units of the best (flagged 'changed')."""
    lab, comps, bg = page_components(page)
    typ = typical_height(comps)
    comps = [c for c in comps if c['area'] >= 0.004 * typ * typ and max(c['w'], c['h']) >= 0.08 * typ]
    for c in comps:
        c['tall'] = c['h'] >= 1.35 * typ and c['w'] < 0.5 * c['h']          # upright '/'
    fracs, used = find_fractions(comps, lab, typ)
    for f in fracs:
        na = _read_alts(f['num'], lab, model, device, 3)
        da = _read_alts(f['den'], lab, model, device, 3)
        f['alts'] = sorted([(_wrap(n) + '/' + _wrap(d), sn + sd) for n, sn in na for d, sd in da],
                           key=lambda z: -z[1])[:5]
    rest = [c for c in comps if c['k'] not in used]

    # ---- rows: fractions and full-height symbols are anchors; small strokes join the nearest row
    items = [{'kind': 'frac', 'f': f, 'cy': f['cy'], 'x0': f['x0'], 'x1': f['x1'], 'comps': f['comps']} for f in fracs]
    items += [{'kind': 'sym', 'c': c, 'cy': c['cy'], 'x0': c['x0'], 'x1': c['x1'], 'comps': [c]} for c in rest]
    for it in items:
        it['y0'] = min(c['y0'] for c in it['comps'])
        it['y1'] = max(c['y1'] for c in it['comps'])
    anchors = sorted([it for it in items if it['kind'] == 'frac' or it['c']['h'] >= 0.5 * typ],
                     key=lambda it: -(it['y1'] - it['y0']))
    rows = []

    def overlap(r, it):
        return min(r['y1'], it['y1']) - max(r['y0'], it['y0'])

    for it in anchors:          # tallest first; anything overlapping a row's span joins it
        best = max(rows, key=lambda r: overlap(r, it), default=None)
        if best is not None and overlap(best, it) >= 0.25 * min(best['y1'] - best['y0'], it['y1'] - it['y0']):
            best['items'].append(it)
            best['y0'] = min(best['y0'], it['y0'])
            best['y1'] = max(best['y1'], it['y1'])
        else:
            rows.append({'y0': it['y0'], 'y1': it['y1'], 'items': [it]})
    for r in rows:
        r['cy'] = (r['y0'] + r['y1']) / 2
    for it in items:
        if any(it is i for r in rows for i in r['items']):
            continue
        inside = [r for r in rows if r['y0'] - 0.3 * typ <= it['cy'] <= r['y1'] + 0.3 * typ]
        row = min(inside or rows, key=lambda r: abs(r['cy'] - it['cy']), default=None)
        if row is not None and (inside or abs(row['cy'] - it['cy']) <= 1.2 * typ):
            row['items'].append(it)

    results = []
    for r in sorted(rows, key=lambda r: r['cy']):
        its = sorted(r['items'], key=lambda i: i['x0'])
        prefix, changed = '', False
        # a short cluster far left of the rest (like '⇒') is a step arrow, not part of the equation
        if len(its) > 1:
            first = [its[0]]
            for i in its[1:]:
                if i['kind'] == 'sym' and i['x0'] - max(f['x1'] for f in first) < 0.6 * typ:
                    first.append(i)
                else:
                    break
            rest_its = its[len(first):]
            gap = rest_its[0]['x0'] - max(i['x1'] for i in first) if rest_its else 0
            width = max(i['x1'] for i in first) - min(i['x0'] for i in first)
            all_sym = all(i['kind'] == 'sym' for i in first)
            looks_like_arrow = all_sym and (any(is_flat(i['c']) for i in first)
                                            or max(i['c']['h'] for i in first) <= 0.9 * typ)
            if rest_its and all_sym and width <= 2 * typ and (gap >= 1.5 * typ or (gap >= 0.8 * typ and looks_like_arrow)):
                prefix, its = '⇒', rest_its
        pieces, run = [], []

        def flush():
            if run:
                pieces.append(('run', [i['c'] for i in run]))
                run.clear()

        for i in its:
            if i['kind'] == 'frac':
                flush()
                pieces.append(('frac', i['f']))
            else:
                run.append(i)
        flush()
        if len(pieces) == 1 and pieces[0][0] == 'run' and not any(c['tall'] for c in pieces[0][1]):
            text = read_line_best(model, render_mask(pieces[0][1], lab), device)     # plain row
        else:
            cands = [('', 0.0)]
            for kind, p in pieces:
                opts = p['alts'] if kind == 'frac' else _read_alts(p, lab, model, device)
                cands = sorted([(a + t, sa + st) for a, sa in cands for t, st in opts], key=lambda z: -z[1])[:50]
            text, best = cands[0]
            ok = [(t, s) for t, s in cands if s >= best - 5 and is_sensible(t)]
            if ok and ok[0][0] != text:
                if verbose:
                    print(f'  row {len(results) + 1}: first guess {text!r} does not check out; '
                          f'using {ok[0][0]!r} (next most likely reading)')
                text, changed = ok[0][0], True
        all_comps = [c for i in r['items'] for c in i['comps']]
        results.append({'line': len(results) + 1, 'image': render_mask(all_comps, lab),
                        'prediction': prefix + text, 'changed': changed})
    if verbose:
        print(f'background={bg}, typical symbol height={typ:.0f}px, fractions found={len(fracs)}, rows={len(results)}')
    return results


READERS = {'page': read_page_2d, 'lines': read_lines, 'single': read_single_line}


def load_page(path, crop=None):
    """Open an image (EXIF rotation applied). crop = (left, top, right, bottom) fractions."""
    from PIL import ImageOps
    with Image.open(path) as source:
        page = ImageOps.exif_transpose(source).convert('RGB')
    if crop is not None:
        left, top, right, bottom = crop
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1, 'crop values are fractions 0..1'
        page = page.crop((round(left * page.width), round(top * page.height),
                          round(right * page.width), round(bottom * page.height)))
    return page


def read_image(page, model, device, mode='page'):
    if mode not in READERS:
        raise ValueError(f'mode must be one of {sorted(READERS)}')
    rows = READERS[mode](page, model, device)
    if not rows:
        raise ValueError('No readable rows found. Check the image contrast or crop.')
    return rows
