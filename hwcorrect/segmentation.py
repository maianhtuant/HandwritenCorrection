"""Find ink on a page: connected components, line strips, fraction bars.
Pure image processing (scipy.ndimage), no learning."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


# --------------------------------------------------------------------------- line strips
def segment_handwritten_lines(image, min_component_area=8):
    """Split a page into horizontal line crops. Components are grouped by vertical centre;
    small marks join the nearest line; a narrow cluster far left (a circled problem number)
    is dropped. Returns [{'box': [l, t, r, b], 'image': PIL}] from top to bottom."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    gray = np.asarray(image.convert('L'))
    mask = gray < 140                       # assumes a light page background
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    objects = ndimage.find_objects(labels)
    counts = np.bincount(labels.ravel())
    components = []
    for ident, slices in enumerate(objects, 1):
        if slices is None or counts[ident] < min_component_area:
            continue
        sy, sx = slices
        h, w = sy.stop - sy.start, sx.stop - sx.start
        if w > 0.9 * image.width or h > 0.4 * image.height:     # page edge / shadow
            continue
        components.append({'id': ident, 'box': (sx.start, sy.start, sx.stop, sy.stop),
                           'cy': (sy.start + sy.stop) / 2, 'h': h, 'w': w, 'area': int(counts[ident])})
    if not components:
        return []
    character_heights = [c['h'] for c in components if c['h'] >= 8 and c['w'] < 8 * c['h']]
    typical = float(np.median(character_heights)) if character_heights else 15
    anchors = [c for c in components if c['h'] >= 0.55 * typical]
    small = [c for c in components if c['h'] < 0.55 * typical]
    groups = []
    for component in sorted(anchors, key=lambda c: c['cy']):
        eligible = [g for g in groups if abs(component['cy'] - g['center']) <= 0.9 * typical]
        if eligible:
            group = min(eligible, key=lambda g: abs(component['cy'] - g['center']))
            group['components'].append(component)
            group['center'] = float(np.median([c['cy'] for c in group['components']]))
        else:
            groups.append({'center': component['cy'], 'components': [component]})
    for component in small:
        if not groups:
            groups.append({'center': component['cy'], 'components': [component]})
            continue
        group = min(groups, key=lambda g: abs(component['cy'] - g['center']))
        if abs(component['cy'] - group['center']) <= 0.9 * typical:
            group['components'].append(component)
        else:
            groups.append({'center': component['cy'], 'components': [component]})
    result = []
    source = np.asarray(image)
    for group in sorted(groups, key=lambda g: g['center']):
        parts = group['components']
        if max(c['h'] for c in parts) < 0.5 * typical:          # stray dots
            continue
        parts = sorted(parts, key=lambda c: c['box'][0])
        clusters, cur = [], [parts[0]]
        for c in parts[1:]:
            if c['box'][0] - max(p['box'][2] for p in cur) > 2.5 * typical:
                clusters.append(cur)
                cur = [c]
            else:
                cur.append(c)
        clusters.append(cur)
        if len(clusters) > 1:                                    # circled label on the far left
            w0 = max(c['box'][2] for c in clusters[0]) - min(c['box'][0] for c in clusters[0])
            if w0 < 1.8 * typical:
                parts = [c for cl in clusters[1:] for c in cl]
        if sum(c['area'] for c in parts) < max(15, min_component_area * 2):
            continue
        left = min(c['box'][0] for c in parts); top = min(c['box'][1] for c in parts)
        right = max(c['box'][2] for c in parts); bottom = max(c['box'][3] for c in parts)
        pad = max(5, round(typical * 0.12))
        left, top = max(0, left - pad), max(0, top - pad)
        right, bottom = min(image.width, right + pad), min(image.height, bottom + pad)
        # keep only this line's components, even if neighbouring boxes overlap vertically
        selected = np.isin(labels[top:bottom, left:right], [c['id'] for c in parts])
        crop = np.full((bottom - top, right - left, 3), 255, dtype=np.uint8)
        crop[selected] = source[top:bottom, left:right][selected]
        result.append({'box': [left, top, right, bottom], 'image': Image.fromarray(crop)})
    return result


# --------------------------------------------------------------------------- whole-page components
def page_components(page, ink_margin=45):
    """Connected ink components of the whole page. The threshold is relative to the paper
    brightness (90th percentile), which keeps thin, faint '=' strokes."""
    g = np.asarray(page.convert('L')).astype(np.int16)
    bg = int(np.percentile(g, 90))
    lab, _ = ndimage.label(g < bg - ink_margin, structure=np.ones((3, 3)))
    areas = np.bincount(lab.ravel())
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or areas[k] < 6:
            continue
        sy, sx = sl
        h, w = sy.stop - sy.start, sx.stop - sx.start
        if w > 0.9 * page.width or h > 0.5 * page.height:
            continue
        comps.append({'k': k, 'x0': sx.start, 'y0': sy.start, 'x1': sx.stop, 'y1': sy.stop, 'w': w, 'h': h,
                      'area': int(areas[k]), 'cx': (sx.start + sx.stop) / 2, 'cy': (sy.start + sy.stop) / 2})
    return lab, comps, bg


def is_flat(c):
    """Long thin horizontal stroke: minus sign, '=' stroke or fraction bar."""
    return c['w'] >= 2.5 * c['h']


def typical_height(comps):
    """Median height of the larger non-flat symbols (digits, x)."""
    hs = np.array([c['h'] for c in comps if not is_flat(c)])
    if not len(hs):
        return 15.0
    big = hs[hs >= 0.4 * np.percentile(hs, 90)]
    return float(np.median(big)) if len(big) else float(np.median(hs))


def render_mask(items, lab, pad=10):
    """Image containing only the given components, as solid black ink on white."""
    x0 = max(0, min(c['x0'] for c in items) - pad); y0 = max(0, min(c['y0'] for c in items) - pad)
    x1 = max(c['x1'] for c in items) + pad; y1 = max(c['y1'] for c in items) + pad
    sub = lab[y0:y1, x0:x1]
    canvas = np.full(sub.shape, 255, np.uint8)
    canvas[np.isin(sub, [c['k'] for c in items])] = 0
    return Image.fromarray(canvas).convert('RGB')


def find_fractions(comps, lab, typ):
    """A fraction is a long flat stroke with a symbol just above and just below it.
    A line is fitted through the bar's pixels so slanted bars work too."""
    used, fracs = set(), []
    bars = sorted([c for c in comps if is_flat(c) and c['w'] >= 0.9 * typ], key=lambda c: -c['w'])
    for b in bars:
        if b['k'] in used:
            continue
        ys, xs = np.nonzero(lab[b['y0']:b['y1'], b['x0']:b['x1']] == b['k'])
        m, q = np.polyfit(xs + b['x0'], ys + b['y0'], 1) if len(set(xs)) > 1 else (0.0, b['cy'])
        tol = 0.15 * b['w']

        def near(c, side):
            if c is b or c['k'] in used or not (b['x0'] - tol <= c['cx'] <= b['x1'] + tol):
                return False
            ybar = m * c['cx'] + q
            d = (ybar - c['cy']) if side == 'above' else (c['cy'] - ybar)
            return 0 < d < 1.6 * typ

        num = [c for c in comps if near(c, 'above')]
        den = [c for c in comps if near(c, 'below')]
        if not any(not is_flat(c) for c in num) or not any(not is_flat(c) for c in den):
            continue
        parts = num + den + [b]
        fracs.append({'bar': b, 'num': num, 'den': den, 'cy': m * b['cx'] + q,
                      'x0': min(c['x0'] for c in parts), 'x1': max(c['x1'] for c in parts), 'comps': parts})
        used |= {c['k'] for c in parts}
    return fracs, used
