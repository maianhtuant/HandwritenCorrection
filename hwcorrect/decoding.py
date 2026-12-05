"""CTC loss and decoding: greedy decoding, prefix beam search and the line reader used at
inference time."""
import math
import re
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch import nn

from .data import preprocess_line, to_tensor

# A term is a number, a number times x, or x. A well-formed row is terms joined by + - · /
# with at least one '=' (e.g. '3x+5=20', 'x=9·10/30').
TERM = r'(?:\d+x?|x)'
EQ_PATTERN = re.compile(rf'^-?{TERM}(?:[+\-·/]-?{TERM})*(?:=-?{TERM}(?:[+\-·/]-?{TERM})*)+$')


def ctc_loss(logits, targets, lengths):
    """logits: (batch, time, classes). Every sample uses all `time` steps."""
    log_probs = logits.log_softmax(-1).transpose(0, 1)          # CTC wants (time, batch, classes)
    # CTC is not implemented on Apple MPS: compute it on CPU (gradients still flow back).
    device = torch.device('cpu') if logits.device.type == 'mps' else logits.device
    log_probs = log_probs.to(device)
    targets = targets.to(device)
    input_lengths = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long)
    return nn.functional.ctc_loss(log_probs, targets, input_lengths, lengths,
                                  blank=0, reduction='mean', zero_infinity=False)


def decode_greedy(logits, alphabet):
    """Best class per time step, then merge repeats and drop blanks."""
    result = []
    for row in logits.argmax(-1).detach().cpu().tolist():
        chars = []
        previous = None
        for token in row:
            if token != previous and token != 0:
                chars.append(alphabet[token - 1])
            previous = token
        result.append(''.join(chars))
    return result


def ctc_prefix_beam(log_probs, alphabet, beam=25):
    """CTC prefix beam search. log_probs: (T, C) numpy, blank=0. Returns [(text, log p)].
    Each prefix keeps two scores: ending in blank / ending in a character, so a repeated
    character is only merged when no blank separates it."""
    def lse(*xs):
        m = max(xs)
        return m if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in xs))

    beams = {(): (0.0, -math.inf)}
    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        nxt = defaultdict(lambda: (-math.inf, -math.inf))
        top = [c for c in np.argsort(lp)[::-1][:6] if lp[c] > -12]   # only likely classes
        for prefix, (pb, pnb) in beams.items():
            total = lse(pb, pnb)
            b, nb = nxt[prefix]
            nxt[prefix] = (lse(b, total + lp[0]), nb)                 # emit blank
            for c in top:
                if c == 0:
                    continue
                new = prefix + (c,)
                b, nb = nxt[new]
                if prefix and prefix[-1] == c:
                    nxt[new] = (b, lse(nb, pb + lp[c]))               # repeat after a blank
                    b2, nb2 = nxt[prefix]
                    nxt[prefix] = (b2, lse(nb2, pnb + lp[c]))         # repeat merges
                else:
                    nxt[new] = (b, lse(nb, total + lp[c]))
        beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    return [(''.join(alphabet[c - 1] for c in p), lse(*s)) for p, s in beams.items()]


def compress_gaps(img, max_gap_ratio=0.35):
    """Shrink wide blank columns so spacing matches what the reader was trained on."""
    g = np.asarray(img.convert('L'))
    ink = g < 140
    rows = np.where(ink.any(1))[0]
    if len(rows) == 0:
        return img
    max_gap = max(4, int(max_gap_ratio * (rows[-1] - rows[0] + 1)))
    keep, run = [], 0
    for i, c in enumerate(ink.any(0)):
        run = 0 if c else run + 1
        if run <= max_gap:
            keep.append(i)
    return Image.fromarray(np.asarray(img)[:, keep])


@torch.inference_mode()
def recognize_greedy(model, image, device):
    model.eval()
    x = to_tensor(preprocess_line(image))[None].to(device)
    return decode_greedy(model(x), model.alphabet)[0]


@torch.inference_mode()
def read_line_best(model, image, device, beam=25, return_all=False):
    """Main line reader: beam-search two views of the crop (original and gap-compressed),
    merge the candidates, and prefer the most likely one that is a well-formed equation."""
    model.eval()
    views = [image]
    try:
        views.append(compress_gaps(image))
    except Exception:
        pass
    cands = []
    for v in views:
        x = to_tensor(preprocess_line(v))[None].to(device)
        lp = model(x).log_softmax(-1)[0].cpu().numpy()
        cands += ctc_prefix_beam(lp, model.alphabet, beam)
    best = {}
    for text, score in cands:
        if text and score > best.get(text, -math.inf):
            best[text] = score
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    valid = [kv for kv in ranked if EQ_PATTERN.match(kv[0])]
    choice = (valid or ranked or [('', 0.0)])[0]
    return (choice, ranked[:5]) if return_all else choice[0]
