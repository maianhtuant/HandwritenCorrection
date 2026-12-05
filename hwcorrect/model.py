"""Recognizer networks and checkpoint helpers.

Two architectures, both trained from scratch with CTC loss:
  * CRNN ('crnn_ctc' / 'cnn_ctc'): small 3-layer CNN (+ 2-layer BiLSTM). Baseline.
  * MltuRecognizer ('mltu_resnet'): 9 residual blocks + BiLSTM. Final model.
A checkpoint stores arch, alphabet, input size and weights, so it can be rebuilt exactly.
"""
from pathlib import Path

import torch
from torch import nn

from .config import HEIGHT, WIDTH


class CRNN(nn.Module):
    """Baseline: CNN features averaged over height -> optional BiLSTM -> per-column classes."""

    def __init__(self, num_classes, arch='crnn_ctc'):
        super().__init__()
        if arch not in ('cnn_ctc', 'crnn_ctc'):
            raise ValueError(f'Unknown architecture {arch!r}')
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d((2, 1)))
        self.sequence = (nn.LSTM(96, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
                         if arch == 'crnn_ctc' else None)
        self.classifier = nn.Linear(128 if self.sequence else 96, num_classes)

    def forward(self, x):
        features = self.features(x).mean(2).transpose(1, 2)      # batch, time, feature
        if self.sequence:
            features, _ = self.sequence(features)
        return self.classifier(features)


class ResidualBlock(nn.Module):
    """conv3x3(stride)-BN-act-conv3x3-BN (+ 1x1 skip conv) -> act -> dropout."""

    def __init__(self, cin, cout, stride=1, skip_conv=True, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
                     if (skip_conv or stride != 1 or cin != cout) else nn.Identity())
        self.act = nn.LeakyReLU(0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.drop(self.act(y + self.skip(x)))


class MltuRecognizer(nn.Module):
    """PyTorch port of the mltu handwriting-recognition model (pythonlessons/mltu, tutorial 03).
    Residual CNN (16,16,16,32,32,64,64,64,64) + BiLSTM(128) + linear CTC head.
    Changes from mltu: 1-channel input; the last downsample is (2,1) so a 320-px line keeps
    80 time steps (enough for ~40 characters)."""

    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        B = ResidualBlock
        self.features = nn.Sequential(
            B(1, 16, 1, True, dropout),
            B(16, 16, 2, True, dropout), B(16, 16, 1, False, dropout),
            B(16, 32, 2, True, dropout), B(32, 32, 1, False, dropout),
            B(32, 64, (2, 1), True, dropout), B(64, 64, 1, True, dropout),
            B(64, 64, 1, False, dropout), B(64, 64, 1, False, dropout))
        self.sequence = nn.LSTM(64 * (HEIGHT // 8), 128, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        f = self.features(x)                         # B, 64, H/8, W/4
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)   # B, time, features
        f, _ = self.sequence(f)
        return self.classifier(self.drop(f))


ARCHITECTURES = ('mltu_resnet', 'crnn_ctc', 'cnn_ctc')


def build_model(arch, alphabet):
    """New, randomly initialised model. Output classes = alphabet + CTC blank (class 0)."""
    num_classes = len(alphabet) + 1
    model = MltuRecognizer(num_classes) if arch == 'mltu_resnet' else CRNN(num_classes, arch)
    model.arch = arch
    model.alphabet = alphabet
    return model


def save_checkpoint(model, path, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'arch': model.arch, 'alphabet': model.alphabet, 'height': HEIGHT, 'width': WIDTH,
                'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                **extra}, path)


def load_checkpoint(path, device='cpu'):
    """Rebuild the model stored in `path` (arch, alphabet and weights come from the file)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if (ckpt['height'], ckpt['width']) != (HEIGHT, WIDTH):
        raise ValueError(f'Checkpoint expects {ckpt["height"]}x{ckpt["width"]} input, code uses {HEIGHT}x{WIDTH}.')
    model = build_model(ckpt['arch'], ckpt['alphabet'])
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval()


def extend_alphabet(path, new_chars, device='cpu'):
    """Load a checkpoint and add output classes for `new_chars` (transfer learning).
    Old classes keep their exact weights; each new class starts from the mean of the
    old character classes plus small noise, so it is not biased toward any one character."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    old = ckpt['alphabet']
    alphabet = old + ''.join(c for c in new_chars if c not in old)
    model = build_model(ckpt['arch'], alphabet)
    sd = dict(ckpt['state_dict'])
    W, b = sd['classifier.weight'], sd['classifier.bias']
    nW = model.classifier.weight.data.clone()
    nb = model.classifier.bias.data.clone()
    nW[:W.shape[0]] = W
    nb[:b.shape[0]] = b
    if nW.shape[0] > W.shape[0]:
        nW[W.shape[0]:] = W[1:].mean(0) + 0.01 * torch.randn_like(nW[W.shape[0]:])
        nb[b.shape[0]:] = b[1:].mean()
    sd['classifier.weight'], sd['classifier.bias'] = nW, nb
    model.load_state_dict(sd)
    return model.to(device)


def resolve_checkpoint(base, latest_corrected):
    """Prefer the weights learned from corrections if they are newer than `base` and were
    made on top of the same architecture and alphabet."""
    base, latest = Path(base), Path(latest_corrected)
    if latest.is_file() and not base.is_file():
        return latest
    if latest.is_file() and base.is_file() and latest.stat().st_mtime > base.stat().st_mtime:
        a = torch.load(latest, map_location='cpu', weights_only=True)
        b = torch.load(base, map_location='cpu', weights_only=True)
        if a.get('arch') == b.get('arch') and a.get('alphabet') == b.get('alphabet'):
            return latest
    return base
