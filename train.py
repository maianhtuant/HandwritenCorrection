"""Train the handwriting recognizer from scratch, in stages.

    python train.py --stage base     # ResNet+BiLSTM+CTC on IAM words + synthetic equations
    python train.py --stage space    # + ' ' and '%'   (starts from the base model)
    python train.py --stage slash    # + '/' and '·'   (starts from the space model) -> final model
    python train.py --stage crnn     # small CRNN baseline, synthetic equations only

Each stage writes checkpoints/<name>.pt (best epoch by mean validation CER) and
checkpoints/<name>_history.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from hwcorrect.config import CHECKPOINT_DIR, DATA_DIR, EQUATION_ALPHABET, get_device, seed_everything
from hwcorrect.data import make_batches, percent_texts, render_split, slash_texts, synthetic_split
from hwcorrect.datasets import build_iam_lines, iam_split, load_iam_words, load_mnist
from hwcorrect.model import build_model, extend_alphabet
from hwcorrect.training import evaluate, fit


def stage_crnn(args, device):
    tr_img, tr_lab, te_img, te_lab = load_mnist(args.data_dir / 'mnist')
    seed_everything(42)
    used = set()
    train = synthetic_split(40000, tr_img, tr_lab, seed=1, used=used)
    val = synthetic_split(2000, te_img, te_lab, seed=900001, used=used)
    alphabet = EQUATION_ALPHABET
    model = build_model(args.arch, alphabet).to(device)
    loader = make_batches(*train, alphabet, 128, shuffle=True, augment=True, num_workers=args.workers)
    fit(model, loader, {'equations': make_batches(*val, alphabet, 256)}, device,
        args.out_dir / f'{args.arch}.pt', epochs=args.epochs or 20, lr=1e-3, patience=5,
        optimizer='adamw')


def stage_base(args, device):
    iam_arrays, iam_texts = load_iam_words(args.data_dir, args.iam_zip)
    iam_tr, iam_val = iam_split(iam_texts)
    # Vocabulary = every character in the IAM labels + the math characters.
    alphabet = ''.join(sorted(set(''.join(iam_texts)) | set(EQUATION_ALPHABET)))
    print(f'Alphabet ({len(alphabet)}): {alphabet!r}')
    tr_img, tr_lab, te_img, te_lab = load_mnist(args.data_dir / 'mnist')
    seed_everything(42)
    used = set()
    eq_tr = synthetic_split(40000, tr_img, tr_lab, seed=1, used=used)
    eq_val = synthetic_split(2000, te_img, te_lab, seed=900001, used=used)
    train_arrays = np.concatenate([iam_arrays[iam_tr], eq_tr[0]])
    train_texts = [iam_texts[i] for i in iam_tr] + list(eq_tr[1])
    print(f'Train: {len(iam_tr)} IAM words + {len(eq_tr[1])} equations | '
          f'Val: {len(iam_val)} IAM + {len(eq_val[1])} equations')
    seed_everything(42)
    model = build_model('mltu_resnet', alphabet).to(device)
    print('Parameters:', sum(p.numel() for p in model.parameters()))
    loader = make_batches(train_arrays, train_texts, alphabet, args.batch, shuffle=True, augment=True,
                          num_workers=args.workers)
    vals = {'iam': make_batches(iam_arrays[iam_val], [iam_texts[i] for i in iam_val], alphabet, 256),
            'equations': make_batches(*eq_val, alphabet, 256)}
    fit(model, loader, vals, device, args.out_dir / 'mltu_resnet.pt',
        epochs=args.epochs or 40, lr=5e-4, patience=6, lr_patience=2)


def stage_space(args, device):
    base = args.init or args.out_dir / 'mltu_resnet.pt'
    print('Fine-tuning from:', base)
    seed_everything(42)
    model = extend_alphabet(base, ' %', device)
    alphabet = model.alphabet
    print(f'New alphabet ({len(alphabet)}): {alphabet!r}')
    line_tr, line_val = build_iam_lines(args.data_dir, args.iam_zip)
    print(f'IAM lines with spaces: {len(line_tr[1])} train, {len(line_val[1])} val, e.g. {line_tr[1][:3]}')
    tr_img, tr_lab, te_img, te_lab = load_mnist(args.data_dir / 'mnist')
    pct_tr = render_split(percent_texts(8000, 11), tr_img, tr_lab, 11)
    pct_val = render_split(percent_texts(500, 700001), te_img, te_lab, 700001)
    seed_everything(42)
    used = set()
    eq_tr = synthetic_split(20000, tr_img, tr_lab, seed=3, used=used)
    eq_val = synthetic_split(2000, te_img, te_lab, seed=900001, used=used)
    iam_arrays, iam_texts = load_iam_words(args.data_dir, args.iam_zip)
    iam_tr, iam_val = iam_split(iam_texts)                                   # same split as 'base'
    iam_tr = list(np.random.default_rng(5).choice(iam_tr, 40000, replace=False))   # replay: don't forget words
    train_arrays = np.concatenate([line_tr[0], pct_tr[0], eq_tr[0], iam_arrays[iam_tr]])
    train_texts = line_tr[1] + pct_tr[1] + list(eq_tr[1]) + [iam_texts[i] for i in iam_tr]
    print('Train samples:', len(train_texts))
    loader = make_batches(train_arrays, train_texts, alphabet, args.batch, shuffle=True, augment=True,
                          num_workers=args.workers)
    vals = {'lines': make_batches(*line_val, alphabet, 256),
            'percent': make_batches(*pct_val, alphabet, 256),
            'equations': make_batches(*eq_val, alphabet, 256),
            'words': make_batches(iam_arrays[iam_val], [iam_texts[i] for i in iam_val], alphabet, 256)}
    fit(model, loader, vals, device, args.out_dir / 'mltu_resnet_space.pt',
        epochs=args.epochs or 15, lr=2e-4, patience=4, lr_patience=2, finetuned_from=str(base))


def stage_slash(args, device):
    out = args.out_dir / 'mltu_resnet_slash.pt'
    resume = args.init is None and out.is_file()
    base = args.init or (out if resume else args.out_dir / 'mltu_resnet_space.pt')
    print('Fine-tuning from:', base)
    seed_everything(42)
    model = extend_alphabet(base, '/·', device)
    alphabet = model.alphabet
    print(f'New alphabet ({len(alphabet)}): {alphabet!r}')
    tr_img, tr_lab, te_img, te_lab = load_mnist(args.data_dir / 'mnist')
    slash_tr = render_split(slash_texts(24000, 11), tr_img, tr_lab, 11)
    slash_val = render_split(slash_texts(1500, 700001), te_img, te_lab, 700001)
    seed_everything(42)
    used = set()
    eq_tr = synthetic_split(15000, tr_img, tr_lab, seed=5, used=used)
    eq_val = synthetic_split(1500, te_img, te_lab, seed=900001, used=used)
    pct_tr = render_split(percent_texts(4000, 21), tr_img, tr_lab, 21)
    parts = [slash_tr, eq_tr, pct_tr]
    vals = {'slash': make_batches(*slash_val, alphabet, 256), 'equations': make_batches(*eq_val, alphabet, 256)}
    if not args.no_iam:                                    # replay IAM words so English is not forgotten
        iam_arrays, iam_texts = load_iam_words(args.data_dir, args.iam_zip)
        iam_tr, iam_val = iam_split(iam_texts)
        iam_val = iam_val[:2000]
        iam_tr = list(np.random.default_rng(5).choice(iam_tr, 20000, replace=False))
        parts.append((iam_arrays[iam_tr], [iam_texts[i] for i in iam_tr]))
        vals['words'] = make_batches(iam_arrays[iam_val], [iam_texts[i] for i in iam_val], alphabet, 256)
    train_arrays = np.concatenate([p[0] for p in parts])
    train_texts = sum([list(p[1]) for p in parts], [])
    print('Train samples:', len(train_texts))
    before = {k: evaluate(model, v, device)[0]['cer'] for k, v in vals.items()}
    print('CER before:', {k: round(v, 3) for k, v in before.items()})
    loader = make_batches(train_arrays, train_texts, alphabet, args.batch, shuffle=True, augment=True,
                          num_workers=args.workers)
    # When continuing an existing slash model, never replace it with a worse one.
    fit(model, loader, vals, device, out, epochs=args.epochs or 8, lr=2e-4, patience=3, lr_patience=1,
        initial_best=float(np.mean(list(before.values()))) if resume else None, finetuned_from=str(base))


STAGES = {'crnn': stage_crnn, 'base': stage_base, 'space': stage_space, 'slash': stage_slash}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--data-dir', type=Path, default=DATA_DIR, help='where MNIST / IAM are downloaded and cached')
    p.add_argument('--out-dir', type=Path, default=CHECKPOINT_DIR)
    p.add_argument('--iam-zip', type=Path, default=None, help='existing IAM_Words.zip (skips the download)')
    p.add_argument('--init', type=Path, default=None, help='checkpoint to start from (space/slash stages)')
    p.add_argument('--arch', choices=['crnn_ctc', 'cnn_ctc'], default='crnn_ctc', help='crnn stage only')
    p.add_argument('--epochs', type=int, default=None, help='override the maximum number of epochs')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=4, help='DataLoader workers for augmentation')
    p.add_argument('--no-iam', action='store_true', help='slash stage: train without IAM word replay')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print('Device:', device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    STAGES[args.stage](args, device)


if __name__ == '__main__':
    main()
