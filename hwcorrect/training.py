"""Metrics, evaluation and the shared training loop."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .decoding import ctc_loss, decode_greedy
from .model import save_checkpoint


def edit_distance(a, b):
    """Levenshtein distance (insertions, deletions, substitutions)."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


@torch.inference_mode()
def evaluate(model, batches, device):
    """Returns ({'loss', 'exact_match', 'cer'}, predictions, truth).
    CER = total edit distance / total label length."""
    model.eval()
    predictions, truth, loss_sum = [], [], 0.0
    for images, targets, lengths, texts in batches:
        logits = model(images.to(device))
        loss_sum += ctc_loss(logits, targets, lengths).item() * len(texts)
        predictions += decode_greedy(logits, model.alphabet)
        truth += texts
    exact = np.mean([a == b for a, b in zip(predictions, truth)])
    cer = sum(edit_distance(a, b) for a, b in zip(predictions, truth)) / max(1, sum(map(len, truth)))
    return {'loss': loss_sum / len(truth), 'exact_match': float(exact), 'cer': float(cer)}, predictions, truth


def train_one_epoch(model, loader, optimizer, device, clip=5.0):
    model.train()
    total, count = 0.0, 0
    for images, targets, lengths, texts in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = ctc_loss(model(images.to(device)), targets, lengths)
        if not torch.isfinite(loss):           # rare impossible alignment: skip this batch
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total += loss.item() * len(texts)
        count += len(texts)
    return total / max(1, count)


def fit(model, train_loader, val_loaders, device, out_path, *, epochs, lr, patience,
        lr_patience=2, optimizer='adam', initial_best=None, **checkpoint_extra):
    """Train with ReduceLROnPlateau and early stopping. The score is the mean validation CER
    over all `val_loaders` (a dict name -> loader); the best model is saved to `out_path`
    and the per-epoch history to `<out_path stem>_history.csv`."""
    out_path = Path(out_path)
    opt_cls = torch.optim.AdamW if optimizer == 'adamw' else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=lr, **({'weight_decay': 1e-4} if optimizer == 'adamw' else {}))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=lr_patience)
    best, stale, history, t0 = initial_best, 0, [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, opt, device)
        metrics = {name: evaluate(model, loader, device)[0] for name, loader in val_loaders.items()}
        score = float(np.mean([m['cer'] for m in metrics.values()]))
        sched.step(score)
        row = {'epoch': epoch, 'train_loss': train_loss, 'lr': opt.param_groups[0]['lr'],
               **{f'{k}_cer': m['cer'] for k, m in metrics.items()},
               **{f'{k}_exact': m['exact_match'] for k, m in metrics.items()}}
        history.append(row)
        print(f'epoch {epoch:02d}: loss={train_loss:.3f} | '
              + ' | '.join(f"{k} CER={m['cer']:.3f} exact={m['exact_match']:.3f}" for k, m in metrics.items())
              + f" | lr={row['lr']:.1e} | {time.perf_counter() - t0:.0f}s", flush=True)
        if best is None or score < best:
            best, stale = score, 0
            save_checkpoint(model, out_path, epoch=epoch, **checkpoint_extra)
        else:
            stale += 1
            if stale >= patience:
                print('Early stop.')
                break
    pd.DataFrame(history).to_csv(out_path.with_name(out_path.stem + '_history.csv'), index=False)
    print('Best mean validation CER:', best, '| saved to', out_path)
    return history
