"""Human-in-the-loop learning: store corrected (image, text) pairs and fine-tune on them.
The base checkpoint is never overwritten; every update keeps a before/after snapshot."""
import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from .config import WIDTH
from .data import Collate, LineDataset, fits_width, make_batches, preprocess_line
from .decoding import ctc_loss
from .model import build_model, save_checkpoint
from .training import evaluate


def correction_text(text, alphabet):
    """Normalise a typed label and make sure the model can learn it."""
    # '⇒' is a layout marker added by the page reader (a step arrow), not a model character.
    text = str(text).strip().lstrip('⇒').strip().replace('−', '-').replace('×', '*')
    text = ' '.join(text.split()) if ' ' in alphabet else ''.join(text.split())
    if '*' not in alphabet:
        text = re.sub(r'(?<=\d)\*(?=x)', '', text)        # '3*x' -> '3x'
    bad = sorted(set(c for c in text if c not in alphabet))
    if not text or bad:
        raise ValueError(f'Label {text!r} has characters the model cannot output: {bad}. '
                         f'Supported: {alphabet!r}')
    if not fits_width(text):
        raise ValueError(f'The label is too long for the reader input width ({WIDTH // 4} CTC steps).')
    return text


def save_human_correction(image, text, original_prediction, folder, alphabet):
    """Save the crop under images/<hash>.png and add/update its row in corrections.csv.
    Saving the same image again only updates its label."""
    text = correction_text(text, alphabet)
    folder = Path(folder)
    (folder / 'images').mkdir(parents=True, exist_ok=True)
    image = ImageOps.exif_transpose(image).convert('RGB')
    identity = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()[:20]
    relative = f'images/{identity}.png'
    image.save(folder / relative)
    path = folder / 'corrections.csv'
    columns = ['sample_id', 'image_path', 'text', 'original_prediction', 'updated_utc']
    rows = list(csv.DictReader(path.open(newline=''))) if path.exists() else []
    record = {'sample_id': identity, 'image_path': relative, 'text': text,
              'original_prediction': str(original_prediction),
              'updated_utc': datetime.now(timezone.utc).isoformat()}
    existing = next((row for row in rows if row['sample_id'] == identity), None)
    if existing is not None:
        existing.update(record)
    else:
        rows.append(record)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return record, len(rows)


def _load_pairs(frame, base_dir, alphabet):
    images, texts = [], []
    for _, row in frame.iterrows():
        filename = Path(row.image_path)
        if not filename.is_absolute():
            filename = Path(base_dir) / filename
        with Image.open(filename) as im:
            images.append(preprocess_line(im))
        texts.append(correction_text(row.text, alphabet))
    return np.stack(images), texts


def load_correction_pairs(folder, alphabet):
    path = Path(folder) / 'corrections.csv'
    if not path.is_file():
        raise ValueError('No saved corrections yet. Save at least one image/text pair.')
    return _load_pairs(pd.read_csv(path, dtype=str, keep_default_na=False), folder, alphabet)


def load_replay_pairs(path, alphabet):
    """Optional CSV (image_path,text[,split]) of earlier *training* images, mixed into each
    update so the model does not forget. Only rows with split=train are used."""
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'image_path', 'text'} <= set(frame):
        raise ValueError('Replay CSV needs image_path,text columns.')
    if 'split' in frame:
        frame = frame[frame.split == 'train']
    if not len(frame):
        raise ValueError('Replay CSV contains no training examples.')
    return _load_pairs(frame, path.parent, alphabet)


def learn_corrections(model, correction_folder, device, output_folder,
                      steps=30, lr=1e-4, batch_size=8, replay_csv=None):
    """Fine-tune a copy of `model` on all saved corrections (half of each batch is replay data
    when a replay CSV is given). The update is kept only if the loss on the corrections did not
    increase. Returns (model to use from now on, report dict)."""
    alphabet = model.alphabet
    corrected_arrays, corrected_texts = load_correction_pairs(correction_folder, alphabet)
    replay_arrays, replay_texts = load_replay_pairs(replay_csv, alphabet) if replay_csv else (None, [])
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    before_path = output_folder / f'before_{stamp}.pt'
    save_checkpoint(model, before_path)

    candidate = build_model(model.arch, alphabet).to(device)
    candidate.load_state_dict(model.state_dict())
    for module in candidate.modules():          # tiny updates: keep BatchNorm statistics stable
        if isinstance(module, torch.nn.BatchNorm2d):
            module.momentum = 0.01
    batches = make_batches(corrected_arrays, corrected_texts, alphabet, batch_size)
    before_metrics, before_predictions, _ = evaluate(candidate, batches, device)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=1e-4)
    collate = Collate(alphabet)
    rng = np.random.default_rng(42)
    started = time.perf_counter()
    for step in range(steps):
        n_correct = batch_size if replay_arrays is None else max(1, batch_size // 2)
        chosen = rng.integers(0, len(corrected_texts), size=n_correct)
        arrays = [corrected_arrays[i] for i in chosen]
        texts = [corrected_texts[i] for i in chosen]
        if replay_arrays is not None:
            chosen_old = rng.integers(0, len(replay_texts), size=batch_size - n_correct)
            arrays.extend(replay_arrays[i] for i in chosen_old)
            texts.extend(replay_texts[i] for i in chosen_old)
        dataset = LineDataset(np.stack(arrays), texts, augment=True)
        images, targets, lengths, _ = collate([dataset[i] for i in range(len(dataset))])
        candidate.train()
        optimizer.zero_grad(set_to_none=True)
        loss = ctc_loss(candidate(images.to(device)), targets, lengths)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite correction-training loss. The original model was not changed.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1)
        optimizer.step()
        if (step + 1) % 10 == 0 or step == 0:
            print(f'Update {step + 1}/{steps}: CTC loss={loss.item():.4f}', flush=True)
    after_metrics, after_predictions, _ = evaluate(candidate, batches, device)

    if not np.isfinite(after_metrics['loss']) or after_metrics['loss'] > before_metrics['loss']:
        print('Correction-set loss increased. Keeping the original model; before snapshot:', before_path)
        return model, {'accepted': False, 'before': before_metrics, 'after': after_metrics, 'backup': str(before_path)}
    versioned = output_folder / f'updated_{stamp}.pt'
    save_checkpoint(candidate, versioned)
    save_checkpoint(candidate, output_folder / 'latest_corrected.pt')
    report = {'accepted': True, 'before_training_set_metrics': before_metrics,
              'after_training_set_metrics': after_metrics,
              'corrected_examples': len(corrected_texts), 'replay_examples': len(replay_texts),
              'steps': steps, 'lr': lr, 'elapsed_seconds': time.perf_counter() - started,
              'backup': str(before_path), 'checkpoint': str(versioned),
              'examples': [{'label': t, 'before': a, 'after': b}
                           for t, a, b in zip(corrected_texts, before_predictions, after_predictions)],
              'note': 'Metrics are on the correction training set, not independent test accuracy.'}
    (output_folder / f'update_{stamp}.json').write_text(json.dumps(report, indent=2))
    candidate.eval()
    return candidate, report
