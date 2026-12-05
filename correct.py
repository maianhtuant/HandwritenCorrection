"""Correct the model's reading of an image and fine-tune the model on the corrections.

Interactive (asks for each row):
    python correct.py images/testImage5.jpeg
Non-interactive:
    python correct.py images/testImage5.jpeg --fix 2 "x=(9·10)/30" --fix 3 "x=3"

For each row: press Enter to skip it, type '.' if the reading is already right (it is
still used for learning), or type the text that is actually written.
The base checkpoint is never changed; updated weights go to checkpoints/corrections/.
"""
import argparse
import json
from pathlib import Path

from hwcorrect.config import CORRECTION_DIR, UPDATE_DIR, get_device
from hwcorrect.corrections import correction_text, learn_corrections, save_human_correction
from hwcorrect.decoding import read_line_best
from hwcorrect.reader import load_page, read_image
from predict import add_common_args, load_model, save_rows


def ask(rows):
    labels = {}
    for r in rows:
        answer = input(f"Row {r['line']} read {r['prediction']!r} -> correct text (Enter = skip, '.' = keep): ").strip()
        if answer == '.':
            labels[r['line']] = r['prediction']
        elif answer:
            labels[r['line']] = answer
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--fix', nargs=2, action='append', metavar=('ROW', 'TEXT'), default=[],
                   help='label for one row (repeatable); skips the interactive questions')
    p.add_argument('--no-learn', action='store_true', help='only save the corrections')
    p.add_argument('--steps', type=int, default=30, help='fine-tuning steps per update')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--replay-csv', type=Path, default=None,
                   help='CSV image_path,text[,split] of old training images to mix in (reduces forgetting)')
    args = p.parse_args()

    device = get_device()
    model = load_model(args.checkpoint, device)
    rows = read_image(load_page(args.image, args.crop), model, device, args.mode)
    print('Row crops saved in', save_rows(rows, Path('outputs') / args.image.stem))

    labels = {int(n): t for n, t in args.fix} if args.fix else ask(rows)
    if not labels:
        print('Nothing selected.')
        return
    by_line = {r['line']: r for r in rows}
    # Validate every label first, so nothing is saved if one of them is unusable.
    try:
        corrected = [(by_line[n], correction_text(t, model.alphabet)) for n, t in sorted(labels.items())]
    except KeyError as e:
        raise SystemExit(f'There is no row {e}.')
    except ValueError as e:
        raise SystemExit(str(e))
    before = {r['line']: read_line_best(model, r['image'], device) for r, _ in corrected}
    for r, text in corrected:
        _, count = save_human_correction(r['image'], text, r['prediction'], CORRECTION_DIR, model.alphabet)
    print(f'Saved {len(corrected)} corrections. Total corrected images: {count} (in {CORRECTION_DIR})')
    if args.no_learn:
        return

    model, report = learn_corrections(model, CORRECTION_DIR, device, UPDATE_DIR,
                                      steps=args.steps, lr=args.lr, replay_csv=args.replay_csv)
    for r, text in corrected:
        after = read_line_best(model, r['image'], device)
        print(f"Row {r['line']}: before={before[r['line']]!r}; after={after!r}; label={text!r}")
    print('Update accepted:', report['accepted'])
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}, indent=2))
    print('These are training examples. Test on other images before claiming improved accuracy.')


if __name__ == '__main__':
    main()
