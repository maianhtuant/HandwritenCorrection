"""Read a handwritten solution and grade it.

    python predict.py images/testImage5.jpeg
    python predict.py photo.jpg --mode lines --problem "9/30=x/10" --out outputs/photo
"""
import argparse
import json
from pathlib import Path

from hwcorrect.config import DEFAULT_CHECKPOINT, UPDATE_DIR, get_device
from hwcorrect.grading import grade_solution
from hwcorrect.model import load_checkpoint, resolve_checkpoint
from hwcorrect.reader import READERS, load_page, read_image


def add_common_args(p):
    p.add_argument('image', type=Path)
    p.add_argument('--checkpoint', type=Path, default=None,
                   help=f'default: {DEFAULT_CHECKPOINT.name}, or the newer corrected model in {UPDATE_DIR.name}/')
    p.add_argument('--mode', choices=sorted(READERS), default='page',
                   help='page = 2-D reader (default), lines = line strips, single = one cropped line')
    p.add_argument('--crop', type=float, nargs=4, metavar=('L', 'T', 'R', 'B'), default=None,
                   help='keep only this part of the image, as fractions 0..1')


def load_model(checkpoint, device):
    path = checkpoint or resolve_checkpoint(DEFAULT_CHECKPOINT, UPDATE_DIR / 'latest_corrected.pt')
    if not Path(path).is_file():
        raise SystemExit(f'Checkpoint not found: {path}. Train one with train.py or pass --checkpoint.')
    model = load_checkpoint(path, device)
    print('Loaded:', path)
    return model


def save_rows(rows, out_dir):
    """Save each row crop as PNG plus transcription.json, so the crops can be inspected."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r['image'].save(out / f"row_{r['line']:02d}.png")
    (out / 'transcription.json').write_text(json.dumps(
        [{'line': r['line'], 'crop': f"row_{r['line']:02d}.png", 'prediction': r['prediction'],
          'changed': r['changed']} for r in rows], ensure_ascii=False, indent=2))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--problem', default='', help="the original problem; default: the first row")
    p.add_argument('--out', type=Path, default=None, help='folder for row crops (default: outputs/<image name>)')
    args = p.parse_args()

    device = get_device()
    model = load_model(args.checkpoint, device)
    rows = read_image(load_page(args.image, args.crop), model, device, args.mode)
    out = save_rows(rows, args.out or Path('outputs') / args.image.stem)
    for r in rows:
        print(f"Row {r['line']}: {r['prediction']!r}")
    print('Row crops saved in', out)

    ok, reasons, lines = grade_solution(rows, args.problem)
    print('\nProblem:', args.problem or rows[0]['prediction'])
    for n, t, status in lines:
        print(f'  Row {n}: {t:<22} {status}')
    print('\nRESULT:', 'RIGHT' if ok else 'WRONG')
    for reason in reasons:
        print('  -', reason)
    if any(r['changed'] for r in rows):
        print('  (Some rows were read with low confidence: look at the crops before recording the grade.)')


if __name__ == '__main__':
    main()
