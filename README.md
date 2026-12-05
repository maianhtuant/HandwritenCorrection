# Handwritten Math Correction

Reads a photo of a handwritten algebra solution, transcribes each row, checks every step
with a symbolic solver, and grades the final answer as RIGHT or WRONG. When the reader gets
something wrong, you type the correct text and the model **fine-tunes on your correction**
(human-in-the-loop learning).

All recognition models are **trained from scratch**. No pretrained weights are downloaded.

## Quick start

```bash
git clone https://github.com/maianhtuant/HandwritenCorrection.git && cd HandwritenCorrection
python -m venv .venv && source .venv/bin/activate      # Python 3.10+; Windows: .venv\Scripts\activate
pip install -r requirements.txt
python predict.py images/testImage5.jpeg               # inference + grading with the included model
jupyter notebook demo.ipynb                            # interactive demo
```

Trained checkpoints are included, so no training is needed to run the demo.
Training code: `train.py` (see [Training](#training-reproducing-the-model)).

```
photo ─► segmentation (lines / 2-D with fraction bars) ─► ResNet + BiLSTM + CTC reader
      ─► beam search, prefer well-formed equations ─► sympy step checker ─► RIGHT / WRONG
      ─► (optional) user fixes the text ─► save correction ─► fine-tune ─► new checkpoint
```

Example (`images/testImage5.jpeg`):

```
Row 1: 9/30=x/10        OK
Row 2: ⇒x=(9·10)/30     OK
Row 3: x=3              OK
RESULT: RIGHT
```

## Repository layout

```
├── train.py              TRAINING: python train.py --stage base|space|slash|crnn
├── predict.py            INFERENCE: read + grade one image
├── correct.py            LEARNING FROM CORRECTIONS: fix wrong rows, fine-tune
├── demo.ipynb            DEMO notebook: calls the same functions, shows crops and a correction UI
├── hwcorrect/            the library
│   ├── config.py           constants (40x320 input), default paths, device, seeding
│   ├── data.py             preprocessing, synthetic handwritten equations, augmentation, batching
│   ├── datasets.py         MNIST and IAM Words download / caching / splits
│   ├── model.py            CRNN baseline, mltu-style ResNet+BiLSTM, checkpoints, alphabet extension
│   ├── decoding.py         CTC loss, greedy + prefix beam search, line reader
│   ├── training.py         CER / exact-match metrics, evaluation, training loop with early stopping
│   ├── segmentation.py     connected components, line strips, fraction-bar detection
│   ├── reader.py           page readers: 2-D page, line strips, single line
│   ├── grading.py          sympy step check and RIGHT/WRONG grading
│   └── corrections.py      store corrections, safe fine-tuning with before/after snapshots
├── checkpoints/          trained models (mltu_resnet_slash.pt = final) + *_history.csv
├── images/               test photos
└── notebooks/development_colab.ipynb   original Colab notebook that produced the checkpoints (with outputs)
```

## Installation

Python 3.10+.

```bash
git clone https://github.com/maianhtuant/HandwritenCorrection.git && cd HandwritenCorrection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: `torch`, `torchvision` (MNIST download only), `numpy`, `pandas`, `Pillow`,
`scipy`, `sympy`, plus `jupyter`, `ipywidgets` and `matplotlib` for the demo notebook.
The device is chosen automatically: CUDA, then Apple MPS, then CPU.

## How to run

### Inference / grading

```bash
python predict.py images/testImage5.jpeg
python predict.py photo.jpg --mode lines           # line-strip reader instead of the 2-D reader
python predict.py photo.jpg --problem "9/30=x/10"  # give the original problem explicitly
python predict.py photo.jpg --crop 0 0.1 1 0.8     # keep only part of the photo (fractions)
```

Row crops and `transcription.json` are written to `outputs/<image name>/` so you can check them.
Input should be one problem, dark ink on light paper, with clearly separated rows.

### Learning from corrections

```bash
python correct.py images/testImage5.jpeg                        # asks about each row
python correct.py images/testImage5.jpeg --fix 2 "x=(9·10)/30"  # non-interactive
```

For each row, press Enter to skip, `.` if it was read correctly, or type what is actually written.
The corrections are saved in `human_corrections/` and the model is fine-tuned. Updated weights go to
`checkpoints/corrections/latest_corrected.pt`, which `predict.py` uses automatically from then on.
The base checkpoint is never overwritten.

### Demo notebook

`jupyter notebook demo.ipynb` (or open it in Colab; the first cell clones the repo).
It loads the model, shows the row crops, grades them, gives an editable correction form,
and plots the saved training curves.

### Training (reproducing the model)

The included checkpoints were produced by the original Colab notebook
(`notebooks/development_colab.ipynb`, outputs kept as the training record). `train.py` runs the same
pipeline as a script. Run the stages in order. Each stage starts from the previous checkpoint:

| Stage | Command | Data | Output |
|---|---|---|---|
| 1 | `python train.py --stage base` | IAM words + 40k synthetic equations | `checkpoints/mltu_resnet.pt` |
| 2 | `python train.py --stage space` | + real IAM lines (spaces), `%` lines, replay | `mltu_resnet_space.pt` |
| 3 | `python train.py --stage slash` | + `/` and `·` lines, replay | `mltu_resnet_slash.pt` (**final**) |
| baseline | `python train.py --stage crnn` | synthetic equations only | `crnn_ctc.pt` |

MNIST and IAM Words (~1 GB) are downloaded into `data/` on the first run (or pass `--iam-zip`
with an existing `IAM_Words.zip`). A GPU is strongly recommended. In Colab:
`!git clone https://github.com/maianhtuant/HandwritenCorrection.git && cd HandwritenCorrection && pip install -r requirements.txt && python train.py --stage base`.
Seeds are fixed, and every stage writes `<name>_history.csv` with validation CER and exact match per epoch.
Useful flags: `--epochs`, `--batch`, `--workers`, `--init <checkpoint>`, `--no-iam`.

## Method

**Model** (`hwcorrect/model.py`). Input is a 40×320 grayscale line. Nine residual conv blocks
(16→64 channels) feed a BiLSTM (128 units per direction), then a linear layer gives one score per
character class at each of 80 time steps, trained with CTC loss (class 0 = blank). This is a
PyTorch port of the [mltu](https://github.com/pythonlessons/mltu) handwriting model, changed to
use 1-channel input and to keep 80 time steps. A smaller CNN+BiLSTM (`crnn_ctc`) is the baseline.

**Data** (`data.py`, `datasets.py`).
- *IAM Words*: real English handwriting.
- *Synthetic equations* like `3x+5=20` and `9/30=x/10`. Real MNIST digit images are used as the
  digits; `x + - = % / ·` are drawn as random pen strokes, with gap, stroke-width and shear jitter.
  Train lines use MNIST-train digits and validation lines use MNIST-test digits, so no digit image is shared.
- Lines with spaces are rebuilt from consecutive IAM words at their original page positions.
  Whole forms are held out for validation.

**Training** (`training.py`, `train.py`). Adam, ReduceLROnPlateau and early stopping on mean
validation CER, gradient clipping, and augmentation (erode/dilate, blur, scale, rotate, fainter ink, noise).
New characters are added by **growing the output layer** (`extend_alphabet`): old class weights are kept
exactly and the new rows start from the mean. Old data is replayed so earlier skills are not forgotten.

**Inference** (`decoding.py`, `reader.py`, `segmentation.py`). CTC prefix beam search runs over the
crop and a gap-compressed copy, and the most likely candidate that is a well-formed equation wins.
The 2-D reader finds fraction bars (long flat strokes with ink just above and below, slanted bars too),
reads the numerator and denominator separately, groups everything into rows, and recognises `=`, `-`
and `/` from stroke geometry. If the most likely row does not check out mathematically, it takes
the most likely one that does, but only within 5 log-prob units of the best, and marks the row as uncertain.

**Grading** (`grading.py`). Each row is parsed with sympy. Rows with only numbers must be equal,
rows with x must keep the problem's solution set, and the last row must be `x = number` with the right value.

**Learning from corrections** (`corrections.py`). A copy of the model is fine-tuned for 30 steps
(lr 1e-4, BatchNorm momentum 0.01, optional replay CSV). The update is **rejected** if loss on the
corrections increases. Before/after snapshots and a JSON report are saved for every update.

**Metrics**: character error rate (edit distance / label length) and exact-match accuracy on held-out validation sets.

## Results

The models were trained on Google Colab (NVIDIA L4) with `notebooks/development_colab.ipynb` and are included in `checkpoints/`.
The numbers are validation metrics at the saved (best) epoch, taken from the `*_history.csv` files.
CER = character error rate (lower is better). Exact = whole line read correctly.

| Stage (checkpoint) | Epochs run (best) | Validation set | CER | Exact |
|---|---|---|---|---|
| base (`mltu_resnet.pt`) | 40 (40) | IAM words | 0.086 | 78.0% |
| | | synthetic equations | 0.011 | 90.9% |
| space (`mltu_resnet_space.pt`) | 15 (15) | IAM lines with spaces | 0.067 | 52.6% |
| | | `%` lines | 0.013 | 93.6% |
| | | synthetic equations | 0.008 | 93.1% |
| | | IAM words | 0.075 | 80.0% |
| slash (`mltu_resnet_slash.pt`, **final**) | 6, early stop (3) | `/` and `·` lines | 0.007 | 95.1% |
| | | synthetic equations | 0.006 | 95.0% |
| | | IAM words | 0.081 | 79.3% |

Real photos (final model, `python predict.py images/<file>`):

| Image | Read as | Grade |
|---|---|---|
| `testImage5.jpeg` | `9/30=x/10` · `⇒x=(9·10)/30` · `x=3` | RIGHT (correct) |
| `testImage3.png` | `9/30=x/10` · `x=(9·10)/30=3` | RIGHT (correct) |
| `testImage4.png` | several problems and English text on one page | fails: outside the supported input (one problem per image) |

The synthetic validation sets are generated, so they are easier than real photos. The real-photo
test set is small. Both are limits of this evaluation.

## Limitations

- Expects one column of rows with gaps between them. Touching rows, heavy skew or several problems on a page confuse segmentation (use `--crop`).
- Only characters in the checkpoint's alphabet can be read (printed by the demo notebook).
- After an update, the before/after numbers are measured on the corrections themselves, not on separate test images.
