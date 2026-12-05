# Handwritten Math Correction

CS4210 final project. The program takes a photo of a handwritten algebra solution, reads each row,
checks each step with sympy and says if the final answer is RIGHT or WRONG. If it misreads a row,
you can type the correct text and the model is fine-tuned on that correction.

The recognition models are trained from scratch (no pretrained weights).

Pipeline:

```
photo -> segmentation (rows, fraction bars) -> ResNet + BiLSTM + CTC reader -> beam search
      -> sympy step check -> RIGHT / WRONG
      -> (optional) user corrects a row -> fine-tune -> new checkpoint
```

## Quick start

Needs Python 3.10+.

```bash
git clone https://github.com/maianhtuant/HandwritenCorrection.git
cd HandwritenCorrection
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python predict.py images/testImage5.jpeg
```

Output:

```
Row 1: 9/30=x/10        OK
Row 2: ⇒x=(9·10)/30     OK
Row 3: x=3              OK
RESULT: RIGHT
```

The trained models are already in `checkpoints/`, so you don't need to train anything to run it.

## Dependencies

See `requirements.txt`: torch, torchvision (only used to download MNIST), numpy, pandas, Pillow,
scipy, sympy. jupyter, ipywidgets and matplotlib are only needed for the demo notebook.
It runs on CUDA, Apple MPS or CPU (picked automatically).

## Where things are

| File | What it does |
|---|---|
| `train.py` | training (`--stage base / space / slash / crnn`) |
| `predict.py` | inference: read and grade one image |
| `correct.py` | correct misread rows and fine-tune the model |
| `demo.ipynb` | demo notebook (shows row crops, grading, a correction form, training curves) |
| `notebooks/development_colab.ipynb` | the Colab notebook I trained the checkpoints with (outputs kept) |
| `hwcorrect/` | the actual code, used by all of the above |
| `checkpoints/` | trained models (`mltu_resnet_slash.pt` is the final one) and training history CSVs |
| `images/` | test photos |

Inside `hwcorrect/`:

- `config.py` - constants (input size 40x320), paths, device, seeds
- `data.py` - preprocessing, synthetic equation images, augmentation, batching
- `datasets.py` - downloads MNIST and IAM Words
- `model.py` - the CRNN baseline and the ResNet+BiLSTM model, save/load, adding new characters
- `decoding.py` - CTC loss, greedy and beam search decoding
- `training.py` - training loop, CER / exact match
- `segmentation.py` - splitting the page into rows, finding fraction bars
- `reader.py` - reads a whole page (2-D reader, line strips, or a single line)
- `grading.py` - checks the steps with sympy
- `corrections.py` - saves corrections and fine-tunes on them

## Running

Inference:

```bash
python predict.py images/testImage5.jpeg
python predict.py photo.jpg --mode lines           # simple line-strip reader
python predict.py photo.jpg --problem "9/30=x/10"  # give the problem instead of using row 1
python predict.py photo.jpg --crop 0 0.1 1 0.8     # crop the photo first (fractions of width/height)
```

Row crops and `transcription.json` go to `outputs/<image name>/`. The input should be one problem,
dark ink on light paper, with some space between rows.

Correcting the model:

```bash
python correct.py images/testImage5.jpeg                        # asks about each row
python correct.py images/testImage5.jpeg --fix 2 "x=(9·10)/30"  # or give the fix directly
```

For each row press Enter to skip, `.` if it was read right, or type what is actually written.
Corrections are saved in `human_corrections/` and the new weights in
`checkpoints/corrections/latest_corrected.pt`, which `predict.py` uses from then on. The original
checkpoint is not overwritten.

Demo: `jupyter notebook demo.ipynb`, or open it in Colab (the first cell clones the repo).

## Training

I trained the included checkpoints in Colab (NVIDIA L4) with `notebooks/development_colab.ipynb`.
`train.py` is the same training code as a script. The stages have to be run in order since each one
starts from the previous checkpoint:

| Stage | Command | Data | Output |
|---|---|---|---|
| 1 | `python train.py --stage base` | IAM words + 40k synthetic equations | `mltu_resnet.pt` |
| 2 | `python train.py --stage space` | + IAM lines with spaces, `%` lines | `mltu_resnet_space.pt` |
| 3 | `python train.py --stage slash` | + `/` and `·` lines | `mltu_resnet_slash.pt` (final) |
| baseline | `python train.py --stage crnn` | synthetic equations only | `crnn_ctc.pt` |

MNIST and IAM Words (about 1 GB) are downloaded to `data/` the first time (or use `--iam-zip` if you
already have `IAM_Words.zip`). You really need a GPU for this. Seeds are fixed and each stage writes a
`<name>_history.csv` with validation CER and exact match per epoch.
Other options: `--epochs`, `--batch`, `--workers`, `--init <checkpoint>`, `--no-iam`.

## Method

Model (`model.py`): a 40x320 grayscale line goes through 9 residual conv blocks (16 to 64 channels),
a BiLSTM (128 per direction) and a linear layer, giving 80 time steps of character scores. It is trained
with CTC loss (class 0 is blank). The architecture follows the
[mltu](https://github.com/pythonlessons/mltu) handwriting model, rewritten in PyTorch with 1-channel
input. A smaller CNN+BiLSTM (`crnn_ctc`) is used as a baseline.

Data (`data.py`, `datasets.py`):
- IAM Words for real handwriting.
- Synthetic equations like `3x+5=20` or `9/30=x/10`. The digits are real MNIST images and the symbols
  `x + - = % / ·` are drawn as random strokes. Training lines use MNIST train digits and validation
  lines use MNIST test digits.
- Lines with spaces made by putting consecutive IAM words back at their positions on the page.
  Validation uses different forms than training.

Training (`training.py`): Adam, ReduceLROnPlateau, early stopping on validation CER, gradient clipping
and augmentation (erode/dilate, blur, scale, rotation, lighter ink, noise). To add new characters
(space, `%`, `/`, `·`) the output layer is made bigger: the old weights stay the same and the new
rows start at the mean. Some old data is mixed in so the model doesn't forget what it learned before.

Inference (`decoding.py`, `reader.py`, `segmentation.py`): beam search is run on the crop and on a copy
with the gaps squeezed, and the most likely result that is a valid equation is used. The 2-D reader
looks for fraction bars (long flat strokes with ink above and below), reads the top and bottom
separately and then groups everything into rows. `=`, `-` and `/` are recognised from their shape.
If the best reading of a row doesn't make sense mathematically, it uses the next best one that does
(if it is within 5 log-prob of the best) and marks the row as uncertain.

Grading (`grading.py`): every row is parsed with sympy. Rows with only numbers have to be equal,
rows with x have to have the same solution as the problem, and the last row has to be `x = <number>`
with the right value.

Fine-tuning on corrections (`corrections.py`): a copy of the model is trained for 30 steps
(lr 1e-4, BatchNorm momentum 0.01). If the loss on the corrections goes up, the update is thrown away.
A before/after snapshot and a JSON report are saved each time.

## Results

Validation numbers at the best epoch, from the `*_history.csv` files. CER = character error rate
(lower is better), Exact = whole line correct.

| Checkpoint | Epochs (best) | Validation set | CER | Exact |
|---|---|---|---|---|
| `mltu_resnet.pt` | 40 (40) | IAM words | 0.086 | 78.0% |
| | | synthetic equations | 0.011 | 90.9% |
| `mltu_resnet_space.pt` | 15 (15) | IAM lines with spaces | 0.067 | 52.6% |
| | | `%` lines | 0.013 | 93.6% |
| | | synthetic equations | 0.008 | 93.1% |
| | | IAM words | 0.075 | 80.0% |
| `mltu_resnet_slash.pt` (final) | 6, early stop (3) | `/` and `·` lines | 0.007 | 95.1% |
| | | synthetic equations | 0.006 | 95.0% |
| | | IAM words | 0.081 | 79.3% |

On the real photos:

| Image | Read as | Grade |
|---|---|---|
| `testImage5.jpeg` | `9/30=x/10`, `⇒x=(9·10)/30`, `x=3` | RIGHT (correct) |
| `testImage3.png` | `9/30=x/10`, `x=(9·10)/30=3` | RIGHT (correct) |
| `testImage4.png` | page with several problems and English text | doesn't work, only one problem per image is supported |

The synthetic validation data is easier than real photos, and there are only a few real test photos,
so these numbers are probably better than what you'd get in practice.

## Limitations

- Rows need to be in one column with space between them. Touching rows, skewed photos or several
  problems on one page break the segmentation (`--crop` can help).
- It can only read characters that are in the model's alphabet.
- The before/after numbers after a correction are measured on the corrections themselves, not on new images.

## Use of AI tools

I used AI tools (Claude) as an assistant during this project: for suggestions on the approach and
code, for help fixing errors, for refactoring the Colab notebook into the scripts and `hwcorrect/`
package, and for writing this README. I reviewed, tested and can explain all of the submitted code.
