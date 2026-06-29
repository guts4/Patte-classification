This repository contains the training script.

## Environment

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The first run downloads the ImageNet-pretrained DenseNet201 weights through
torchvision unless they are already cached.

## Data Layout

The script expects this directory structure:

```text
data/
  predict_masks/
    SAG/
      train/
    COR/
      train/
```

## Run

Run the SAG experiment:

```bash
python3 classification.py --view SAG
```

Run the COR experiment:

```bash
python3 classification.py --view COR
```

The script runs 10 seeds for 30 epochs and writes the best model weights under
`results_SAG/weights/SAG/` or `results_COR/weights/COR/`.
