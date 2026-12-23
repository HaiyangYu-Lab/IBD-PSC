# IBD-PSC for CIFAR-10

This adaptation evaluates input-level backdoor detection and a separate GBD
checkpoint ranking heuristic. It requires known triggered examples for ranking.
See [results](RESULTS.md) for limitations.

## Installation and use

Use a fresh Python 3.11 conda environment on Linux. Poetry uses the active
environment. From this directory:

```bash
conda create -n ibd-psc python=3.11 -y
conda activate ibd-psc
python -m pip install -r requirements.list.txt
# Alternatively, with Poetry 2.1: poetry install --no-root
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
python -m ibd_psc --help
python -m ibd_psc --data data --poison assets/test.pt --benign assets/clean \
  --backdoored assets/positive --ids 20 21 22 23 24 25 --seed 42 --output results/run.json
```

Supply trusted files locally. Place the extracted CIFAR-10 Python archive under
`data/cifar-10-batches-py/`. Both checkpoint directories must contain one
`<id>.pth` per requested integer, a raw `torchvision.models.resnet18(num_classes=10)`
state dictionary with the default stem. Use `torch.save` for `assets/test.pt`:
a list in CIFAR-10 test order of 10,000 `(image, 0, 1, original_label)` tuples
(target zero, poison flag one). Images are model-ready float32 CHW tensors
of shape 3×32×32. They are used as supplied. Clean RGB inputs in [0,1] use
means (0.4914,0.4822,0.4465) and standard deviations (0.2023,0.1994,0.2010).
Match preprocessing carefully; scale differences can confound detection.
No assets are bundled. Use a fresh output filename and keep reports private.

## Method and provenance

Hou, Feng, Hua, Luo, Zhang and Li, [IBD-PSC](https://arxiv.org/abs/2405.09786),
ICML 2024. Related implementation: [backdoor-toolbox](https://github.com/vtu81/backdoor-toolbox/blob/main/other_defenses_tool_box/IBD_PSC.py).
This is a rewritten adaptation of the GBD evaluation, with separate calibration
and paired test data. The maintainer authorized publication of this standalone adaptation. The cited upstream repository did not provide an explicit license when checked; no upstream license or additional licensing grant is asserted.

Scale the last k BatchNorm2d affine weights and biases by 1.5 until clean
calibration error exceeds 60%, stopping at one fewer than all layers. Average
the original predicted class probability for suffixes k+1 through k+5,
repeating the fully scaled network at saturation. Flag PSC ≥0.9. Rank models
by `min(1, 3*(input AUROC - 0.6))` and flag raw input AUROC >0.7. These
model-level conventions come from GBD. See `docs/index.rst` for output fields.
