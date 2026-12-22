IBD-PSC usage
=============

Run from the repository root in the environment described in README.md::

   python -m ibd_psc --data data --poison assets/test.pt --benign assets/clean --backdoored assets/positive --ids 20 21 --seed 42 --output results/run.json

Use a new JSON filename for each condition. Each folder needs a raw
torchvision ResNet-18 state dictionary named ``20.pth`` and ``21.pth``.
Supply aligned CIFAR-10 test tuples as described in README.md. Only use
trusted local files. The default device is CPU; CUDA is optional.

The first 128 sampled rows calibrate the layer count. Each checkpoint's
512 scores list 256 clean inputs followed by their triggered counterparts.
The summary reports input metrics by checkpoint group. The benign flag rate
is the model false positive rate; the backdoored flag rate is model recall.
Keep raw reports private: they contain checkpoint fingerprints and indices.
