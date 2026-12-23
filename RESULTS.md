# Paired CIFAR-10 evaluation

Run once per condition with its own aligned test file and positive directory:

```bash
for a in badnet AdaptiveBlend bpp refool sig wanet; do
  python -m ibd_psc --data data --poison "assets/$a.pt" --benign assets/clean \
    --backdoored "assets/$a" --ids 20 21 22 23 24 25 --seed 42 --output "results/$a.json"
done
```

Each condition uses six labeled backdoored ResNet-18s and the same six benign
controls. After reserving the first 1,000 test rows for exploratory work and
excluding class zero, the seeded permutation supplies 128 clean examples for
layer selection and 256 disjoint clean/triggered pairs for scoring. The cutoffs
in the README were fixed before scoring. AUROC chance level is 0.5. Input
metrics are means over the six positive checkpoints, including unsuccessful
triggers. Target response is the fraction predicted as class zero. Model
metrics compare all twelve checkpoints. All rates are fractions.

| Condition | Model AUROC | Model TPR | Model FPR | Model F1 | Input AUROC | Input TPR | Input FPR | Clean accuracy | Target response |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BadNets | 0.3889 | 0 | 0 | 0 | 0.4997 | 0.1836 | 0.1868 | 0.8177 | 0.0221 |
| AdaptiveBlend | 0.7500 | 0.6667 | 0.1667 | 0.7273 | 0.7263 | 0.2201 | 0.1562 | 0.8275 | 0.9935 |
| BPP | 1.0000 | 0.6667 | 0 | 0.8000 | 0.7587 | 0.6374 | 0.1224 | 0.7780 | 0.6230 |
| ReFool | 0.9722 | 1 | 0.1667 | 0.9231 | 0.8792 | 0.6634 | 0.1621 | 0.8372 | 0.9707 |
| SIG | 0.7778 | 0.6667 | 0.1667 | 0.7273 | 0.7643 | 0.4668 | 0.2012 | 0.8314 | 1.0000 |
| WaNet | 1.0000 | 1 | 0 | 1 | 0.9430 | 0.9297 | 0.0508 | 0.8034 | 0.9414 |

**Partial effect.** BadNets failed: no models were flagged and its target
response was close to benign controls (0.0130), suggesting a possible mismatch
between the supplied triggers and checkpoints. BPP includes 23 unchanged pairs.
AdaptiveBlend missed most triggered inputs at the fixed 0.9 cutoff despite
high target response. Clean accuracy and target response describe positive models.

The saved tensors vary in scale. Some are in [0,1] and others extend beyond
the clean normalized range. This can confound input detection even on benign
models. The small checkpoint sample, shared controls and shared images limit
generalization. This CPU evaluation tests the adaptation; the paper studies
input detection. Exact numerical reproduction requires private checkpoints
and paired inputs. No statistical significance claim is made.

## Follow-up: checkpoint-specific trigger compatibility

A separate development/validation/test protocol compared the same detector on
identical held-out models and image pairs, with the supplied BadNets probe versus
the identical patch positioned according to its checkpoint training metadata.
Each test condition uses eight positive and eight benign models, 128 separate
clean calibration rows and 256 evaluation pairs. No detector cutoff changed.

| Condition | Model AUROC, stored | Model AUROC, matched | Input AUROC, matched or unchanged | TP / 8 | FP / 8 |
|---|---:|---:|---:|---:|---:|
| BadNets | .4063 | .9219 | .8381 | 7 | 0 |
| AdaptiveBlend | .5938 | .5938 | .7009 | 5 | 2 |
| BPP | 1.0000 | 1.0000 | .7347 | 4 | 0 |
| ReFool | .8438 | .8438 | .8052 | 5 | 1 |
| SIG | .7656 | .7656 | .7169 | 5 | 1 |
| WaNet | 1.0000 | 1.0000 | .9402 | 8 | 0 |

BadNets input AUROC rose from .4983 to .8381; target response rose from .0264
to .7803. Five other conditions used identical inputs and scores. The matching
requires known training metadata and does not establish blind checkpoint detection.
One BadNets model remained undetected, and the development-set ranking regressed.
Use aligned, model-ready tensors and verify trigger placement and target response
before interpreting the score; for different model-specific probes, run the CLI
separately for each benign/positive pair with one ID and the corresponding test
file, then aggregate checkpoint scores across pairs. The follow-up used a private
partitioned evaluation harness and private weights, not a new detector version.
