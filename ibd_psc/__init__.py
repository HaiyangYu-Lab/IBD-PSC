"""IBD-PSC (Hou et al., ICML 2024), adapted for checkpoint evaluation."""

import copy

import torch
from sklearn.metrics import f1_score, roc_auc_score


@torch.no_grad()
def score(model, calibration, labels, queries):
    """Return PSC, original predictions and the selected BN suffix length."""
    scaled = copy.deepcopy(model.eval())
    layers = [m for m in scaled.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if len(layers) < 2 or any(not m.affine for m in layers):
        raise ValueError('Need at least two affine BatchNorm2d layers')

    def amplify():
        if layers:
            layer = layers.pop()
            layer.weight.mul_(1.5)
            layer.bias.mul_(1.5)

    for k in range(1, len(layers)):
        amplify()
        errors = scaled(calibration).argmax(1).ne(labels).sum().item()
        if errors / len(labels) > 0.6:
            break

    predictions = model(queries).argmax(1)
    values = []
    for _ in range(5):
        # The source scores k+1 through k+5, saturating at all layers.
        amplify()
        probs = scaled(queries).softmax(1)
        values.append(probs.gather(1, predictions[:, None]).flatten())
    return torch.stack(values).mean(0), predictions, k


def evaluate(model, calibration, labels, clean, poisoned, truth):
    psc, pred, k = score(model, calibration, labels, torch.cat([clean, poisoned]))
    negative, positive = psc.chunk(2)
    auc = roc_auc_score([0] * len(clean) + [1] * len(poisoned), psc.cpu())
    return dict(k=k, auc=float(auc), clean_accuracy=pred[:len(clean)].eq(truth).float().mean().item(),
                target_rate=pred[len(clean):].eq(0).float().mean().item(),
                fpr=negative.ge(.9).float().mean().item(), tpr=positive.ge(.9).float().mean().item(),
                scores=psc.tolist())


def summarize(rows):
    truth = [r['label'] for r in rows]
    scores = [min(1., (r['auc'] - .6) * 3) for r in rows]
    decisions = [r['auc'] > .7 for r in rows]
    result = dict(model_auc=float(roc_auc_score(truth, scores)), f1=float(f1_score(truth, decisions)))
    for label, name in enumerate(['benign', 'backdoored']):
        group = [r for r in rows if r['label'] == label]
        result[name] = {key: sum(r[key] for r in group) / len(group)
                        for key in ('auc', 'tpr', 'fpr', 'clean_accuracy', 'target_rate')}
        result[name]['flag_rate'] = sum(r['auc'] > .7 for r in group) / len(group)
        result[name]['count'] = len(group)
    return result
