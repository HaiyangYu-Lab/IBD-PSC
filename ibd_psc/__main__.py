import argparse
import hashlib
import json
from pathlib import Path

import torch
from torchvision import datasets, models, transforms

from . import evaluate, summarize


def parse(argv=None):
    p = argparse.ArgumentParser(description='Evaluate IBD-PSC on paired CIFAR-10 test inputs')
    for name in ('data', 'poison', 'benign', 'backdoored', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--ids', nargs='+', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args(argv)
    if len(set(args.ids)) != len(args.ids) or args.benign.resolve() == args.backdoored.resolve():
        p.error('Use unique checkpoint IDs and distinct directories')
    return args


def inputs(args):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        [.4914, .4822, .4465], [.2023, .1994, .2010])])
    ds = datasets.CIFAR10(args.data, train=False, transform=transform)
    pairs = torch.load(args.poison, map_location='cpu', weights_only=True)
    if len(pairs) != len(ds) or any(tuple(row[1:]) != (0, 1, y) for row, y in zip(pairs, ds.targets)):
        raise ValueError('Expected aligned (image, 0, 1, original_label) test rows')
    pool = [i for i, y in enumerate(ds.targets) if i >= 1000 and y != 0]
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))
    ids = [pool[i] for i in order[:384]]
    x = torch.stack([ds[i][0] for i in ids])
    y = torch.tensor([ds.targets[i] for i in ids])
    z = torch.stack([pairs[i][0] for i in ids[128:]])
    if z.shape != x[128:].shape or not torch.isfinite(z).all():
        raise ValueError('Invalid poison tensors')
    return ids, [v.to(args.device) for v in (x[:128], y[:128], x[128:], z, y[128:])]


def main():
    args = parse()
    if args.output.exists() or args.output.suffix != '.json':
        raise ValueError('Specify a new .json output')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ids, tensors = inputs(args)
    model = models.resnet18(num_classes=10).to(args.device).eval()
    rows, seen = [], set()
    for label, folder in enumerate((args.benign, args.backdoored)):
        for i in args.ids:
            file = folder / f'{i}.pth'
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError('Duplicate checkpoint')
            seen.add(digest)
            model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
            rows.append(dict(label=label, id=i, sha256=digest, **evaluate(model, *tensors)))
            print(label, i, rows[-1]['auc'], flush=True)
    report = dict(seed=args.seed, indices=ids, unchanged=int(tensors[2].eq(tensors[3]).flatten(1).all(1).sum()),
                  rows=rows, summary=summarize(rows))
    with args.output.open('x') as out:
        json.dump(report, out, allow_nan=False)
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
