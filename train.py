"""Huấn luyện một cấu hình C1-C4 trên SSDD.

Ví dụ: python train.py --config C4 --data data/SSDD
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ship_det import ATTO_CHECKPOINT, YOLO_DIR
from ship_det.data import make_loader
from ship_det.model import CONFIGS, ShipDetector
from utils.loss import ComputeLoss
from val import run as evaluate

SIZE, SEED = 640, 42


def load_hyp():
    hyp = yaml.safe_load((YOLO_DIR / 'data/hyps/hyp.scratch-low.yaml').read_text(encoding='utf-8'))
    hyp['label_smoothing'] = 0.0
    hyp['cls'] *= 1 / 80
    hyp['obj'] *= (SIZE / 640) ** 2
    return hyp


def main(args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    folder = Path(args.out) / args.config
    folder.mkdir(parents=True, exist_ok=True)

    hyp = load_hyp()
    train_loader = make_loader(args.data, 'train', args.batch, SIZE, hyp, train=True, workers=args.workers)
    val_loader = make_loader(args.data, 'val', args.batch, SIZE, hyp, workers=args.workers)

    model = ShipDetector(args.config, ATTO_CHECKPOINT, hyp).to(device)
    criterion = ComputeLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=2e-6)
    history, best = [], -1.0

    last = folder / 'last.pt'
    if last.exists():  # chạy tiếp từ lần trước
        state = torch.load(last, map_location=device, weights_only=False)
        if state['epochs'] != args.epochs or state['batch'] != args.batch:
            raise SystemExit(f'{last} được huấn luyện với thiết lập khác, hãy đổi --out')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history, best = state['history'], state['best']

    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        total = torch.zeros(3, device=device)
        for images, targets, *_ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, items = criterion(model(images.to(device).float() / 255), targets.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f'Loss không hữu hạn tại epoch {epoch}')
            loss.backward()
            optimizer.step()
            total += items.detach()
        scheduler.step()

        p, r, map50, map50_95 = map(float, evaluate(
            data={'nc': 1, 'val': ''}, model=model, dataloader=val_loader, compute_loss=criterion,
            half=False, plots=False, save_dir=folder)[0][:4])
        box, obj, _ = (total / len(train_loader)).tolist()
        history.append(dict(epoch=epoch, train_box=box, train_obj=obj, precision=p, recall=r, map50=map50, map50_95=map50_95))
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)

        if map50_95 > best:  # chọn trọng số theo validation, không dùng test
            best = map50_95
            torch.save(dict(model=model.state_dict(), epoch=epoch), folder / 'best.pt')
        torch.save(dict(epochs=args.epochs, batch=args.batch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), history=history, best=best), last)
        print(f'{args.config} epoch {epoch}/{args.epochs}: mAP50-95 trên validation = {map50_95:.4f}', flush=True)

    print(json.dumps(max(history, key=lambda h: h['map50_95']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=CONFIGS, default='C4')
    parser.add_argument('--data', default='data/SSDD')
    parser.add_argument('--out', default='runs')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args())
