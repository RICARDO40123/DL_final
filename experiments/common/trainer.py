import json
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from experiments.common.config import TrainConfig
from experiments.common.dataset import SegDataset
from experiments.common.losses import BCEDiceLoss
from experiments.common.metrics import compute_iou_f1, evaluate_loader
from experiments.common.utils import AverageMeter, setup_logger
from experiments.models import build_model


def train(cfg: TrainConfig):
    cfg.apply_model_defaults()
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")

    result_dir = cfg.result_dir()
    os.makedirs(result_dir, exist_ok=True)
    logger = setup_logger(os.path.join(result_dir, "log.txt"))

    data_path = os.path.join(cfg.data_root, cfg.dataset)
    train_ds = SegDataset(data_path, "train", img_size=cfg.img_size)
    val_ds = SegDataset(data_path, "val", img_size=cfg.img_size)

    pin = torch.cuda.is_available()
    nw = cfg.num_workers
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=nw, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=min(nw, 1), pin_memory=pin,
    )

    model = build_model(cfg).to(device)
    optimizer = optim.SGD(
        model.parameters(), lr=cfg.base_lr,
        momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )
    criterion = BCEDiceLoss().to(device)

    max_iterations = len(train_loader) * cfg.epochs
    iter_num = 0
    best_iou = 0.0
    best_metrics = {}

    logger.info(f"Config: {cfg}")
    logger.info(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    logger.info(f"{len(train_loader)} iterations/epoch, {cfg.epochs} epochs")

    for epoch in range(cfg.epochs):
        model.train()
        train_loss = AverageMeter()
        train_iou = AverageMeter()

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            iou, _ = compute_iou_f1(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr = cfg.base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            iter_num += 1

            train_loss.update(loss.item(), images.size(0))
            train_iou.update(iou, images.size(0))

        val_loss, val_iou, val_f1 = evaluate_loader(model, val_loader, device, criterion)

        logger.info(
            f"epoch [{epoch}/{cfg.epochs}] "
            f"train_loss: {train_loss.avg:.4f} train_iou: {train_iou.avg:.4f} "
            f"val_loss: {val_loss:.4f} val_iou: {val_iou:.4f} val_f1: {val_f1:.4f}"
        )

        if val_iou > best_iou:
            best_iou = val_iou
            best_metrics = {
                "epoch": epoch,
                "val_iou": val_iou,
                "val_f1": val_f1,
            }
            ckpt_path = os.path.join(result_dir, "best.pth")
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"=> saved best model (val_iou={val_iou:.4f})")

    best_metrics["epochs"] = cfg.epochs
    metrics_path = os.path.join(result_dir, "best_val_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(best_metrics, f, indent=2)

    logger.info(f"Training finished. Best val IoU: {best_iou:.4f}")
    return result_dir
