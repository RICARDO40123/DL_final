"""统一指标：IoU + F1（算法与 LLM4Seg / 论文一致）。"""

import torch


def _to_binary_numpy(output, target, threshold=0.5):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).detach().cpu().numpy()
    if torch.is_tensor(target):
        target = target.detach().cpu().numpy()
    pred = output > threshold
    gt = target > threshold
    return pred, gt


def get_sensitivity(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = GT == torch.max(GT)
    TP = ((SR == 1).byte() + (GT == 1).byte()) == 2
    FN = ((SR == 0).byte() + (GT == 1).byte()) == 2
    return float(torch.sum(TP)) / (float(torch.sum(TP + FN)) + 1e-6)


def get_precision(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = GT == torch.max(GT)
    TP = ((SR == 1).byte() + (GT == 1).byte()) == 2
    FP = ((SR == 1).byte() + (GT == 0).byte()) == 2
    return float(torch.sum(TP)) / (float(torch.sum(TP + FP)) + 1e-6)


def compute_iou_f1(output, target, threshold=0.5):
    """
    Args:
        output: logits (B,1,H,W) or (B,H,W)
        target: float mask (B,1,H,W), 0~1
    Returns:
        iou, f1 (float, batch mean)
    """
    smooth = 1e-5
    pred_np, gt_np = _to_binary_numpy(output, target, threshold)

    intersection = (pred_np & gt_np).sum()
    union = (pred_np | gt_np).sum()
    iou = float((intersection + smooth) / (union + smooth))

    pred_t = torch.tensor(pred_np)
    gt_t = torch.tensor(gt_np)
    se = get_sensitivity(pred_t, gt_t, threshold)
    pc = get_precision(pred_t, gt_t, threshold)
    f1 = 2 * se * pc / (se + pc + 1e-6)
    return iou, f1


def evaluate_loader(model, loader, device, criterion=None):
    """在 DataLoader 上评估，返回 avg_loss, avg_iou, avg_f1。"""
    model.eval()
    total_loss, total_iou, total_f1, n = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            if criterion is not None:
                total_loss += criterion(outputs, labels).item() * images.size(0)
            iou, f1 = compute_iou_f1(outputs, labels)
            total_iou += iou * images.size(0)
            total_f1 += f1 * images.size(0)
            n += images.size(0)
    avg_loss = total_loss / n if criterion is not None else 0.0
    return avg_loss, total_iou / n, total_f1 / n
