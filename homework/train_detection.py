# homework/train_detection.py
import torch
import torch.nn as nn
import torch.optim as optim

from homework.models import Detector, save_model
from homework.datasets.road_dataset import load_data  # <- this loader yields dict with image/depth/track

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_path = "drive_data/train"
    val_path = "drive_data/val"

    batch_size = 16
    lr = 1e-3
    epochs = 20
    lambda_depth = 1.0

    train_loader = load_data(
        dataset_path=train_path,
        return_dataloader=True,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = load_data(
        dataset_path=val_path,
        return_dataloader=True,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Detector(in_channels=3, num_classes=3).to(device)
    seg_criterion  = nn.CrossEntropyLoss()
    depth_criterion = nn.L1Loss()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    for epoch in range(1, epochs+1):
        model.train()
        seg_loss_sum, depth_loss_sum, n_batches = 0.0, 0.0, 0

        for batch in train_loader:
            imgs  = batch["image"].to(device)      # (B,3,96,128)
            depth = batch["depth"].to(device)      # (B,96,128), normalized [0,1]
            track = batch["track"].long().to(device)  # (B,96,128) ints in {0,1,2}

            optimizer.zero_grad()
            logits, raw_depth = model(imgs)

            loss_seg   = seg_criterion(logits, track)
            loss_depth = depth_criterion(torch.sigmoid(raw_depth), depth)  # supervise in [0,1]
            loss = loss_seg + lambda_depth * loss_depth

            loss.backward()
            optimizer.step()

            seg_loss_sum += float(loss_seg.item())
            depth_loss_sum += float(loss_depth.item())
            n_batches += 1

        print(f"[Epoch {epoch:02d}] seg_loss={seg_loss_sum/n_batches:.4f}  depth_mae={depth_loss_sum/n_batches:.4f}")

        model.eval()
        mae_sum, mae_lane_sum, px, px_lane = 0.0, 0.0, 0, 0
        iou_tp = [0,0,0]; iou_fp = [0,0,0]; iou_fn = [0,0,0]

        with torch.inference_mode():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                depth = batch["depth"].to(device)
                track = batch["track"].long().to(device)

                pred, depth_pred = model.predict(imgs)   # pred: (B,H,W) longs; depth_pred in [0,1]
                mae_sum += torch.abs(depth_pred - depth).sum().item()
                px += depth.numel()

                lane_mask = (track != 0)
                if lane_mask.any():
                    mae_lane_sum += torch.abs(depth_pred - depth)[lane_mask].sum().item()
                    px_lane += lane_mask.sum().item()

                for cls in (0,1,2):
                    pred_c = (pred == cls)
                    gt_c   = (track == cls)
                    tp = (pred_c & gt_c).sum().item()
                    fp = (pred_c & ~gt_c).sum().item()
                    fn = (~pred_c & gt_c).sum().item()
                    iou_tp[cls] += tp; iou_fp[cls] += fp; iou_fn[cls] += fn

        mean_iou = 0.0
        for cls in (0,1,2):
            denom = iou_tp[cls] + iou_fp[cls] + iou_fn[cls]
            if denom > 0:
                mean_iou += iou_tp[cls] / denom
        mean_iou /= 3.0

        mae = mae_sum / max(px, 1)
        mae_lane = mae_lane_sum / max(px_lane, 1)

        print(f"          val_mIoU={mean_iou:.4f}  val_MAE={mae:.4f}  val_MAE_lane={mae_lane:.4f}\n")

        scheduler.step()

    path = save_model(model)
    print(f"Model saved to: {path}")


if __name__ == "__main__":
    main()
