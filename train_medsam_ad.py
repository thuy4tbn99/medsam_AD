# train_medsam_breast.py
import os, glob, random, argparse
import numpy as np
import cv2
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import monai
from segment_anything import sam_model_registry


def list_pairs(root_dir):
    # root_dir: Breast_AD/train or Breast_AD/valid
    img_dirs = glob.glob(os.path.join(root_dir, "*", "img"))
    pairs = []
    print("[DEBUG] root_dir:", root_dir)
    print("[DEBUG] img_dirs found:", len(img_dirs))
    for img_dir in img_dirs:
        mask_dir = img_dir.replace(os.sep + "img", os.sep + "anomaly_mask")
        if not os.path.isdir(mask_dir):
            continue
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
            base = os.path.splitext(os.path.basename(img_path))[0]
            # find mask with same stem (any extension)
            cand = glob.glob(os.path.join(mask_dir, base + ".*"))
            if len(cand) == 0:
                continue
            mask_path = cand[0]
            pairs.append((img_path, mask_path))
    return pairs


def read_image_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    # binarize to {0,1}
    m = (m > 0).astype(np.uint8)
    return m


class BreastSegDataset(Dataset):
    def __init__(self, pairs, image_size=1024, bbox_shift=20, skip_empty=False):
        self.pairs = pairs
        self.image_size = image_size
        self.bbox_shift = bbox_shift
        self.skip_empty = skip_empty

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = read_image_rgb(img_path)          # H,W,3 uint8
        mask = read_mask(mask_path)             # H,W {0,1}

        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        if self.skip_empty and mask.sum() == 0:
            ridx = random.randint(0, len(self.pairs) - 1)
            return self.__getitem__(ridx)

        # bbox from mask (if empty -> full image)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            x_min, y_min, x_max, y_max = 0, 0, self.image_size - 1, self.image_size - 1
        else:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(self.image_size - 1, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(self.image_size - 1, y_max + random.randint(0, self.bbox_shift))

        bbox = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)

        # normalize to [0,1], CHW
        img = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)  # 3,H,W
        mask = mask[None, ...].astype(np.float32)                  # 1,H,W

        return torch.from_numpy(img), torch.from_numpy(mask), torch.from_numpy(bbox), os.path.basename(img_path)


class MedSAM(nn.Module):
    def __init__(self, image_encoder, mask_decoder, prompt_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        # freeze prompt encoder
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

    def forward(self, image, box_np):
        image_embedding = self.image_encoder(image)

        with torch.no_grad():
            box_torch = torch.as_tensor(box_np, dtype=torch.float32, device=image.device)
            if box_torch.ndim == 2:
                box_torch = box_torch[:, None, :]  # (B,1,4)
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None, boxes=box_torch, masks=None
            )

        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        pred = F.interpolate(low_res_masks, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return pred  # logits


def dice_iou_from_logits(logits, targets, thresh=0.5, eps=1e-6):
    """
    logits:  (B,1,H,W) raw outputs
    targets: (B,1,H,W) float {0,1}
    returns mean dice, mean iou (python floats)
    """
    probs = torch.sigmoid(logits)
    preds = (probs > thresh).float()
    targets = targets.float()

    preds_f = preds.view(preds.size(0), -1)
    targets_f = targets.view(targets.size(0), -1)

    inter = (preds_f * targets_f).sum(dim=1)
    pred_sum = preds_f.sum(dim=1)
    targ_sum = targets_f.sum(dim=1)

    dice = (2.0 * inter + eps) / (pred_sum + targ_sum + eps)
    union = pred_sum + targ_sum - inter
    iou = (inter + eps) / (union + eps)

    return dice.mean().item(), iou.mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="Breast_AD")
    parser.add_argument("--model_type", type=str, default="vit_b")
    parser.add_argument("--checkpoint", type=str, default="work_dir/MedSAM/sam_vit_b_01ec64.pth")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--skip_empty", action="store_true")
    parser.add_argument("--out_dir", type=str, default="work_dir/medsam_brain")
    parser.add_argument("--val_thresh", type=float, default=0.5, help="sigmoid threshold for dice/iou on val")
    args = parser.parse_args()

    device = torch.device(args.device)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = os.path.join(args.out_dir, run_id)
    os.makedirs(save_dir, exist_ok=True)

    train_pairs = list_pairs(os.path.join(args.data_root, "train"))
    val_pairs = list_pairs(os.path.join(args.data_root, "valid"))
    print("train pairs:", len(train_pairs))
    print("valid pairs:", len(val_pairs))

    if len(train_pairs) == 0 or len(val_pairs) == 0:
        raise RuntimeError("Pairs = 0. Check folder names (img/anomaly_mask) and filename matching (same stem).")

    train_ds = BreastSegDataset(train_pairs, skip_empty=args.skip_empty)
    val_ds = BreastSegDataset(val_pairs, skip_empty=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    model = MedSAM(sam.image_encoder, sam.mask_decoder, sam.prompt_encoder).to(device)

    # train only image_encoder + mask_decoder
    params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    # Dice loss (sigmoid inside)
    dice_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")

    best_val_dice = -1.0  # maximize
    best_val_iou = -1.0

    for epoch in range(args.epochs):
        model.train()
        tr_loss = 0.0

        for img, msk, box, _ in tqdm(train_loader, desc=f"Epoch {epoch}"):
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            box_np = box.cpu().numpy()

            pred = model(img, box_np)  # logits
            loss = dice_loss(pred, msk)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item()

        tr_loss /= max(1, len(train_loader))

        # validation: compute loss + dice/iou scores
        model.eval()
        va_loss = 0.0
        va_dice = 0.0
        va_iou = 0.0
        n_val = 0

        with torch.no_grad():
            for img, msk, box, _ in val_loader:
                img = img.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True)
                box_np = box.cpu().numpy()

                pred = model(img, box_np)  # logits
                loss = dice_loss(pred, msk)
                va_loss += loss.item()

                d, j = dice_iou_from_logits(pred, msk, thresh=args.val_thresh)
                va_dice += d
                va_iou += j
                n_val += 1

        va_loss /= max(1, n_val)
        va_dice /= max(1, n_val)
        va_iou  /= max(1, n_val)

        print(
            f"[{epoch}] train_dice_loss={tr_loss:.4f}  "
            f"val_loss={va_loss:.4f}  val_dice={va_dice:.4f}  val_iou={va_iou:.4f}"
        )

        # save latest
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
             "val_dice": va_dice, "val_iou": va_iou, "val_loss": va_loss},
            os.path.join(save_dir, "latest.pth"),
        )

        # save best by val_dice (maximize)
        if va_dice > best_val_dice:
            best_val_dice = va_dice
            best_val_iou = va_iou
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                 "val_dice": va_dice, "val_iou": va_iou, "val_loss": va_loss},
                os.path.join(save_dir, "best.pth"),
            )
            print(f"  -> saved best (val_dice={best_val_dice:.4f}, val_iou={best_val_iou:.4f})")


if __name__ == "__main__":
    torch.manual_seed(2023)
    torch.cuda.empty_cache()
    main()
