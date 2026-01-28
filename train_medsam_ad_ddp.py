# train_medsam_breast_ddp.py
import os, glob, random, argparse
import numpy as np
import cv2
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

import monai
from segment_anything import sam_model_registry


# -------------------------
# DDP helpers
# -------------------------
def ddp_setup():
    """
    torchrun sets:
      - RANK
      - WORLD_SIZE
      - LOCAL_RANK
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl", init_method="env://")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, local_rank, dist.get_rank(), dist.get_world_size()
    else:
        return False, 0, 0, 1


def is_main_process(rank: int) -> bool:
    return rank == 0


def seed_everything(seed: int, rank: int = 0):
    # make each rank different but deterministic
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def reduce_sum(t: torch.Tensor):
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


# -------------------------
# Data utilities
# -------------------------
def list_pairs(root_dir):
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
        img = read_image_rgb(img_path)
        mask = read_mask(mask_path)

        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        if self.skip_empty and mask.sum() == 0:
            ridx = random.randint(0, len(self.pairs) - 1)
            return self.__getitem__(ridx)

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

        img = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)   # 3,H,W
        mask = mask[None, ...].astype(np.float32)                   # 1,H,W

        return (
            torch.from_numpy(img),
            torch.from_numpy(mask),
            torch.from_numpy(bbox),  # (4,)
            os.path.basename(img_path)
        )


# -------------------------
# Model
# -------------------------
class MedSAM(nn.Module):
    def __init__(self, image_encoder, mask_decoder, prompt_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

    def forward(self, image, boxes):
        """
        image: (B,3,H,W) float
        boxes: (B,4) float tensor on same device
        """
        image_embedding = self.image_encoder(image)

        with torch.no_grad():
            box_torch = boxes.to(dtype=torch.float32, device=image.device)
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


def dice_iou_from_logits_t(logits, targets, thresh=0.5, eps=1e-6):
    """
    Returns:
      dice_mean (tensor scalar on device)
      iou_mean  (tensor scalar on device)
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

    return dice.mean(), iou.mean()


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="Breast_AD")
    parser.add_argument("--model_type", type=str, default="vit_b")
    parser.add_argument("--checkpoint", type=str, default="work_dir/MedSAM/sam_vit_b_01ec64.pth")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)  # per-GPU batch size in DDP
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--skip_empty", action="store_true")
    parser.add_argument("--out_dir", type=str, default="work_dir/medsam_breast_ddp")
    parser.add_argument("--val_thresh", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()

    ddp_on, local_rank, rank, world_size = ddp_setup()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    seed_everything(args.seed, rank)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = os.path.join(args.out_dir, run_id)
    if is_main_process(rank):
        os.makedirs(save_dir, exist_ok=True)

    # load pairs
    train_pairs = list_pairs(os.path.join(args.data_root, "train"))
    val_pairs = list_pairs(os.path.join(args.data_root, "valid"))
    if len(train_pairs) == 0 or len(val_pairs) == 0:
        raise RuntimeError("Pairs = 0. Check folder names (img/anomaly_mask) and filename matching (same stem).")

    if is_main_process(rank):
        print("train pairs:", len(train_pairs))
        print("valid pairs:", len(val_pairs))
        print(f"DDP: {ddp_on} | world_size={world_size} | rank={rank} | local_rank={local_rank}")
        print(f"Per-GPU batch_size={args.batch_size} | Effective batch_size={args.batch_size * world_size}")

    train_ds = BreastSegDataset(train_pairs, skip_empty=args.skip_empty)
    val_ds = BreastSegDataset(val_pairs, skip_empty=False)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp_on else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if ddp_on else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # build SAM -> MedSAM
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    model = MedSAM(sam.image_encoder, sam.mask_decoder, sam.prompt_encoder).to(device)

    # DDP wrap
    if ddp_on:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    # optimizer: train only image_encoder + mask_decoder
    if ddp_on:
        params = list(model.module.image_encoder.parameters()) + list(model.module.mask_decoder.parameters())
    else:
        params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    dice_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")

    best_val_dice = -1.0

    for epoch in range(args.epochs):
        if ddp_on:
            train_sampler.set_epoch(epoch)

        # ----------------- train -----------------
        model.train()
        tr_loss_sum = torch.zeros(1, device=device)
        tr_n = torch.zeros(1, device=device)

        pbar = train_loader
        if is_main_process(rank):
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

        for img, msk, box, _ in pbar:
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            box = box.to(device, non_blocking=True)  # (B,4)

            pred = model(img, box)  # logits
            loss = dice_loss(pred, msk)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            tr_loss_sum += loss.detach()
            tr_n += 1

        # reduce train loss across ranks
        if ddp_on:
            reduce_sum(tr_loss_sum)
            reduce_sum(tr_n)

        tr_loss = (tr_loss_sum / torch.clamp(tr_n, min=1)).item()

        # ----------------- val -----------------
        model.eval()
        va_loss_sum = torch.zeros(1, device=device)
        va_dice_sum = torch.zeros(1, device=device)
        va_iou_sum  = torch.zeros(1, device=device)
        va_n        = torch.zeros(1, device=device)

        with torch.no_grad():
            for img, msk, box, _ in val_loader:
                img = img.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True)
                box = box.to(device, non_blocking=True)

                pred = model(img, box)
                loss = dice_loss(pred, msk)

                d, j = dice_iou_from_logits_t(pred, msk, thresh=args.val_thresh)

                va_loss_sum += loss
                va_dice_sum += d
                va_iou_sum  += j
                va_n        += 1

        if ddp_on:
            reduce_sum(va_loss_sum)
            reduce_sum(va_dice_sum)
            reduce_sum(va_iou_sum)
            reduce_sum(va_n)

        va_loss = (va_loss_sum / torch.clamp(va_n, min=1)).item()
        va_dice = (va_dice_sum / torch.clamp(va_n, min=1)).item()
        va_iou  = (va_iou_sum  / torch.clamp(va_n, min=1)).item()

        # ----------------- logging + saving (rank0 only) -----------------
        if is_main_process(rank):
            print(
                f"[{epoch}] train_dice_loss={tr_loss:.4f}  "
                f"val_loss={va_loss:.4f}  val_dice={va_dice:.4f}  val_iou={va_iou:.4f}"
            )

            # save latest
            state_dict = model.module.state_dict() if ddp_on else model.state_dict()
            torch.save(
                {
                    "model": state_dict,
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_dice": va_dice,
                    "val_iou": va_iou,
                    "val_loss": va_loss,
                    "world_size": world_size,
                },
                os.path.join(save_dir, "latest.pth"),
            )

            if va_dice > best_val_dice:
                best_val_dice = va_dice
                torch.save(
                    {
                        "model": state_dict,
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "val_dice": va_dice,
                        "val_iou": va_iou,
                        "val_loss": va_loss,
                        "world_size": world_size,
                    },
                    os.path.join(save_dir, "best.pth"),
                )
                print(f"  -> saved best (val_dice={best_val_dice:.4f})")

        if ddp_on:
            dist.barrier()

    if ddp_on:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
