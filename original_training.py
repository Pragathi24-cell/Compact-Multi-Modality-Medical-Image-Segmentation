# ============================================================
# MRI / LIVER SEGMENTATION (DIAGRAM-MATCHED, SECTIONWISE)
# + Input size: 224
# + Encoder: 3 dual-branch blocks (Conv + AtrousConv) -> Concat -> MaxPool
# + FPM (input = Encoder-3 output AFTER MaxPool): GAP branch + GMP branch + 1x1 Conv branch
# + After FPM: SD(p=0.2) -> BN -> PReLU -> Conv3x3(256) -> BN -> PReLU -> ⊕ (Encoder-3 pooled output)
# + Decoder: Upsample + ⊕ skip (Encoder-2 pooled) -> Conv3x3(128)->BN->PReLU
#            Upsample + ⊕ skip (Encoder-1 pooled) -> Conv3x3(64) ->BN->PReLU
#            Upsample -> Conv3x3(64)->BN->PReLU
# + Heads: main + 2 auxiliary (deep supervision)
# + Losses: BCEWithLogits + Dice + Boundary + Aux
# + MAB (epsilon-greedy) to adapt loss weights each epoch
# + Metrics: Dice, IoU, Acc, Precision, Recall, F1 (VAL + TEST)
# + Best model saving (by VAL IoU)
# ============================================================

import os
import cv2
import random
import numpy as np
from glob import glob
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset


# ============================================================
# 1) Reproducibility
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 2) Simple MRI-safe augmentations (image + mask together)
# ============================================================
def augment_pair(img01: np.ndarray, mask01: np.ndarray):
    if random.random() < 0.5:
        img01 = np.fliplr(img01).copy()
        mask01 = np.fliplr(mask01).copy()

    if random.random() < 0.5:
        img01 = np.flipud(img01).copy()
        mask01 = np.flipud(mask01).copy()

    if random.random() < 0.35:
        angle = random.uniform(-10, 10)
        h, w = img01.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img01 = cv2.warpAffine(img01, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask01 = cv2.warpAffine(mask01, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)

    if random.random() < 0.35:
        alpha = random.uniform(0.9, 1.1)
        beta = random.uniform(-0.05, 0.05)
        img01 = np.clip(alpha * img01 + beta, 0.0, 1.0)

    return img01, mask01


# ============================================================
# 3) Largest Connected Component (remove tiny islands)
# ============================================================
def keep_largest_component(bin_mask01: np.ndarray) -> np.ndarray:
    m = (bin_mask01.astype(np.uint8) * 255)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num_labels <= 1:
        return bin_mask01.astype(np.uint8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)


# ============================================================
# 4) Dataset
# ============================================================
class SegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, img_size=224, augment=False):
        self.image_paths = sorted(glob(os.path.join(image_dir, "*")))
        self.mask_paths = sorted(glob(os.path.join(mask_dir, "*")))
        self.img_size = img_size
        self.augment = augment

        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in: {image_dir}")
        if len(self.mask_paths) == 0:
            raise FileNotFoundError(f"No masks found in: {mask_dir}")
        assert len(self.image_paths) == len(self.mask_paths), "Image/Mask count mismatch"

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"Bad read at idx={idx}")

        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img01 = img.astype(np.float32) / 255.0
        mask01 = (mask > 127).astype(np.float32)

        if self.augment:
            img01, mask01 = augment_pair(img01, mask01)

        img01 = np.expand_dims(img01, 0)   # 1xHxW
        mask01 = np.expand_dims(mask01, 0) # 1xHxW
        return torch.tensor(img01, dtype=torch.float32), torch.tensor(mask01, dtype=torch.float32)


# ============================================================
# 5) Split 60/20/20
# ============================================================
def split_indices(n, seed=42):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    t = int(0.6 * n)
    v = int(0.2 * n)
    return idx[:t], idx[t:t + v], idx[t + v:]


# ============================================================
# 6) Model blocks
# ============================================================
class EncoderBlock(nn.Module):
    """
    (Conv kxk -> BN -> PReLU) || (AtrousConv kxk, dilation=d -> BN -> PReLU)
    Concat -> MaxPool(2)
    Return: pooled_out, skip_prepool
    """
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_ch),
            nn.PReLU()
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size,
                      padding=dilation * (kernel_size // 2),
                      dilation=dilation),
            nn.BatchNorm2d(out_ch),
            nn.PReLU()
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x1 = self.b1(x)
        x2 = self.b2(x)
        out = torch.cat([x1, x2], dim=1)   # channels doubled
        skip = out                         # prepool
        out = self.pool(out)               # pooled
        return out, skip


class FPM(nn.Module):
    """
    FPM (input = Encoder-3 pooled output):
      GAP branch: x * GAP(x) + x
      GMP branch: x * GMP(x) + x
      1x1 conv branch: proj = Conv1x1->BN->PReLU, x * proj + x
    Output = concat of 3 branches => 3C channels
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.PReLU()
        )

    def forward(self, x):
        gap = F.adaptive_avg_pool2d(x, 1)
        gmp = F.adaptive_max_pool2d(x, 1)

        gap_out = x * gap + x
        gmp_out = x * gmp + x

        proj = self.conv1x1(x)
        proj_out = x * proj + x

        return torch.cat([gap_out, gmp_out, proj_out], dim=1)  # 3C


class DecoderBlock(nn.Module):
    """
    Decoder stage (diagram style):
      Upsample -> Conv3x3(out_ch)->BN->PReLU
      Skip -> 1x1 projection to out_ch
      Add (⊕)
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.PReLU()
        )
        self.skip_conv = nn.Conv2d(skip_ch, out_ch, kernel_size=1)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv(x)
        skip = self.skip_conv(skip)
        return x + skip


# ============================================================
# 7) Full model (diagram matched)
# ============================================================
class BrainSegNetAux(nn.Module):
    def __init__(self, spatial_dropout_p=0.2):
        super().__init__()

        # -------------------------
        # Encoder (3 blocks)
        # -------------------------
        self.enc1 = EncoderBlock(1,   32, 3, dilation=2)   # pooled: 64 ch
        self.enc2 = EncoderBlock(64,  64, 5, dilation=4)   # pooled: 128 ch
        self.enc3 = EncoderBlock(128, 128, 7, dilation=8)  # pooled: 256 ch

        # -------------------------
        # FPM on Encoder-3 pooled output (256 -> 768)
        # -------------------------
        self.fpm = FPM(256)

        # -------------------------
        # After FPM (exact order):
        # SD -> BN -> PReLU -> Conv3x3(256) -> BN -> PReLU
        # Then ⊕ with Encoder-3 pooled output
        # -------------------------
        self.sd   = nn.Dropout2d(p=spatial_dropout_p)
        self.bnA  = nn.BatchNorm2d(768)
        self.actA = nn.PReLU()
        self.convA = nn.Conv2d(768, 256, kernel_size=3, padding=1)
        self.bnB  = nn.BatchNorm2d(256)
        self.actB = nn.PReLU()

        # -------------------------
        # Decoder (upsample + skip-add)
        # -------------------------
        self.dec1 = DecoderBlock(in_ch=256, skip_ch=128, out_ch=128)  # 28->56
        self.dec2 = DecoderBlock(in_ch=128, skip_ch=64,  out_ch=64)   # 56->112

        self.final_refine = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.PReLU()
        )

        # -------------------------
        # Heads
        # -------------------------
        self.out_main = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        self.out_aux1 = nn.Conv2d(128, 1, kernel_size=1)  # from dec1
        self.out_aux2 = nn.Conv2d(64,  1, kernel_size=1)  # from dec2

    def forward(self, x):
        # Encoder pooled outputs (used as skips)
        e1, _ = self.enc1(x)      # (B,64,112,112)
        e2, _ = self.enc2(e1)     # (B,128,56,56)
        e3, _ = self.enc3(e2)     # (B,256,28,28)  <-- input to FPM

        # FPM
        f = self.fpm(e3)          # (B,768,28,28)

        # After FPM: SD -> BN -> PReLU -> Conv256 -> BN -> PReLU
        f = self.sd(f)
        f = self.bnA(f)
        f = self.actA(f)
        f = self.convA(f)         # (B,256,28,28)
        f = self.bnB(f)
        f = self.actB(f)

        # ⊕ Add with Encoder-3 pooled output
        f = f + e3                # (B,256,28,28)

        # Decoder
        d1 = self.dec1(f, e2)     # (B,128,56,56)
        d2 = self.dec2(d1, e1)    # (B,64,112,112)

        # Upsample to input size 224 and refine
        d2_up = F.interpolate(d2, size=x.shape[-2:], mode="bilinear", align_corners=False)  # (B,64,224,224)
        d3 = self.final_refine(d2_up)  # (B,64,224,224)

        # Outputs
        main_logits = self.out_main(d3)   # (B,1,224,224)
        aux1_logits = self.out_aux1(d1)   # (B,1,56,56)
        aux2_logits = self.out_aux2(d2)   # (B,1,112,112)

        aux1_logits = F.interpolate(aux1_logits, size=main_logits.shape[-2:], mode="bilinear", align_corners=False)
        aux2_logits = F.interpolate(aux2_logits, size=main_logits.shape[-2:], mode="bilinear", align_corners=False)

        return main_logits, aux1_logits, aux2_logits


# ============================================================
# 8) Losses: BCE + Dice + Boundary
# ============================================================
def dice_loss_from_logits(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=[1, 2, 3])
    union = probs.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3])
    dice = (2 * inter + eps) / (union + eps)
    return (1 - dice).mean()


def soft_edge_map(probs):
    sobel_x = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=torch.float32, device=probs.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1],
                            [0, 0, 0],
                            [1, 2, 1]], dtype=torch.float32, device=probs.device).view(1, 1, 3, 3)
    gx = F.conv2d(probs, sobel_x, padding=1)
    gy = F.conv2d(probs, sobel_y, padding=1)
    edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return edge


def soft_boundary_loss_from_logits(logits, target):
    probs = torch.sigmoid(logits)
    ep = soft_edge_map(probs)
    et = soft_edge_map(target)

    ep = ep / (ep.amax(dim=[2, 3], keepdim=True) + 1e-6)
    et = et / (et.amax(dim=[2, 3], keepdim=True) + 1e-6)

    return F.l1_loss(ep, et)


# ============================================================
# 9) Metrics
# ============================================================
@torch.no_grad()
def metrics_from_pred(pred, target, eps=1e-6):
    tp = (pred * target).sum(dim=[1, 2, 3])
    tn = ((1 - pred) * (1 - target)).sum(dim=[1, 2, 3])
    fp = (pred * (1 - target)).sum(dim=[1, 2, 3])
    fn = ((1 - pred) * target).sum(dim=[1, 2, 3])

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    acc = (tp + tn + eps) / (tp + tn + fp + fn + eps)
    prec = (tp + eps) / (tp + fp + eps)
    rec = (tp + eps) / (tp + fn + eps)
    f1 = (2 * prec * rec + eps) / (prec + rec + eps)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "acc": acc.mean().item(),
        "precision": prec.mean().item(),
        "recall": rec.mean().item(),
        "f1": f1.mean().item(),
    }


@torch.no_grad()
def evaluate(model, loader, device, thr=0.5, use_lcc=True) -> Dict[str, float]:
    model.eval()
    agg = {"dice": 0, "iou": 0, "acc": 0, "precision": 0, "recall": 0, "f1": 0}
    n = 0

    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        main_logits, _, _ = model(img)
        probs = torch.sigmoid(main_logits)
        pred = (probs >= thr).float()

        if use_lcc:
            pred_np = pred.detach().cpu().numpy().astype(np.uint8)
            for b in range(pred_np.shape[0]):
                pred_np[b, 0] = keep_largest_component(pred_np[b, 0])
            pred = torch.from_numpy(pred_np).to(device).float()

        m = metrics_from_pred(pred, mask)
        for k in agg:
            agg[k] += m[k]
        n += 1

    for k in agg:
        agg[k] /= max(n, 1)
    return agg


@torch.no_grad()
def find_best_threshold_by_iou(model, loader, device, thr_min=0.30, thr_max=0.70, step=0.01):
    best_thr = 0.5
    best_iou = -1.0
    best_dice = -1.0
    thr = thr_min
    while thr <= thr_max + 1e-9:
        m = evaluate(model, loader, device, thr=float(thr), use_lcc=True)
        if m["iou"] > best_iou:
            best_iou = m["iou"]
            best_dice = m["dice"]
            best_thr = float(thr)
        thr += step
    return best_thr, best_iou, best_dice


# ============================================================
# 10) Model summary
# ============================================================
def print_model_summary(model: nn.Module, input_size=(1, 1, 224, 224), device="cpu"):
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n=== MODEL SUMMARY ===")
    print(model.__class__.__name__)
    print(f"Total parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("Input size          :", input_size)

    with torch.no_grad():
        x = torch.zeros(*input_size, device=device)
        y_main, y_a1, y_a2 = model(x)
        print("Output(main) shape  :", tuple(y_main.shape))
        print("Output(aux1) shape  :", tuple(y_a1.shape))
        print("Output(aux2) shape  :", tuple(y_a2.shape))
    print("=====================\n")


# ============================================================
# 11) MAB (epsilon-greedy) for choosing loss weights
# ============================================================
class EpsilonGreedyBandit:
    def __init__(self, n_arms: int, epsilon: float = 0.25):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms, dtype=np.int32)
        self.values = np.zeros(n_arms, dtype=np.float32)

    def select_arm(self) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.n_arms - 1)
        return int(np.argmax(self.values))

    def update(self, chosen_arm: int, reward: float):
        self.counts[chosen_arm] += 1
        n = self.counts[chosen_arm]
        value = self.values[chosen_arm]
        self.values[chosen_arm] = value + (reward - value) / max(1, n)


# ============================================================
# 12) Train one epoch
# ============================================================
def train_one_epoch(
    model, loader, optimizer, device,
    bce_logits,
    w_bce: float, w_dice: float, w_bd: float, w_aux: float
) -> float:
    model.train()
    total = 0.0

    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        optimizer.zero_grad()

        main_logits, aux1_logits, aux2_logits = model(img)

        loss_bce = bce_logits(main_logits, mask)
        loss_dice = dice_loss_from_logits(main_logits, mask)
        loss_bd = soft_boundary_loss_from_logits(main_logits, mask)

        aux_bce = 0.5 * bce_logits(aux1_logits, mask) + 0.5 * bce_logits(aux2_logits, mask)
        aux_dice = 0.5 * dice_loss_from_logits(aux1_logits, mask) + 0.5 * dice_loss_from_logits(aux2_logits, mask)
        loss_aux = aux_bce + aux_dice

        loss = (w_bce * loss_bce) + (w_dice * loss_dice) + (w_bd * loss_bd) + (w_aux * loss_aux)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total += loss.item()

    return total / len(loader)


# ============================================================
# 13) Main
# ============================================================
def main():
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    IMAGE_DIR = r"C:\Users\deept\OneDrive\Documents\liver100\img"
    MASK_DIR  = r"C:\Users\deept\OneDrive\Documents\liver100\mask"

    IMG_SIZE = 224   # ✅ fixed as requested
    BATCH = 4
    EPOCHS = 100
    LR = 2e-4

    base_ds = SegDataset(IMAGE_DIR, MASK_DIR, img_size=IMG_SIZE, augment=False)
    tr_idx, va_idx, te_idx = split_indices(len(base_ds), seed=42)
    print(f"Total samples: {len(base_ds)} | Train/Val/Test: {len(tr_idx)} / {len(va_idx)} / {len(te_idx)}")

    train_ds = SegDataset(IMAGE_DIR, MASK_DIR, img_size=IMG_SIZE, augment=True)
    val_ds   = SegDataset(IMAGE_DIR, MASK_DIR, img_size=IMG_SIZE, augment=False)
    test_ds  = SegDataset(IMAGE_DIR, MASK_DIR, img_size=IMG_SIZE, augment=False)

    train_loader = DataLoader(Subset(train_ds, tr_idx), batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader   = DataLoader(Subset(val_ds, va_idx), batch_size=BATCH, shuffle=False, num_workers=0)
    test_loader  = DataLoader(Subset(test_ds, te_idx), batch_size=BATCH, shuffle=False, num_workers=0)

    model = BrainSegNetAux(spatial_dropout_p=0.2).to(device)
    print_model_summary(model, input_size=(1, 1, IMG_SIZE, IMG_SIZE), device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    pos, neg = 0.0, 0.0
    for i in tr_idx:
        _, m = base_ds[i]
        pos += m.sum().item()
        neg += m.numel() - m.sum().item()
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    print("pos_weight:", float(pos_weight.item()))
    bce_logits = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)

    arms = [
        (0.35, 0.45, 0.10, 0.10),
        (0.30, 0.40, 0.20, 0.10),
        (0.25, 0.50, 0.15, 0.10),
        (0.40, 0.35, 0.15, 0.10),
        (0.25, 0.45, 0.10, 0.20),
    ]
    bandit = EpsilonGreedyBandit(n_arms=len(arms), epsilon=0.25)

    best_val_iou = -1.0
    best_model_path = "best_model_mab_aux_fpm_dropoutNEW.pth"
    prev_val_iou = 0.0

    for epoch in range(1, EPOCHS + 1):
        arm_idx = bandit.select_arm()
        w_bce, w_dice, w_bd, w_aux = arms[arm_idx]

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, bce_logits,
            w_bce=w_bce, w_dice=w_dice, w_bd=w_bd, w_aux=w_aux
        )

        val_m = evaluate(model, val_loader, device, thr=0.5, use_lcc=True)
        val_iou = val_m["iou"]

        reward = val_iou - prev_val_iou
        bandit.update(arm_idx, reward)
        prev_val_iou = val_iou

        scheduler.step(val_iou)

        print(
            f"Epoch {epoch:03d} | Loss {train_loss:.4f} | "
            f"ARM {arm_idx} Weights(BCE={w_bce:.2f},Dice={w_dice:.2f},BD={w_bd:.2f},Aux={w_aux:.2f}) | "
            f"VAL Dice {val_m['dice']:.4f} | IoU {val_m['iou']:.4f} | Acc {val_m['acc']:.4f} | "
            f"Prec {val_m['precision']:.4f} | Rec {val_m['recall']:.4f} | F1 {val_m['f1']:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_model_path)
            torch.save(model, "best_full_modelliverNEW.pth")

    model.load_state_dict(torch.load(best_model_path, map_location=device))

    best_thr, best_val_iou2, best_val_dice2 = find_best_threshold_by_iou(
        model, val_loader, device, thr_min=0.30, thr_max=0.70, step=0.01
    )
    print(f"\nBest threshold on VAL (by IoU): {best_thr:.2f} | Val IoU {best_val_iou2:.4f} | Val Dice {best_val_dice2:.4f}")

    test_m = evaluate(model, test_loader, device, thr=best_thr, use_lcc=True)
    print("\n=== FINAL TEST METRICS (best model + best threshold + LCC) ===")
    print(
        f"Thr {best_thr:.2f} | Dice {test_m['dice']:.4f} | IoU {test_m['iou']:.4f} | "
        f"Acc {test_m['acc']:.4f} | Prec {test_m['precision']:.4f} | Rec {test_m['recall']:.4f} | F1 {test_m['f1']:.4f}"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()