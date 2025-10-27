import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from MedMamba import VSSM as MedMamba


def get_device():
    if torch.backends.mps.is_available():
        print("using mps device.")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("using cuda device.")
        return torch.device("cuda")
    print("using cpu device.")
    return torch.device("cpu")

def build_transforms(img_size=224):
    # 确保是 RGB（有些 PNG 为单通道），不强行灰度化
    return transforms.Compose([
        transforms.Lambda(lambda im: im.convert("RGB")),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([.5, .5, .5], [.5, .5, .5]),
    ])

def stratified_split_indices(dataset, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    # 取标签
    targets = [y for _, y in dataset.samples] if hasattr(dataset, "samples") else list(dataset.targets)
    idxs = list(range(len(targets)))
    targets = torch.tensor(targets)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(idxs, targets))

    temp_targets = targets[temp_idx]
    test_size = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    val_idx, test_idx = next(sss2.split(temp_idx, temp_targets))

    val_idx = [temp_idx[i] for i in val_idx]
    test_idx = [temp_idx[i] for i in test_idx]
    return train_idx, val_idx, test_idx

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot, correct = 0, 0
    for imgs, labels in loader:
        imgs = imgs.to(device).contiguous().clone()
        labels = labels.long().to(device).contiguous()
        logits = model(imgs)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        tot += labels.numel()
    return correct / max(1, tot)

def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    running = 0.0
    pbar = tqdm(loader, file=sys.stdout)
    for imgs, labels in pbar:
        imgs = imgs.to(device).contiguous().clone()
        labels = labels.long().to(device).contiguous()

        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running += loss.item()
        pbar.set_description(f"train loss: {loss.item():.4f}")
    return running / max(1, len(loader))

def maybe_freeze_patchembed_on_mps(model, freeze=True):
    if freeze:
        pe = getattr(model, "patch_embed", None)
        if pe is not None and hasattr(pe, "proj"):
            for p in pe.proj.parameters():
                p.requires_grad_(False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data/cpn_xray",
                        help="Folder with subfolders COVID, NORMAL, PNEUMONIA")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=5e-2)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--freeze_patch_on_mps", action="store_true",
                        help="On MPS, freeze PatchEmbed conv to avoid conv backward stride/view issue")
    args = parser.parse_args()

    device = get_device()
    tfm = build_transforms(args.img_size)

    if not Path(args.data_root).exists():
        raise FileNotFoundError(
            f"{args.data_root} 不存在，请把从 Mendeley 下载的数据解压到该目录，"
            "目录应包含 COVID/ NORMAL/ PNEUMONIA 三个子文件夹。"
        )
    full_ds = datasets.ImageFolder(args.data_root, transform=tfm)
    classes = full_ds.classes
    num_classes = len(classes)

    with open("class_indices_cpn.json", "w") as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, indent=2, ensure_ascii=False)

    train_idx, val_idx, test_idx = stratified_split_indices(
        full_ds, args.train_ratio, args.val_ratio, args.test_ratio, seed=args.split_seed
    )
    train_ds = Subset(full_ds, train_idx)
    val_ds   = Subset(full_ds, val_idx)
    test_ds  = Subset(full_ds, test_idx)

    print(f"Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)} | workers={args.workers}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=False)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=False)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=False)

    model = MedMamba(depths=[2,2,4,2], dims=[96,192,384,768], num_classes=num_classes).to(device)
    if device.type == "mps" and args.freeze_patch_on_mps:
        maybe_freeze_patchembed_on_mps(model, freeze=True)
        print("[Info] PatchEmbed frozen on MPS.")

    for p in model.parameters():
        if not p.is_contiguous():
            p.data = p.data.contiguous()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda t: t.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.wd)

    best = 0.0
    save_path = "medmamba_cpn_best.pth"

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
        val_acc = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch}/{args.epochs}] train_loss={tr_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), save_path)

    test_acc = evaluate(model, test_loader, device)
    print(f"Best Val Acc: {best:.4f} | Test Acc: {test_acc:.4f}")

if __name__ == "__main__":
    main()
