import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from medmnist import OrganCMNIST, INFO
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


def build_loaders(batch_size=8, root="./data/medmnist"):
    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([.5, .5, .5], [.5, .5, .5]),
    ])

    train_ds = OrganCMNIST(split="train", download=True, root=root, transform=tfm)
    val_ds   = OrganCMNIST(split="val",   download=True, root=root, transform=tfm)
    test_ds  = OrganCMNIST(split="test",  download=True, root=root, transform=tfm)

    num_workers = 0

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False)

    print(f"Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)} | workers={num_workers}")
    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    for imgs, labels in loader:
        imgs = imgs.to(device).contiguous().clone()
        labels = labels.squeeze().long().to(device).contiguous()

        logits = model(imgs)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.numel()
    return correct / max(1, total)


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    running = 0.0
    pbar = tqdm(loader, file=sys.stdout)
    for imgs, labels in pbar:
        imgs = imgs.to(device).contiguous().clone()
        labels = labels.squeeze().long().to(device).contiguous()

        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running += loss.item()
        pbar.set_description(f"train loss: {loss.item():.4f}")
    return running / max(1, len(loader))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--root", type=str, default="./data/medmnist")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=5e-2)
    args = parser.parse_args()

    device = get_device()

    info = INFO['organcmnist']
    cla_dict = {int(k): v for k, v in info['label'].items()}
    num_classes = len(cla_dict)
    with open('class_indices_organcmnist.json', 'w') as f:
        json.dump(cla_dict, f, indent=2, ensure_ascii=False)

    train_loader, val_loader, test_loader, *_ = build_loaders(batch_size=args.batch_size, root=args.root)

    model = MedMamba(depths=[2, 2, 4, 2], dims=[96, 192, 384, 768], num_classes=num_classes)
    model = model.to(device)

    for p in model.parameters():
        if not p.is_contiguous():
            p.data = p.data.contiguous()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda t: t.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.wd)

    best = 0.0
    save_path = "medmamba_organc_best.pth"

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
