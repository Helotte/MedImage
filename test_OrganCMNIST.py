import json
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
from medmnist import OrganCMNIST, INFO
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

def make_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """纯 numpy 混淆矩阵，避开 sklearn 的 unique_labels 兼容问题。"""
    idx = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
    cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm

def plot_and_save_confusion_matrix(cm: np.ndarray, class_names, out_path: str):
    fig, ax = plt.subplots(figsize=(15, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.04)

    ax.set_title("Confusion Matrix - OrganCMNIST", fontsize=14, pad=12)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=70, ha='right', fontsize=10)
    ax.set_yticks(ticks, class_names, fontsize=10)
    ax.set_ylabel('True label', fontsize=12)
    ax.set_xlabel('Predicted label', fontsize=12)

    ax.set_xticks(np.arange(-.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(class_names), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.8)
    ax.tick_params(which='minor', bottom=False, left=False)

    vmax = cm.max()
    thresh = vmax * 0.5 if vmax > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j, i, f"{val:d}",
                ha="center", va="center",
                fontsize=11,
                color=("white" if cm[i, j] > thresh else "black"),
            )

    fig.subplots_adjust(bottom=0.22, left=0.12, right=0.98, top=0.92)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_and_save_multiclass_roc(y_true_onehot: np.ndarray, y_prob: np.ndarray, class_names, out_path: str):
    """One-vs-rest ROC（每类一条）+ 宏平均曲线，并保存图片。"""
    num_classes = y_true_onehot.shape[1]
    fig, ax = plt.subplots(figsize=(7, 6))

    per_class_auc = {}
    fprs, tprs = [], []
    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, c], y_prob[:, c])
        auc_c = roc_auc_score(y_true_onehot[:, c], y_prob[:, c])
        per_class_auc[class_names[c]] = float(auc_c)
        fprs.append(fpr); tprs.append(tpr)
        ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={auc_c:.3f})")

    all_fpr = np.unique(np.concatenate(fprs))
    mean_tpr = np.zeros_like(all_fpr)
    for fpr, tpr in zip(fprs, tprs):
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= num_classes
    ax.plot(all_fpr, mean_tpr, linestyle='--', linewidth=2, label="Macro-avg")
    ax.plot([0, 1], [0, 1], linestyle=':', linewidth=1, label="Chance")

    ax.set_title("ROC Curves (One-vs-Rest) - OrganCMNIST")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return per_class_auc

def main():
    device = get_device()

    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([.5, .5, .5], [.5, .5, .5]),
    ])

    test_ds = OrganCMNIST(split='test', download=True, root='./data/medmnist', transform=tfm)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

    info = INFO['organcmnist']
    label_map = {int(k): v for k, v in info['label'].items()}
    classes = [label_map[i] for i in range(len(label_map))]
    num_classes = len(classes)

    net = MedMamba(num_classes=num_classes).to(device)
    weight_path = './medmamba_organc_best.pth'
    state = torch.load(weight_path, map_location=device, weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()

    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device).contiguous().clone()
            labels = labels.squeeze().long().to(device).contiguous()

            outputs = net(images)
            probs = nn.functional.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    y_prob = np.asarray(all_probs, dtype=float)
    y_true_onehot = np.eye(num_classes, dtype=int)[y_true]

    acc = float((y_true == y_pred).mean())
    macro_auc_ovr = float(roc_auc_score(y_true_onehot, y_prob, multi_class="ovr", average="macro"))

    print(f"Test Accuracy (OA): {acc:.3f}")
    print(f"Test AUC (macro-OVR): {macro_auc_ovr:.3f}")

    cm = make_confusion_matrix(y_true, y_pred, num_classes)
    plot_and_save_confusion_matrix(cm, classes, out_path="confusion_matrix_organcmnist.png")
    per_class_auc = plot_and_save_multiclass_roc(y_true_onehot, y_prob, classes, out_path="roc_organcmnist.png")

    metrics = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OrganCMNIST",
        "num_classes": num_classes,
        "classes": classes,
        "accuracy": acc,
        "macro_auc_ovr": macro_auc_ovr,
        "per_class_auc": per_class_auc,
        "confusion_matrix": cm.astype(int).tolist(),
        "weights_path": weight_path,
    }
    with open("test_organcmnist_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("Saved: confusion_matrix_organcmnist.png, roc_organcmnist.png, test_organcmnist_metrics.json")

if __name__ == "__main__":
    main()
