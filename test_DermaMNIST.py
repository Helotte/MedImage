import json
import time
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from medmnist import DermaMNIST, INFO
from MedMamba import VSSM as medmamba

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def make_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Numpy confusion matrix (avoid sklearn's unique_labels path)."""
    idx = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
    cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm

def plot_and_save_confusion_matrix(cm: np.ndarray, class_names, out_path: str):
    fig, ax = plt.subplots(figsize=(15, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    ax.set_title("Confusion Matrix - DermaMNIST")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=10, ha='right')
    ax.set_yticks(ticks, class_names)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')

    thresh = cm.max() * 0.5 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_and_save_multiclass_roc(y_true_onehot: np.ndarray, y_prob: np.ndarray, class_names, out_path: str):
    """One-vs-rest ROC for each class + macro-average curve."""
    num_classes = y_true_onehot.shape[1]
    fig, ax = plt.subplots(figsize=(7, 6))
    per_class_auc = {}
    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, c], y_prob[:, c])
        auc_c = roc_auc_score(y_true_onehot[:, c], y_prob[:, c])
        per_class_auc[class_names[c]] = float(auc_c)
        ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={auc_c:.3f})")

    all_fpr = np.unique(np.concatenate([roc_curve(y_true_onehot[:, c], y_prob[:, c])[0] for c in range(num_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, c], y_prob[:, c])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= num_classes
    ax.plot(all_fpr, mean_tpr, linestyle='--', linewidth=2, label="Macro-avg",)
    ax.plot([0,1], [0,1], linestyle=':', linewidth=1, label="Chance")

    ax.set_title("ROC Curves (One-vs-Rest) - DermaMNIST")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return per_class_auc

def main():
    device = get_device()
    print(f"using {device} device.")

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    test_dataset = DermaMNIST(split='test', download=True, root='./data/medmnist', transform=tfm)
    num_workers = 0
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=False)

    info = INFO['dermamnist']
    label_map = {int(k): v for k, v in info['label'].items()}
    classes = [label_map[i] for i in range(len(label_map))]
    num_classes = len(classes)

    net = medmamba(num_classes=num_classes).to(device)
    weight_path = './medmamba_derma_best.pth'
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
    auc_macro_ovr = float(roc_auc_score(y_true_onehot, y_prob, multi_class="ovr", average="macro"))
    print(f"Test Accuracy (OA): {acc:.3f}")
    print(f"Test AUC (macro-OVR): {auc_macro_ovr:.3f}")

    cm = make_confusion_matrix(y_true, y_pred, num_classes)
    plot_and_save_confusion_matrix(cm, classes, out_path="confusion_matrix_dermamnist.png")

    per_class_auc = plot_and_save_multiclass_roc(y_true_onehot, y_prob, classes, out_path="roc_dermamnist.png")

    metrics = {
        "num_classes": num_classes,
        "classes": classes,
        "accuracy": acc,
        "macro_auc_ovr": auc_macro_ovr,
        "per_class_auc": per_class_auc,
        "confusion_matrix": cm.astype(int).tolist(),
        "weights_path": weight_path,
    }
    with open("test_dermamnist_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print("Saved: confusion_matrix_dermamnist.png, roc_dermamnist.png, test_dermamnist_metrics.json")

if __name__ == '__main__':
    main()
