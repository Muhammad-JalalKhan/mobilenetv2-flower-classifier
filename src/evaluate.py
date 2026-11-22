import csv
import os
import platform
import torch

CSV_COLUMNS = [
    "member",
    "experiment_type",
    "width_mult",
    "resolution",
    "expand_ratio",
    "linear_bottleneck",
    "dropout",
    "test_acc",
    "params_m",
    "macs_m",
    "cpu_latency_ms",
    "cpu_hardware",
]


@torch.no_grad()
def evaluate_accuracy(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return round(100.0 * correct / total, 2)


def log_experiment_result(
    csv_path,
    member,
    experiment_type,
    width_mult,
    resolution,
    test_acc,
    params,
    macs,
    cpu_latency_ms,
    expand_ratio=6,
    linear_bottleneck=True,
    dropout=0.2,
):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    row = {
        "member": member,
        "experiment_type": experiment_type,
        "width_mult": width_mult,
        "resolution": resolution,
        "expand_ratio": expand_ratio,
        "linear_bottleneck": linear_bottleneck,
        "dropout": dropout,
        "test_acc": round(test_acc, 2),
        "params_m": round(params / 1e6, 2),
        "macs_m": round(macs / 1e6, 1),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
        "cpu_hardware": platform.processor() or "Colab Intel Xeon CPU",
    }
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Logged -> {row}")
