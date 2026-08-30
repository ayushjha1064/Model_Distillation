#!/usr/bin/env python3
"""Reproduce CIFAR-10 PGD-AT + IGDM with the RobustBench LTD teacher.

The default invocation is deliberately limited to the requested five-epoch
sanity run. A full 200-epoch run must be requested explicitly with
``--stop-epoch 200``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# robustbench 1.1.1 imports `autoattack`, while its current dependency is
# installed as `pyautoattack`. Alias it before importing robustbench. This also
# prevents the repository's older bundled autoattack from shadowing it.
try:
    import pyautoattack

    sys.modules["autoattack"] = pyautoattack
except ImportError:
    pass

from robustbench.utils import load_model

from cifar10_models.resnet import resnet18


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "CIFAR-10"
    teacher: str = "Chen2021LTD_WRN34_10"
    teacher_architecture: str = "WideResNet-34-10"
    student: str = "CIFAR ResNet-18"
    method: str = "PGD-AT + IGDM"
    threat_model: str = "Linf"
    batch_size: int = 128
    workers: int = 4
    seed: int = 0
    total_epochs: int = 200
    initial_lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_milestones: Tuple[int, int] = (100, 150)
    lr_gamma: float = 0.1
    epsilon: float = 8.0 / 255.0
    pgd_step_size: float = 2.0 / 255.0
    pgd_train_steps: int = 10
    pgd_validation_steps: int = 20
    igdm_alpha: float = 60.0
    normalization_mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    normalization_std: Tuple[float, float, float] = (0.2471, 0.2435, 0.2616)
    train_augmentation: str = "RandomCrop(32, padding=4) + RandomHorizontalFlip"
    attack_input_space: str = "raw pixels [0,1]"
    kl_reduction: str = "batchmean"


class NormalizeThenModel(nn.Module):
    """Apply fixed CIFAR-10 normalization inside the student model."""

    def __init__(self, model: nn.Module, mean: Iterable[float], std: Iterable[float]):
        super().__init__()
        self.register_buffer("mean", torch.tensor(tuple(mean)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(tuple(std)).view(1, 3, 1, 1))
        self.model = model

    def forward(self, raw_pixels: torch.Tensor) -> torch.Tensor:
        return self.model((raw_pixels - self.mean) / self.std)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/cifar10_pgd_at_igdm_sanity")
    )
    parser.add_argument(
        "--stop-epoch",
        type=int,
        default=5,
        help="Final epoch to run. Defaults to exactly five; use 200 explicitly for full training.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--evaluate-final",
        action="store_true",
        help="Evaluate a resumed checkpoint on full CIFAR-10 with clean, PGD-20, and AutoAttack.",
    )
    parser.add_argument("--autoattack-batch-size", type=int, default=128)
    args = parser.parse_args()
    if not 0 <= args.stop_epoch <= 200:
        parser.error("--stop-epoch must be in [0, 200]")
    if args.evaluate_final and args.resume is None:
        parser.error("--evaluate-final requires --resume")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Match the official repository's deterministic setting.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    data_dir: Path, batch_size: int, workers: int, seed: int
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.ToTensor()
    train_set = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    assert len(train_set) == 50_000 and len(test_set) == 10_000

    generator = torch.Generator().manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_set, shuffle=True, generator=generator, drop_last=False, **common
    )
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)
    teacher_subset_loader = DataLoader(
        Subset(test_set, range(256)), shuffle=False, drop_last=False, **common
    )
    sample, label = train_set[0]
    assert sample.shape == (3, 32, 32) and 0 <= label < 10
    assert 0.0 <= float(sample.min()) <= float(sample.max()) <= 1.0
    print(
        f"[preflight] CIFAR-10 loaded: train={len(train_set)}, test={len(test_set)}, "
        f"sample_shape={tuple(sample.shape)}"
    )
    return train_loader, test_loader, teacher_subset_loader


def make_optimizer(student: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    return torch.optim.SGD(
        student.parameters(),
        lr=config.initial_lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def pgd_linf(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    step_size: float,
    steps: int,
    random_start: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Untargeted PGD maximizing student CE in raw pixel space."""
    was_training = model.training
    model.eval()
    # 8/255 lies between float32 values; the nearest float32 is fractionally
    # above the exact rational. Use the immediately lower representable value
    # so the literal max|delta| <= 8/255 requirement holds without tolerance.
    epsilon_tensor = torch.tensor(epsilon, dtype=x.dtype, device=x.device)
    epsilon_bound = torch.nextafter(epsilon_tensor, torch.zeros_like(epsilon_tensor)).item()
    if random_start:
        delta = torch.empty_like(x).uniform_(-epsilon_bound, epsilon_bound)
        x_adv = (x + delta).clamp(0.0, 1.0).detach()
    else:
        x_adv = x.detach().clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
        x_adv = x_adv.detach() + step_size * grad.sign()
        delta = (x_adv - x).clamp(-epsilon_bound, epsilon_bound)
        x_adv = (x + delta).clamp(0.0, 1.0).detach()

    model.train(was_training)
    # Re-project the returned tensor itself as well as the adversarial image.
    # This avoids a one-ULP display overshoot from the final float32 subtraction.
    delta = (x_adv - x).clamp(-epsilon_bound, epsilon_bound).detach()
    x_adv = (x + delta).clamp(0.0, 1.0).detach()
    return x_adv, delta


def compute_losses(
    student: nn.Module,
    teacher: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epoch: int,
    config: ExperimentConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    x_plus, delta = pgd_linf(
        student,
        x,
        y,
        config.epsilon,
        config.pgd_step_size,
        config.pgd_train_steps,
    )
    # x+delta is already clamped by PGD. Clamp the symmetric point as required
    # so every input to both networks remains in raw pixel space [0,1].
    x_minus = (x - delta).clamp(0.0, 1.0).detach()

    student_plus = student(x_plus)
    student_minus = student(x_minus)
    with torch.no_grad():
        teacher_plus = teacher(x_plus)
        teacher_minus = teacher(x_minus)

    loss_adv = F.cross_entropy(student_plus, y)
    student_diff = student_plus - student_minus
    teacher_diff = teacher_plus - teacher_minus
    loss_igdm = F.kl_div(
        F.log_softmax(student_diff, dim=1),
        F.softmax(teacher_diff, dim=1),
        reduction="batchmean",
    )
    ramp = (float(epoch) / float(config.total_epochs)) * config.igdm_alpha
    total_loss = loss_adv + ramp * loss_igdm
    tensors = {
        "x_plus": x_plus,
        "x_minus": x_minus,
        "delta": delta,
        "student_plus": student_plus,
        "student_minus": student_minus,
        "teacher_plus": teacher_plus,
        "teacher_minus": teacher_minus,
    }
    return total_loss, loss_adv, loss_igdm, tensors


@torch.no_grad()
def clean_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        correct += int((model(x).argmax(1) == y).sum().item())
        total += y.numel()
    return 100.0 * correct / total


def pgd_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
    steps: int,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_adv, _ = pgd_linf(
            model,
            x,
            y,
            config.epsilon,
            config.pgd_step_size,
            steps,
        )
        with torch.no_grad():
            correct += int((model(x_adv).argmax(1) == y).sum().item())
        total += y.numel()
    return 100.0 * correct / total


def tensor_state_to_cpu(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def assert_same_state(module: nn.Module, expected: Dict[str, torch.Tensor], label: str) -> None:
    actual = module.state_dict()
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        if not torch.equal(value.detach().cpu(), expected[name]):
            raise AssertionError(f"{label} changed unexpectedly at {name}")


def preflight_checks(
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    teacher_subset_loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
) -> torch.optim.Optimizer:
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    print("[preflight] teacher parameters: requires_grad=False (all), mode=eval")

    teacher_acc = clean_accuracy(teacher, teacher_subset_loader, device)
    # RobustBench reports 85.21% full-test clean accuracy for this checkpoint.
    if not 70.0 <= teacher_acc <= 100.0:
        raise AssertionError(f"implausible teacher clean accuracy: {teacher_acc:.2f}%")
    print(f"[preflight] teacher clean accuracy on 256 test examples: {teacher_acc:.2f}%")

    student_initial = tensor_state_to_cpu(student)
    teacher_parameters = {
        name: value.detach().cpu().clone() for name, value in teacher.named_parameters()
    }
    x, y = next(iter(train_loader))
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    student.train()
    optimizer.zero_grad(set_to_none=True)
    total, loss_adv, loss_igdm, tensors = compute_losses(
        student, teacher, x, y, epoch=1, config=config
    )

    expected_shape = (x.shape[0], 10)
    for name in ("student_plus", "student_minus", "teacher_plus", "teacher_minus"):
        shape = tuple(tensors[name].shape)
        print(f"[preflight] {name} shape: {shape}")
        assert shape == expected_shape
    assert float(tensors["delta"].abs().max()) <= config.epsilon + 1e-7
    assert 0.0 <= float(tensors["x_plus"].min())
    assert float(tensors["x_plus"].max()) <= 1.0
    assert 0.0 <= float(tensors["x_minus"].min())
    assert float(tensors["x_minus"].max()) <= 1.0
    assert all(torch.isfinite(loss) for loss in (total, loss_adv, loss_igdm))
    print(
        f"[preflight] PGD max|delta|={float(tensors['delta'].abs().max()):.8f} "
        f"<= {config.epsilon:.8f}; x+delta/x-delta are in [0,1]"
    )
    print(
        f"[preflight] finite losses: total={total.item():.6f}, "
        f"adv_ce={loss_adv.item():.6f}, igdm={loss_igdm.item():.6f}"
    )

    total.backward()
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    assert trainable and all(parameter.grad is not None for parameter in trainable)
    assert all(torch.isfinite(parameter.grad).all() for parameter in trainable)
    assert any(torch.count_nonzero(parameter.grad).item() > 0 for parameter in trainable)
    optimizer.step()
    changed = any(
        not torch.equal(value.detach().cpu(), student_initial[name])
        for name, value in student.state_dict().items()
        if name in dict(student.named_parameters())
    )
    assert changed
    for name, parameter in teacher.named_parameters():
        if not torch.equal(parameter.detach().cpu(), teacher_parameters[name]):
            raise AssertionError(f"teacher parameter changed during student step: {name}")
    print("[preflight] student gradients are finite and an optimizer step changes parameters")
    print("[preflight] teacher parameters do not change during the student optimizer step")

    # The verification step is intentionally reversible: restore the complete
    # freshly initialized student (including BN buffers) and a clean optimizer.
    student.load_state_dict(student_initial)
    optimizer = make_optimizer(student, config)
    assert_same_state(student, student_initial, "student after preflight restore")
    teacher.eval()
    return optimizer


def learning_rate_for_epoch(epoch: int, config: ExperimentConfig) -> float:
    # The official code decays after completing epochs 100 and 150.
    completed_milestones = sum(epoch > milestone for milestone in config.lr_milestones)
    return config.initial_lr * (config.lr_gamma**completed_milestones)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_checkpoint(
    path: Path,
    student: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_clean: float,
    config: ExperimentConfig,
    log_rows: list,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "student_state_dict": student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_clean_accuracy": best_clean,
            "config": asdict(config),
            "log": log_rows,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            },
        },
        path,
    )


def write_logs(rows: list, output_dir: Path) -> None:
    (output_dir / "training_log.json").write_text(json.dumps(rows, indent=2) + "\n")
    if rows:
        with (output_dir / "training_log.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0].keys()), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


def load_checkpoint(
    path: Path,
    student: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, float, list]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    student.load_state_dict(checkpoint["student_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    rng = checkpoint.get("rng_state")
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        # ``map_location=device`` also moves RNG-state tensors to CUDA, while
        # PyTorch's RNG restoration APIs require CPU ByteTensors.
        torch.set_rng_state(rng["torch"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
    return (
        int(checkpoint["epoch"]),
        float(checkpoint.get("best_clean_accuracy", -math.inf)),
        list(checkpoint.get("log", [])),
    )


def train(
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    device_description: str,
    config: ExperimentConfig,
    output_dir: Path,
    start_epoch: int,
    stop_epoch: int,
    best_clean: float,
    log_rows: list,
) -> None:
    latest_path = output_dir / "student_latest.pt"
    best_path = output_dir / "student_best_clean.pt"
    elapsed_epochs = [float(row["epoch_time_seconds"]) for row in log_rows]

    for epoch in range(start_epoch, stop_epoch + 1):
        epoch_start = time.perf_counter()
        lr = learning_rate_for_epoch(epoch, config)
        set_optimizer_lr(optimizer, lr)
        student.train()
        teacher.eval()
        total_sum = adv_sum = igdm_sum = 0.0
        examples = 0

        for batch_index, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            total, loss_adv, loss_igdm, _ = compute_losses(
                student, teacher, x, y, epoch, config
            )
            if not all(torch.isfinite(loss) for loss in (total, loss_adv, loss_igdm)):
                raise FloatingPointError(f"non-finite loss at epoch={epoch}, batch={batch_index}")
            total.backward()
            optimizer.step()
            count = y.numel()
            total_sum += total.item() * count
            adv_sum += loss_adv.item() * count
            igdm_sum += loss_igdm.item() * count
            examples += count
            if batch_index % 50 == 0 or batch_index == len(train_loader):
                print(
                    f"[train] epoch={epoch:03d}/200 batch={batch_index:03d}/{len(train_loader)} "
                    f"total={total_sum/examples:.5f} adv={adv_sum/examples:.5f} "
                    f"igdm={igdm_sum/examples:.5f}",
                    flush=True,
                )

        clean_acc = clean_accuracy(student, test_loader, device)
        pgd_acc = pgd_accuracy(
            student, test_loader, device, config, config.pgd_validation_steps
        )
        epoch_seconds = time.perf_counter() - epoch_start
        elapsed_epochs.append(epoch_seconds)
        projected_seconds = float(np.mean(elapsed_epochs[-5:])) * config.total_epochs
        row = {
            "epoch": epoch,
            "total_loss": total_sum / examples,
            "adversarial_ce_loss": adv_sum / examples,
            "igdm_loss": igdm_sum / examples,
            "igdm_weight": (epoch / config.total_epochs) * config.igdm_alpha,
            "clean_validation_accuracy_percent": clean_acc,
            "pgd20_validation_accuracy_percent": pgd_acc,
            "lr": lr,
            "epoch_time_seconds": epoch_seconds,
            "projected_200_epoch_seconds": projected_seconds,
            "projected_200_epoch_hours": projected_seconds / 3600.0,
            "cuda_device": device_description,
        }
        log_rows.append(row)
        write_logs(log_rows, output_dir)
        save_checkpoint(
            latest_path, student, optimizer, epoch, max(best_clean, clean_acc), config, log_rows
        )
        if clean_acc > best_clean:
            best_clean = clean_acc
            save_checkpoint(best_path, student, optimizer, epoch, best_clean, config, log_rows)
        print("[epoch] " + json.dumps(row), flush=True)

    summary = {
        "status": "sanity_run_complete" if stop_epoch == 5 else "training_complete",
        "epochs_completed": stop_epoch,
        "requested_stop_epoch": stop_epoch,
        "best_clean_accuracy_percent": best_clean,
        "last_epoch": log_rows[-1] if log_rows else None,
        "paper_200_epoch_targets_percent": {
            "clean": 84.15,
            "fgsm": 59.21,
            "pgd20": 53.70,
            "cw": 51.19,
            "autoattack": 49.63,
        },
        "note": "Five-epoch metrics are only a pipeline sanity check, not a paper-result comparison."
        if stop_epoch == 5
        else "Compare only after full-test PGD-20 and AutoAttack evaluation.",
    }
    (output_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def evaluate_final(
    student: nn.Module,
    test_loader: DataLoader,
    test_dataset,
    device: torch.device,
    config: ExperimentConfig,
    output_dir: Path,
    autoattack_batch_size: int,
) -> None:
    clean_acc = clean_accuracy(student, test_loader, device)
    pgd20_acc = pgd_accuracy(
        student, test_loader, device, config, config.pgd_validation_steps
    )
    x_test = torch.stack([test_dataset[index][0] for index in range(len(test_dataset))])
    y_test = torch.tensor([test_dataset[index][1] for index in range(len(test_dataset))])
    from autoattack import AutoAttack

    adversary = AutoAttack(
        student, norm="Linf", eps=config.epsilon, version="standard", device=str(device)
    )
    _, autoattack_predictions = adversary.run_standard_evaluation(
        x_test.to(device),
        y_test.to(device),
        batch_size=autoattack_batch_size,
        state_path=output_dir / "autoattack_state.pt",
    )
    aa_correct = int(
        (autoattack_predictions == y_test.to(autoattack_predictions.device)).sum().item()
    )
    results = {
        "test_examples": len(y_test),
        "clean_accuracy_percent": clean_acc,
        "pgd20_accuracy_percent": pgd20_acc,
        "autoattack_accuracy_percent": 100.0 * aa_correct / len(y_test),
        "norm": "Linf",
        "epsilon": config.epsilon,
    }
    (output_dir / "final_evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    print("[final-evaluation] " + json.dumps(results), flush=True)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required, but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This experiment must run on a CUDA device")
    torch.cuda.set_device(device)
    device_description = (
        f"{device} | {torch.cuda.get_device_name(device)} | "
        f"CUDA {torch.version.cuda} | PyTorch {torch.__version__}"
    )
    print(f"[device] {device_description}")

    config = ExperimentConfig(
        batch_size=args.batch_size, workers=args.workers, seed=args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "hyperparameters.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n"
    )
    invocation = "PYTHONPATH=.deps python3 igdm_cifar10_pgd_at.py"
    resume_command = (
        f"{invocation} --resume {args.output_dir / 'student_latest.pt'} "
        f"--output-dir {args.output_dir} --stop-epoch {args.stop_epoch} "
        f"--device {args.device}"
    )
    (args.output_dir / "resume_command.txt").write_text(resume_command + "\n")
    full_command = (
        f"{invocation} --output-dir runs/cifar10_pgd_at_igdm_full "
        f"--stop-epoch 200 --device {args.device}"
    )
    (args.output_dir / "full_200_epoch_command_NOT_RUN.txt").write_text(full_command + "\n")

    set_seed(args.seed)
    train_loader, test_loader, teacher_subset_loader = make_loaders(
        args.data_dir, args.batch_size, args.workers, args.seed
    )
    teacher = load_model(
        model_name=config.teacher,
        model_dir=args.model_dir,
        dataset="cifar10",
        threat_model="Linf",
    ).to(device)
    teacher.requires_grad_(False)
    teacher.eval()

    # Reset after checkpoint construction/loading so student initialization is
    # reproducible and independent of teacher-loader internals.
    set_seed(args.seed)
    student = NormalizeThenModel(
        resnet18(), config.normalization_mean, config.normalization_std
    ).to(device)
    optimizer = make_optimizer(student, config)

    start_epoch = 1
    best_clean = -math.inf
    log_rows = []
    if args.resume is not None:
        completed_epoch, best_clean, log_rows = load_checkpoint(
            args.resume, student, optimizer, device
        )
        start_epoch = completed_epoch + 1
        print(f"[resume] loaded {args.resume}; completed_epoch={completed_epoch}")
    else:
        optimizer = preflight_checks(
            student,
            teacher,
            optimizer,
            train_loader,
            teacher_subset_loader,
            device,
            config,
        )

    if args.stop_epoch >= start_epoch:
        train(
            student,
            teacher,
            optimizer,
            train_loader,
            test_loader,
            device,
            device_description,
            config,
            args.output_dir,
            start_epoch,
            args.stop_epoch,
            best_clean,
            log_rows,
        )
    else:
        print(
            f"[train] nothing to do: checkpoint is at epoch {start_epoch - 1}, "
            f"stop epoch is {args.stop_epoch}"
        )

    if args.evaluate_final:
        if start_epoch - 1 < 200 and args.stop_epoch < 200:
            raise RuntimeError("final evaluation requires a checkpoint trained through epoch 200")
        evaluate_final(
            student,
            test_loader,
            test_loader.dataset,
            device,
            config,
            args.output_dir,
            args.autoattack_batch_size,
        )


if __name__ == "__main__":
    main()
