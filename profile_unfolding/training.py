"""Tensor batching, early stopping and the generic supervised training loop."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from profile_unfolding.nets import make_optimizer


def to_tensor(array, device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(array, torch.Tensor):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)


class TensorLoader:
    """Iterate over (optionally shuffled) slices of aligned tensors."""

    def __init__(self, tensors: Sequence[torch.Tensor], batch_size: int,
                 shuffle: bool = True, drop_last: bool = False):
        self.tensors = list(tensors)
        self.n = len(self.tensors[0])
        for tensor in self.tensors:
            if len(tensor) != self.n:
                raise ValueError("TensorLoader requires aligned tensors")
        self.batch_size = min(int(batch_size), max(self.n, 1))
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size
        return math.ceil(self.n / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        device = self.tensors[0].device
        if self.shuffle:
            order = torch.randperm(self.n, device=device)
        else:
            order = torch.arange(self.n, device=device)
        limit = len(self) * self.batch_size if self.drop_last else self.n
        for start in range(0, limit, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield tuple(tensor[idx] for tensor in self.tensors)


@dataclass
class EarlyStopper:
    """Track the best validation loss and keep a copy of the best weights."""

    patience: Optional[int] = None
    best_loss: float = float("inf")
    best_epoch: int = -1
    wait: int = 0
    best_state: Optional[dict] = field(default=None, repr=False)

    def step(self, loss: float, module: nn.Module, epoch: int) -> bool:
        """Return True when training should stop."""
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_epoch = epoch
            self.wait = 0
            self.best_state = {k: v.detach().clone()
                               for k, v in module.state_dict().items()}
            return False
        self.wait += 1
        return self.patience is not None and self.wait >= self.patience

    def restore(self, module: nn.Module) -> None:
        if self.best_state is not None:
            module.load_state_dict(self.best_state)


def train_module(
    module: nn.Module,
    batch_loss: Callable[[nn.Module, tuple[torch.Tensor, ...]], torch.Tensor],
    train_tensors: Sequence[torch.Tensor],
    val_tensors: Optional[Sequence[torch.Tensor]],
    cfg,
    desc: str = "",
    verbose: bool = True,
) -> dict:
    """Supervised training with early stopping on `val_tensors`; restores the
    best epoch and returns its history."""
    epochs = int(cfg.get("epochs", 100))
    batch_size = int(cfg.get("batch_size", 1024))
    patience = cfg.get("patience", None)
    log_every = int(cfg.get("log_every", 0) or 0)
    optimizer = make_optimizer(module.parameters(),
                               cfg.get("optimizer", {"lr": cfg.get("lr", 1e-3)}))

    train_loader = TensorLoader(train_tensors, batch_size, shuffle=True)
    val_loader = (TensorLoader(val_tensors, max(batch_size, 8192), shuffle=False)
                  if val_tensors is not None and len(val_tensors[0]) else None)

    stopper = EarlyStopper(patience=int(patience) if patience else None)
    history = {"train_loss": [], "val_loss": []}
    start = time.time()

    for epoch in range(epochs):
        module.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(module, batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        train_loss = float(torch.stack(losses).mean()) if losses else float("nan")
        history["train_loss"].append(train_loss)

        if val_loader is not None:
            module.eval()
            with torch.no_grad():
                val_losses = [batch_loss(module, batch).detach() for batch in val_loader]
            val_loss = float(torch.stack(val_losses).mean())
        else:
            val_loss = train_loss
        history["val_loss"].append(val_loss)

        stop = stopper.step(val_loss, module, epoch)
        if verbose and log_every and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"    [{desc} epoch {epoch + 1:4d}/{epochs}] "
                  f"train={train_loss:.5f} val={val_loss:.5f}")
        if stop:
            if verbose:
                print(f"    [{desc}] early stop at epoch {epoch + 1} "
                      f"(best epoch {stopper.best_epoch + 1}, "
                      f"val={stopper.best_loss:.5f})")
            break

    stopper.restore(module)
    history.update(epochs=len(history["train_loss"]),
                   best_epoch=stopper.best_epoch, best_val=stopper.best_loss,
                   seconds=time.time() - start)
    return history


def seed_everything(seed: int) -> None:
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
