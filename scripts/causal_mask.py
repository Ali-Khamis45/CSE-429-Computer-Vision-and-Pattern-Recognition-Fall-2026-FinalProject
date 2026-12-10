"""Model D: a CausalCLIP-style feature mask on the saved CLIP features.

Idea (Liu et al., CausalCLIP, arXiv:2512.13285): not all 768 CLIP dimensions
are equally useful. Some carry clues that hold for every generator ("causal"),
others are specific to the training generator ("non-causal"). A mask M with
values between 0 and 1 divides the embedding E into two parts:

    causal part      Zc  = M * E          -> the classifier sees only this part
    non-causal part  Znc = (1 - M) * E

The loss has three terms:
    classification  binary cross-entropy of the classifier on Zc
    sparsity        mean(M): keep as few dimensions as possible
    independence    HSIC(Zc, Znc): the two parts should not carry the same information

What is simpler here than in the paper:
    - one mask shared by all images (the paper predicts a mask per image with a small network)
    - no adversarial classifier on Znc and no counterfactual consistency loss
    - the paper gives no values for the loss weights, so they are settings of this script

Same data, split and rules as the linear probe (Model B): trained on the SD v1.4
train part, best epoch picked on the holdout, tested on all 8 generators.

Run:  .venv\\Scripts\\python scripts\\causal_mask.py --sparsity 0.01 --hsic 1.0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import torch

from src import config, metrics, runs, trainer
from src.data import load_features, load_train_features, train_data_description
from src.report import write_results_md
from src.results import save_run_results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MaskedClassifier(torch.nn.Module):
    """A learnable mask over the feature dimensions, followed by a linear classifier."""

    def __init__(self, dim, temperature, init_logit):
        super().__init__()
        # one number per dimension; sigmoid(number / temperature) is the mask value
        self.mask_logits = torch.nn.Parameter(torch.full((dim,), float(init_logit)))
        self.classifier = torch.nn.Linear(dim, 1)
        self.temperature = temperature

    def mask(self, noisy):
        """The mask M, values in [0, 1].

        During training random noise is added (Gumbel-sigmoid). A dimension only
        stays reliably on or off if its number is far from 0, so the noise pushes
        the mask towards clear 0/1 decisions.
        """
        logits = self.mask_logits
        if noisy:
            u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
            logits = logits + torch.log(u) - torch.log1p(-u)   # difference of two Gumbel samples
        return torch.sigmoid(logits / self.temperature)

    def forward(self, x, noisy=False):
        m = self.mask(noisy)
        causal, non_causal = m * x, (1 - m) * x
        return self.classifier(causal).squeeze(1), causal, non_causal, m


def gaussian_kernel(z):
    """Gaussian kernel matrix of a batch; the width is the median distance (median heuristic)."""
    squared = torch.cdist(z, z).pow(2)
    width = squared.detach().median().clamp_min(1e-12)
    return torch.exp(-squared / (2 * width))


def hsic(a, b):
    """Hilbert-Schmidt Independence Criterion of two batches: 0 = independent, larger = dependent."""
    n = len(a)
    K, L = gaussian_kernel(a), gaussian_kernel(b)
    H = torch.eye(n, device=a.device) - 1.0 / n          # centering matrix
    return torch.trace(K @ H @ L @ H) / (n - 1) ** 2


def kept_dims(model):
    """How many of the 768 dimensions the (noise-free) mask keeps, i.e. M > 0.5."""
    return int((model.mask(noisy=False) > 0.5).sum())


def train(run_dir, cfg, data, resume):
    X_train, y_train, X_hold, y_hold = [torch.tensor(a, dtype=torch.float32, device=DEVICE)
                                        for a in data]
    runs.seed_everything(cfg["seed"])
    model = MaskedClassifier(X_train.shape[1], cfg["temperature"], cfg["mask_init_logit"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    shuffle_rng = torch.Generator().manual_seed(cfg["seed"])   # decides the batch order
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    n = len(X_train)

    def train_epoch():
        model.train()
        order = torch.randperm(n, generator=shuffle_rng).to(DEVICE)
        sums = {"train_loss": 0.0, "train_hsic": 0.0, "train_mask_mean": 0.0}
        for i in range(0, n, cfg["batch_size"]):
            batch = order[i:i + cfg["batch_size"]]
            logits, causal, non_causal, m = model(X_train[batch], noisy=True)
            classification = bce(logits, y_train[batch])
            independence = hsic(causal, non_causal)
            loss = classification + cfg["sparsity_weight"] * m.mean() + cfg["hsic_weight"] * independence
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["train_loss"] += classification.item() * len(batch)   # logged: classification part
            sums["train_hsic"] += independence.item() * len(batch)
            sums["train_mask_mean"] += m.mean().item() * len(batch)
        return {k: v / n for k, v in sums.items()}

    def evaluate():
        model.eval()
        with torch.no_grad():
            logits = model(X_hold)[0]
        scores = torch.sigmoid(logits).cpu().numpy()
        labels = y_hold.cpu().numpy().astype(int)
        return {"holdout_loss": bce(logits, y_hold).item(),
                "holdout_accuracy": metrics.accuracy(labels, scores),
                "holdout_average_precision": metrics.average_precision(labels, scores),
                "kept_dims": kept_dims(model)}

    trainer.fit(run_dir, cfg, {"model": model, "optimizer": optimizer, "scheduler": scheduler},
                train_epoch, evaluate, resume, generators={"shuffle": shuffle_rng})


def evaluate_run(run_dir, cfg):
    """Test the saved best.pt on all 8 generators. Only loads files, never trains."""
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    model = MaskedClassifier(ckpt["parts"]["model"]["mask_logits"].shape[0],
                             cfg["temperature"], cfg["mask_init_logit"])
    model.load_state_dict(ckpt["parts"]["model"])
    model.eval()

    scores = {}
    for generator in config.GENERATORS:
        X, info = load_features(cfg["variant"], generator, "val")
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32))[0]
        scores[generator] = (info.label.to_numpy(), torch.sigmoid(logits).numpy())
    table = metrics.generator_table("causal_mask", scores)

    mask = model.mask(noisy=False)
    save_run_results(run_dir, cfg, table, ckpt["epoch"], extra={
        "mask": {"kept_dims": kept_dims(model), "total_dims": int(mask.numel()),
                 "mean_value": round(float(mask.mean()), 4)}})
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=config.MAIN_VARIANT, choices=config.VARIANTS)
    parser.add_argument("--sparsity", type=float, default=0.01, help="weight of the sparsity term")
    parser.add_argument("--hsic", type=float, default=1.0, help="weight of the independence term")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=10,
                        help="stop after this many epochs without a better holdout accuracy")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run from last.pt")
    parser.add_argument("--force", action="store_true", help="start a new run even if one exists")
    args = parser.parse_args()

    # Every setting of the experiment. Its hash decides whether an old run is reused.
    cfg = {
        "model": "causalmask",
        "variant": args.variant,
        "backbone": f"{config.CLIP_MODEL} / {config.CLIP_PRETRAINED} (frozen)",
        "features": "L2-normalised image embedding",
        "mask": "one learnable mask for all images, Gumbel-sigmoid",
        "classifier": "linear layer on the causal part",
        "sparsity_weight": args.sparsity,
        "hsic_weight": args.hsic,
        "hsic_kernel": "gaussian, median heuristic, per batch",
        "temperature": args.temperature,
        "mask_init_logit": 3.0,
        "optimizer": "adam",
        "lr": args.lr,
        "scheduler": "cosine",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "seed": config.SEED,
        "selection_metric": "holdout accuracy",
        "train_data": train_data_description(),
    }

    run_dir, action = trainer.find_or_create_run(cfg, args.resume, args.force)
    if action != "skip":
        train(run_dir, cfg, load_train_features(args.variant), resume=(action == "resume"))

    table = evaluate_run(run_dir, cfg)
    print("\nAccuracy and average precision per generator (fractions, random guess = 0.5):")
    print(table.drop(columns="classifier").round(4).to_string(index=False))
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
