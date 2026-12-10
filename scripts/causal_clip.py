"""Model D v2: CausalCLIP as described in the paper, on the saved CLIP features.

Paper: Liu et al., CausalCLIP, arXiv:2512.13285 (equation numbers below are the paper's).

The frozen CLIP embedding E of an image is divided by a mask M (values 0..1):

    causal part      Zc  = M * E          -> the classifier h sees only this part
    non-causal part  Znc = (1 - M) * E    -> the adversary d sees only this part

Parts of the model:
    mask network  a small MLP that predicts a mask for EACH image:
                  M = sigmoid((MLP(E) + g) / temperature), g = Gumbel noise (training only)
    classifier h  real/fake from Zc
    adversary d   tries to tell real/fake from Znc. If it can, Znc still holds
                  useful information, so the mask network is trained to make d fail.

Loss terms:
    L_cls   binary cross-entropy of h on Zc                                   (eq. 6)
    L_adv   binary cross-entropy of d on Znc                                  (eq. 7-9)
    L_mask  sparsity * mean(M) + hsic * HSIC(Zc, Znc)                         (eq. 10)
    L_inv   consistency: randomly set entries of Zc to zero (probability p);
            the output of h should stay the same (KL divergence)              (eq. 11-12)
    total = L_cls - alpha * L_adv + L_mask + beta * L_inv                     (eq. 13)

Every batch has two steps (the paper says the updates alternate):
    1. the adversary d learns to predict the label from Znc
    2. h and the mask network take one step on the total loss

NOT given in the paper, so they are OUR choices (settings of this script):
    - all loss weights (alpha, beta, sparsity, hsic), the temperature and p
    - the sizes of the mask network, the classifier and the adversary
    - the number of epochs (we stop early on the holdout, max 100)
    - "d maximizes L_adv" is read in the usual adversarial way (step 1 and 2 above)
    - Figure 2 of the paper shows augmented images and a correlation matrix that the
      text never explains; they are not part of this script

Same data, split and rules as Model B: trained on the SD v1.4 train part, best
epoch picked on the holdout, tested on all 8 generators.

Run:  .venv\\Scripts\\python scripts\\causal_clip.py --lr 1e-4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import pandas as pd
import torch
import torch.nn.functional as F

from src import config, metrics, runs, trainer
from src.data import (augmentation_description, load_features, load_train_features,
                      train_data_description)
from src.report import write_results_md
from src.results import save_run_results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ADVERSARY_HIDDEN = 256


class CausalCLIP(torch.nn.Module):
    """Mask network + classifier h + adversary d."""

    def __init__(self, dim, temperature):
        super().__init__()
        self.mask_net = torch.nn.Sequential(
            torch.nn.Linear(dim, dim), torch.nn.ReLU(), torch.nn.Linear(dim, dim))
        self.classifier = torch.nn.Linear(dim, 1)                      # h
        self.adversary = torch.nn.Sequential(                          # d
            torch.nn.Linear(dim, ADVERSARY_HIDDEN), torch.nn.ReLU(),
            torch.nn.Linear(ADVERSARY_HIDDEN, 1))
        self.temperature = temperature

    def mask(self, x, noisy):
        """One mask per image, values in [0, 1] (eq. 4). Gumbel noise only in training."""
        logits = self.mask_net(x)
        if noisy:
            u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
            logits = logits - torch.log(-torch.log(u))                 # + Gumbel(0, 1) sample
        return torch.sigmoid(logits / self.temperature)

    def split(self, x, noisy=False):
        """Returns (causal part, non-causal part, mask)."""
        m = self.mask(x, noisy)
        return m * x, (1 - m) * x, m

    def forward(self, x):
        """Real/fake logit of the classifier h, as used at test time (no noise)."""
        causal, _, _ = self.split(x, noisy=False)
        return self.classifier(causal).squeeze(1)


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


def bernoulli_kl(logits_p, logits_q):
    """KL(p || q) of two real/fake predictions given as logits, mean over the batch (eq. 12)."""
    p = torch.sigmoid(logits_p)
    return (p * (F.logsigmoid(logits_p) - F.logsigmoid(logits_q))
            + (1 - p) * (F.logsigmoid(-logits_p) - F.logsigmoid(-logits_q))).mean()


def mask_numbers(model, x):
    """Mean mask value and mean number of kept dimensions (M > 0.5) per image, without noise."""
    with torch.no_grad():
        m = model.mask(x, noisy=False)
    return float(m.mean()), float((m > 0.5).sum(dim=1).float().mean())


def train(run_dir, cfg, data, resume):
    X_train, y_train, X_hold, y_hold = [torch.tensor(a, dtype=torch.float32, device=DEVICE)
                                        for a in data]
    runs.seed_everything(cfg["seed"])
    model = CausalCLIP(X_train.shape[1], cfg["temperature"]).to(DEVICE)
    main_params = list(model.mask_net.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.Adam(main_params, lr=cfg["lr"])                       # h + mask network
    optimizer_adv = torch.optim.Adam(model.adversary.parameters(), lr=cfg["lr"])  # d
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scheduler_adv = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adv, T_max=cfg["epochs"])
    shuffle_rng = torch.Generator().manual_seed(cfg["seed"])   # decides the batch order
    bce = F.binary_cross_entropy_with_logits
    n = len(X_train)

    def train_epoch():
        model.train()
        order = torch.randperm(n, generator=shuffle_rng).to(DEVICE)
        sums = {"train_loss": 0.0, "train_adv_loss": 0.0, "train_hsic": 0.0,
                "train_inv": 0.0, "train_mask_mean": 0.0}
        for i in range(0, n, cfg["batch_size"]):
            batch = order[i:i + cfg["batch_size"]]
            x, y = X_train[batch], y_train[batch]
            causal, non_causal, m = model.split(x, noisy=True)

            # step 1: the adversary d learns to predict the label from the non-causal part.
            # detach() = the mask network is not changed in this step.
            adversary_loss = bce(model.adversary(non_causal.detach()).squeeze(1), y)
            optimizer_adv.zero_grad()
            adversary_loss.backward()
            optimizer_adv.step()

            # step 2: the classifier h and the mask network, on the total loss (eq. 13)
            logits = model.classifier(causal).squeeze(1)
            classification = bce(logits, y)                                    # L_cls
            adversarial = bce(model.adversary(non_causal).squeeze(1), y)       # L_adv
            independence = hsic(causal, non_causal)
            keep = (torch.rand_like(causal) >= cfg["drop_prob"]).float()       # 1 - B, B ~ Bernoulli(p)
            consistency = bernoulli_kl(logits, model.classifier(causal * keep).squeeze(1))  # L_inv
            total = (classification
                     - cfg["alpha"] * adversarial
                     + cfg["sparsity_weight"] * m.mean() + cfg["hsic_weight"] * independence
                     + cfg["beta"] * consistency)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()        # only h and the mask network move; d is not in this optimizer

            sums["train_loss"] += classification.item() * len(batch)   # logged: classification part
            sums["train_adv_loss"] += adversarial.item() * len(batch)
            sums["train_hsic"] += independence.item() * len(batch)
            sums["train_inv"] += consistency.item() * len(batch)
            sums["train_mask_mean"] += m.mean().item() * len(batch)
        scheduler_adv.step()        # trainer.fit steps `scheduler`; the adversary's one is stepped here
        return {k: v / n for k, v in sums.items()}

    def evaluate():
        model.eval()
        with torch.no_grad():
            causal, non_causal, _ = model.split(X_hold)
            logits = model.classifier(causal).squeeze(1)
            adversary_scores = torch.sigmoid(model.adversary(non_causal).squeeze(1)).cpu().numpy()
        scores = torch.sigmoid(logits).cpu().numpy()
        labels = y_hold.cpu().numpy().astype(int)
        mask_mean, kept = mask_numbers(model, X_hold)
        return {"holdout_loss": bce(logits, y_hold).item(),
                "holdout_accuracy": metrics.accuracy(labels, scores),
                "holdout_average_precision": metrics.average_precision(labels, scores),
                "mask_mean": mask_mean,
                "kept_dims": kept,
                # how well the adversary still reads the label from the non-causal part
                "adversary_accuracy": metrics.accuracy(labels, adversary_scores)}

    trainer.fit(run_dir, cfg,
                {"model": model, "optimizer": optimizer, "scheduler": scheduler,
                 "optimizer_adv": optimizer_adv, "scheduler_adv": scheduler_adv},
                train_epoch, evaluate, resume, generators={"shuffle": shuffle_rng})


def evaluate_run(run_dir, cfg):
    """Test the saved best.pt on all 8 generators. Only loads files, never trains."""
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    state = ckpt["parts"]["model"]
    model = CausalCLIP(state["classifier.weight"].shape[1], cfg["temperature"])
    model.load_state_dict(state)
    model.eval()

    scores = {}
    for generator in config.GENERATORS:
        X, info = load_features(cfg["variant"], generator, "val")
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32))
        scores[generator] = (info.label.to_numpy(), torch.sigmoid(logits).numpy())
    table = metrics.generator_table("causal_clip", scores)

    # mask and adversary numbers on the holdout, taken from the log row of the best epoch
    log = pd.read_csv(run_dir / "train_log.csv")
    best = log[log.epoch == ckpt["epoch"]].iloc[0]
    save_run_results(run_dir, cfg, table, ckpt["epoch"], extra={
        "mask": {"mean_value": round(float(best.mask_mean), 4),
                 "kept_dims": round(float(best.kept_dims), 1),
                 "total_dims": int(state["classifier.weight"].shape[1])},
        "adversary_holdout_accuracy": round(float(best.adversary_accuracy), 4)})
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=config.MAIN_VARIANT, choices=config.VARIANTS)
    parser.add_argument("--alpha", type=float, default=1.0, help="weight of the adversarial term")
    parser.add_argument("--beta", type=float, default=1.0, help="weight of the consistency term")
    parser.add_argument("--sparsity", type=float, default=0.1, help="weight of the sparsity term")
    parser.add_argument("--hsic", type=float, default=1.0, help="weight of the independence term")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--drop-prob", type=float, default=0.1,
                        help="p: chance that an entry of the causal part is set to zero (consistency term)")
    parser.add_argument("--lr", type=float, default=1e-4, help="the paper uses 1e-4")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256, help="the paper uses 256")
    parser.add_argument("--patience", type=int, default=10,
                        help="stop after this many epochs without a better holdout accuracy")
    parser.add_argument("--aug", action="store_true",
                        help="Model 'D v2 + aug': also train on the augmented copy of the training "
                             "images (jpeg protocol only; first run extract_clip.py --variants jpeg_aug)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run from last.pt")
    parser.add_argument("--force", action="store_true", help="start a new run even if one exists")
    args = parser.parse_args()

    # Every setting of the experiment. Its hash decides whether an old run is reused.
    cfg = {
        "model": "causalclip-aug" if args.aug else "causalclip",
        "variant": args.variant,
        "backbone": f"{config.CLIP_MODEL} / {config.CLIP_PRETRAINED} (frozen)",
        "features": "L2-normalised image embedding",
        "mask": "per image: MLP 768-768-768 (ReLU), Gumbel noise in training, soft mask at test",
        "classifier": "linear layer on the causal part",
        "adversary": f"MLP 768-{ADVERSARY_HIDDEN}-1 (ReLU) on the non-causal part",
        "updates": "per batch: 1 adversary step, then 1 joint step of classifier and mask network",
        "alpha": args.alpha,
        "beta": args.beta,
        "sparsity_weight": args.sparsity,
        "sparsity_term": "mean of the mask values",
        "hsic_weight": args.hsic,
        "hsic_kernel": "gaussian, median heuristic, per batch",
        "temperature": args.temperature,
        "drop_prob": args.drop_prob,
        "optimizer": "adam (one for classifier + mask network, one for the adversary)",
        "lr": args.lr,
        "scheduler": "cosine",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "seed": config.SEED,
        "selection_metric": "holdout accuracy",
        "train_data": train_data_description(),
    }
    if args.aug:   # only added for "+ aug" runs, so the settings of the other runs do not change
        cfg["train_augmentation"] = augmentation_description()

    run_dir, action = trainer.find_or_create_run(cfg, args.resume, args.force)
    if action != "skip":
        train(run_dir, cfg, load_train_features(args.variant, augmented=args.aug),
              resume=(action == "resume"))

    table = evaluate_run(run_dir, cfg)
    print("\nAccuracy and average precision per generator (fractions, random guess = 0.5):")
    print(table.drop(columns="classifier").round(4).to_string(index=False))
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
