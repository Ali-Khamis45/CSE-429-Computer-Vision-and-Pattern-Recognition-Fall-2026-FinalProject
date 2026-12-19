"""Models A, B and C, loaded once, in the form the web app needs.

    A   ResNet-50, fine-tuned                      (scripts/resnet50.py)
    B   linear layer on the frozen CLIP ViT-L/14   (scripts/linear_probe.py)
    C   CLIP ViT-L/14 + LoRA + linear layer        (scripts/clip_lora.py)

B and C share ONE copy of CLIP in memory. Model C is CLIP plus small LoRA
weights; Model B is the unchanged CLIP. Setting the LoRA scale to 0 switches
the LoRA weights off (x + 0 * something = x), so the same network gives
Model B's embedding. app/backend/tests/test_same_logits.py checks that this
is exactly equal to a separately built Model B.

Precision: on a GPU the models run in half precision (fp16), as in training
and testing. On a CPU they run in full precision, so the logits differ a
little from the saved runs.
"""
import contextlib
import threading

import open_clip
import torch
import torchvision
import yaml

import clip_lora                      # scripts/clip_lora.py: the class of Model C
from src import config, runs
from src.lora import TrainableWeights

from app.backend import preprocess
from app.backend.results import run_dir

LETTERS = ["A", "B", "C"]


class Models:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device == "cuda"
        self.loaded = []                       # letters of the models that are ready
        self.lock = threading.Lock()           # one request at a time uses the models
        self.resnet = self.clip = self.head_b = self.clip_preprocess = None
        self.lora_scale = None                 # Model C's LoRA scale (alpha / rank)

    # ---- loading ---------------------------------------------------------------------

    def load(self):
        """Load every model whose checkpoint is on this computer. Returns the letters loaded."""
        checkpoint = {letter: run_dir(letter) / "checkpoints" / "best.pt" for letter in LETTERS}
        have = [letter for letter in LETTERS if checkpoint[letter].exists()]

        if "A" in have:
            net = torchvision.models.resnet50(weights=None)
            net.fc = torch.nn.Linear(net.fc.in_features, 1)                 # one output: fake / real
            net.load_state_dict(runs.load_checkpoint(checkpoint["A"])["parts"]["model"])
            self.resnet = self.frozen(net)

        if "B" in have or "C" in have:
            # force_quick_gelu: the OpenAI weights need it (see scripts/extract_clip.py)
            clip, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device="cpu", force_quick_gelu=True)
            cfg = {"lora_rank": 8, "lora_alpha": 16.0}                      # only used when C is missing
            if "C" in have:
                cfg = yaml.safe_load((run_dir("C") / "config.yaml").read_text(encoding="utf-8"))
            net = clip_lora.ClipLoRA(clip.visual.float(), cfg["lora_rank"], cfg["lora_alpha"])
            if "C" in have:
                TrainableWeights(net).load_state_dict(runs.load_checkpoint(checkpoint["C"])["parts"]["weights"])
            net.visual.set_grad_checkpointing(False)                        # only needed for training
            self.lora_scale = cfg["lora_alpha"] / cfg["lora_rank"]
            self.clip = self.frozen(net)
            if "B" in have:
                state = runs.load_checkpoint(checkpoint["B"])["model"]
                head = torch.nn.Linear(state["weight"].shape[1], 1)
                head.load_state_dict(state)
                self.head_b = self.frozen(head)

        self.loaded = have
        return have

    def frozen(self, net):
        """Put a network on the device, in test mode, with nothing to train."""
        for p in net.parameters():
            p.requires_grad_(False)
        return net.eval().to(self.device)

    # ---- running ---------------------------------------------------------------------

    def model_input(self, letter, img):
        """The tensor (3 x 224 x 224) that a model takes for an image."""
        if letter == "A":
            return preprocess.cnn_input(img)
        return preprocess.vit_input(img, self.clip_preprocess)

    def use_lora(self, on):
        """Model C = CLIP with the LoRA weights (on). Model B = CLIP without them (off)."""
        for block in self.clip.visual.transformer.resblocks:
            block.attn.scale = self.lora_scale if on else 0.0

    @torch.no_grad()
    def forward(self, letter, images):
        """Fake logit of a batch of model inputs (already on the device). Call it with the lock held.

        The same computation as src/heatmaps.py Detector.forward.
        """
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.half else contextlib.nullcontext()
        if letter == "A":
            with autocast:
                return self.resnet(images).squeeze(1).float()
        self.use_lora(letter == "C")
        with autocast:
            embedding = self.clip.visual(images)
        # the small last step in full precision, so tiny changes of the logit are not rounded away
        embedding = embedding.float()
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        head = self.clip.head if letter == "C" else self.head_b
        return head(embedding).squeeze(1)

    def logits(self, letter, images, batch=128):
        """Fake logit of every model input in `images` (a tensor on the CPU), as a list of floats."""
        with self.lock:
            out = [self.forward(letter, images[i:i + batch].to(self.device)).double().cpu()
                   for i in range(0, len(images), batch)]
        return torch.cat(out).tolist()

    def predict(self, img, letters):
        """{letter: fake logit} of one image for the given models."""
        return {letter: self.logits(letter, self.model_input(letter, img)[None])[0] for letter in letters}

    def gpu_memory_mb(self):
        """GPU memory that this server holds, in MB (None on a CPU)."""
        if self.device != "cuda":
            return None
        return round(torch.cuda.memory_reserved() / 2**20)
