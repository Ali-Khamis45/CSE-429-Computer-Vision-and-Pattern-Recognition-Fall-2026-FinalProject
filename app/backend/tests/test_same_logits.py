"""The app must give the same answers as our experiments.

For 48 test images (3 real + 3 fake of each of the 8 generators) the logit of
Models A, B and C from the app is compared with the logit saved by the test
runs in runs/<run>/logits/.

"The same" means: at most 0.1 logit apart, and the same verdict at 0.5 and at
t_95. The runs computed the logits in half precision in large batches, the app
takes one image at a time, so the last digits differ (the largest difference we
have seen is 0.064). The verdict is not compared when the saved logit lies
within 0.1 of the threshold, because there the last digits decide.
"""
import pandas as pd
import pytest
import torch

import clip_lora
from src import config, runs
from app.backend import preprocess
from app.backend.main import state
from app.backend.results import run_dir

TOLERANCE = 0.1
PER_CLASS = 3                       # real images and fake images per generator


@pytest.fixture(scope="module")
def test_images():
    """path, generator, label of the 48 images: the first 3 real and 3 fake per generator of the heatmap sample."""
    sample = pd.read_csv(config.RESULTS_DIR / "heatmap_sample.csv")
    chosen = sample.groupby(["generator", "label"]).head(PER_CLASS)
    if not (config.ROOT / chosen.path.iloc[0]).exists():
        pytest.skip("the dataset folder is not on this computer")
    return chosen


@pytest.mark.parametrize("letter", ["A", "B", "C"])
def test_same_logits_as_the_saved_runs(models, test_images, letter):
    saved = pd.concat([pd.read_csv(run_dir(letter) / "logits" / f"{generator}.csv")
                       for generator in config.GENERATORS]).set_index("path").logit
    t_95 = state.thresholds[letter]["t_95"]
    largest = 0.0
    for path in test_images.path:
        ours = models.predict(preprocess.open_path(config.ROOT / path), [letter])[letter]
        theirs = saved[path]
        largest = max(largest, abs(ours - theirs))
        assert abs(ours - theirs) <= TOLERANCE, f"Model {letter}, {path}: app {ours:.4f}, saved run {theirs:.4f}"
        for threshold in (0.0, t_95):
            if abs(theirs - threshold) > TOLERANCE:
                assert (ours > threshold) == (theirs > threshold), f"Model {letter}, {path}: another verdict"
    print(f"Model {letter}: largest difference from the saved logits on {len(test_images)} images: {largest:.4f}")


def test_shared_clip_gives_exactly_model_b(models, test_images):
    """B and C share one CLIP in the app. With LoRA switched off it must be exactly Model B.

    The comparison model is built the way scripts/heatmaps.py builds Model B: a
    fresh CLIP with untrained LoRA weights (they start at zero) and B's linear layer.
    """
    clip, _, clip_preprocess = clip_lora.open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device="cpu", force_quick_gelu=True)
    separate = clip_lora.ClipLoRA(clip.visual.float(), 8, 16.0)
    separate.head.load_state_dict(runs.load_checkpoint(run_dir("B") / "checkpoints" / "best.pt")["model"])
    separate.visual.set_grad_checkpointing(False)
    separate = separate.eval().to(models.device)

    images = torch.stack([preprocess.vit_input(preprocess.open_path(config.ROOT / path), clip_preprocess)
                          for path in test_images.path[:8]])
    c_before = models.logits("C", images)
    shared_b = models.logits("B", images)
    c_after = models.logits("C", images)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=models.half):
        embedding = separate.visual(images.to(models.device))
    embedding = embedding.float()
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    separate_b = separate.head(embedding).squeeze(1).double().cpu().tolist()

    assert shared_b == separate_b, "the shared CLIP with LoRA off is not exactly Model B"
    assert c_before == c_after, "Model C changed after Model B was used"
    assert shared_b != c_before, "switching LoRA off had no effect"
    del separate
    torch.cuda.empty_cache()
