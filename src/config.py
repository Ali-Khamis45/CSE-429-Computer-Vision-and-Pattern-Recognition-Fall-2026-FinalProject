"""Project-wide settings. Every script imports its paths and constants from here."""
from pathlib import Path

# ---- folders -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]   # the FinalProject folder
DATASET_DIR = ROOT / "dataset"               # read-only: scripts never write here
FEATURES_DIR = ROOT / "features"             # CLIP embeddings (git-ignored)
RESULTS_DIR = ROOT / "results"               # index, split, report tables
RUNS_DIR = ROOT / "runs"                     # one folder per training run

INDEX_CSV = RESULTS_DIR / "index.csv"        # every image: path, generator, split, label
SPLIT_CSV = RESULTS_DIR / "split_sdv14.csv"  # SD v1.4 train -> train / holdout

# ---- reproducibility -----------------------------------------------------
SEED = 42

# ---- dataset -------------------------------------------------------------
# folder name inside dataset/  ->  short name used everywhere else
GENERATOR_FOLDERS = {
    "imagenet_midjourney": "midjourney",
    "imagenet_ai_0419_sdv4": "sdv14",
    "imagenet_ai_0424_sdv5": "sdv15",
    "imagenet_ai_0508_adm": "adm",
    "imagenet_glide": "glide",
    "imagenet_ai_0424_wukong": "wukong",
    "imagenet_ai_0419_vqdm": "vqdm",
    "imagenet_ai_0419_biggan": "biggan",
}
# column order of every results table (same order as the GenImage paper)
GENERATORS = ["midjourney", "sdv14", "sdv15", "adm", "glide", "wukong", "vqdm", "biggan"]
TRAIN_GENERATOR = "sdv14"                    # the only generator we train on

LABELS = {"ai": 1, "nature": 0}              # class folder -> label (1 = fake, 0 = real)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# images we expect per (generator, split) and per class; build_index.py checks these
EXPECTED_PER_CLASS = {("sdv14", "train"): 20000}
for _g in GENERATORS:
    EXPECTED_PER_CLASS[(_g, "val")] = 1000

# 10% of SD v1.4 train is held out for checkpoint selection and early stopping
HOLDOUT_PER_CLASS = 2000

# ---- models --------------------------------------------------------------
# model key (used in run folder names)  ->  row label in the results tables.
# The order here is the row order of the main tables.
MODEL_LABELS = {
    "resnet50": "A: ResNet-50, fine-tuned",
    "linearprobe": "B: linear probe on frozen CLIP (UnivFD-style)",
    "cliplora": "C: CLIP ViT-L/14 + LoRA",
    "causalmask": "D v1: CausalCLIP-style mask (simplified)",
    "causalclip": "D v2: CausalCLIP as in the paper (faithful)",
    "causalclip-aug": "D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation",
    "linearprobe-aug": "B + aug: linear probe, trained with blur + JPEG augmentation",
}
# short names used in the file names of results/figures_report/
MODEL_FILE_NAMES = {
    "resnet50": "modelA_resnet50",
    "linearprobe": "modelB_linear_probe",
    "cliplora": "modelC_clip_lora",
    "causalmask": "modelDv1_simplified_mask",
    "causalclip": "modelDv2_causalclip",
    "causalclip-aug": "modelDv2_causalclip_aug",
    "linearprobe-aug": "modelB_linear_probe_aug",
}
# Frozen results: the run that represents each model in the main table.
# A model that is not listed here is represented by its newest run.
FROZEN_RUNS = {
    "resnet50": "20261211-0616_resnet50_jpeg",         # Model A (one run), frozen on 2026-12-11
    "linearprobe": "20261210-2114_linearprobe_jpeg",   # Model B, frozen on 2026-12-10
    "cliplora": "20261211-0714_cliplora_jpeg",         # Model C (one run), frozen on 2026-12-11
    "linearprobe-aug": "20261210-2242_linearprobe-aug_jpeg",   # Model B + aug (one run, lr 1e-2)
    # Model D: picked from 18 settings by a rule that uses only the holdout
    # (see EXPERIMENTS_LOG): fewest kept dimensions among the runs whose holdout
    # accuracy is within 0.5 points of the best.
    "causalmask": "20261210-2140_causalmask_jpeg-2",
    # Model D v2: picked from 15 settings by the same holdout-only rule: sparsest
    # mask among the runs whose holdout accuracy is within 0.5 points of the best.
    "causalclip": "20261210-2225_causalclip_jpeg",
    # Model D v2 + aug: the same rule over the 6 settings run with augmentation.
    # (The setting chosen for D v2 did not train with augmentation: holdout 79.6%.)
    "causalclip-aug": "20261210-2245_causalclip-aug_jpeg",
}

# ---- feature extraction --------------------------------------------------
CLIP_MODEL = "ViT-L-14"
CLIP_PRETRAINED = "openai"
# Preprocessing variants (all of them end with the standard CLIP preprocess):
#   orig      nothing extra. Only kept as the shortcut comparison.
#   jpeg      every image, real and fake, is re-encoded to JPEG quality 95 first.
#   jpeg_res  every image is resized (shorter side 256 px), center-cropped to 256 x 256,
#             then re-encoded to JPEG quality 95. Removes resolution differences too.
#   res_only  the same resize and crop as jpeg_res, but NO JPEG step.
VARIANTS = ["orig", "jpeg", "jpeg_res", "res_only"]
MAIN_VARIANT = "jpeg"         # the main protocol: every model trains and tests on this variant
JPEG_QUALITY = 95
RES_SIZE = 256
CHUNK_SIZE = 2000             # images per part_XXX.npy file

# ---- training augmentation ("+ aug" rows) --------------------------------
# One augmented copy of the SD v1.4 training images; its features are saved in
# features/jpeg_aug/sdv14/train. The recipe is the blur + JPEG augmentation of
# Wang et al., CVPR 2020 ("CNN-generated images are surprisingly easy to spot... for now"),
# applied AFTER the jpeg protocol step. It is OUR choice: the CausalCLIP paper shows
# augmented images in its Figure 2 but never says which augmentation it uses.
AUG_VARIANT = "jpeg_aug"      # not in VARIANTS: it exists for the training images only
AUG_BLUR_PROB = 0.5           # chance that an image is blurred
AUG_BLUR_SIGMA = (0.0, 3.0)   # Gaussian blur strength, drawn uniformly from this range
AUG_JPEG_PROB = 0.5           # chance that an image is JPEG-compressed again
AUG_JPEG_QUALITY = (30, 100)  # JPEG quality, a whole number drawn uniformly from this range
