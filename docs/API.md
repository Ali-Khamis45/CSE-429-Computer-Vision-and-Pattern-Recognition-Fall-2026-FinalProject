# API of the web app backend

This is the contract between the backend (`app/backend/`) and the frontend
(`app/frontend/`). The frontend can be built and mocked from this file alone.
Every example below uses real numbers from our saved results, so a mock that
returns the examples behaves like the real server.

- Base URL in development: `http://localhost:8000`
- All routes are under `/api`. Requests and responses are JSON unless stated.
- CORS is enabled for `http://localhost:5173` (the Vite dev server).
- In production the backend also serves the built frontend (`app/frontend/dist`) at `/`: `index.html`
  at `/` and every other file of `dist` under its own path (`/assets/...`). Without a build, `/` shows
  a short page that says so. Start everything with `run_app.bat` in the project root.
- Measured on our laptop GPU: `/api/predict` takes about 40 ms for one model (80 ms for all three,
  about 150 ms for a large phone-size JPEG), `/api/heatmap` about 2.4 s for Model B or C and 0.34 s
  for Model A. The server needs about 19 s to start.

## What is built

| Route | State |
|---|---|
| `GET /api/health` | works |
| `POST /api/predict` | works |
| `POST /api/heatmap` | works |
| `GET /api/gallery`, `/api/gallery/{id}/image`, `/api/gallery/{id}/thumb` | work |
| `GET /api/results`, `/api/results/figures/{name}` | work |
| `GET /api/about` | works, in the shape the frontend asked for |
| the built frontend at `/` | works: `app/frontend/dist/index.html` at `/`, the other files of `dist` under their own path |

The response shapes below are fixed.

## Words used in this file

- **Model**: `"A"` (ResNet-50, fine-tuned), `"B"` (linear probe on frozen CLIP ViT-L/14) or `"C"` (CLIP ViT-L/14 + LoRA). The default is `"C"`.
- **logit**: the model's raw output. Higher means "more fake". 0 is the usual decision point.
- **prob**: the sigmoid of the logit, between 0 and 1. `prob > 0.5` is the same as `logit > 0`.
- **t_95, t_99**: two decision thresholds per model, given as logits. They were set on 2,000 real
  holdout photos only: 95% (99%) of those photos have a logit below t_95 (t_99). So a verdict at
  t_95 calls about 5% of real photos fake.
- **verdict**: `"real"` or `"fake"`.
  - `verdict_at_05` is `"fake"` when `logit > 0`.
  - `verdict_at_t95` is `"fake"` when `logit > t_95`.
- **generator**: where an image comes from. The 8 test generators are `midjourney`, `sdv14`,
  `sdv15`, `adm`, `glide`, `wukong`, `vqdm`, `biggan`. The extra test images use `Chatgpt` and `Gemini`.

## Errors

Every error is JSON of the form `{"detail": "a sentence that says what is wrong"}`.

| Status | When |
|---|---|
| 400 | a field is missing or has a value that is not allowed (for example `models=D`). Also a model that is not loaded on this server (its checkpoint file is missing there): the `detail` names the model |
| 404 | unknown `gallery_id`, figure name or `image_id` (also an `image_id` that has expired) |
| 411 | an upload without a `Content-Length` header (browsers always send it) |
| 413 | the uploaded file is larger than 20 MB |
| 415 | the uploaded file is not an image we can read (allowed: JPEG, PNG, WebP, BMP). For a `.heic` or `.heif` file (iPhone photos) the `detail` is exactly `HEIC not supported, export as JPEG` |

The server never answers 502, 503 or 504 itself. The frontend reads these three (they come from a
proxy when nothing listens on port 8000) and a failed connection as "the backend is down".

---

## GET /api/health

Is the server up, on which device, and which models are loaded.

```json
{
  "status": "ok",
  "device": "cuda",
  "models_loaded": ["A", "B", "C"],
  "gpu_memory_mb": 2860
}
```

- `device`: `"cuda"` (GPU) or `"cpu"`. On a CPU everything works but is much slower
  (a heatmap of Model B or C takes minutes).
- `models_loaded`: the models that can be used in `/api/predict` and `/api/heatmap`. On a computer
  without the checkpoint files (they are not in git) the list is shorter or empty, and asking for a
  model that is not in it gives 400 with a `detail` that names the model.
- `gpu_memory_mb`: GPU memory the server holds, in MB. `null` on a CPU. On our laptop it is 2860.

---

## POST /api/predict

Runs one image through one or more models. The image is either uploaded or picked from the gallery.

**Request, form 1: upload** (`multipart/form-data`)

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | the image file: JPEG, PNG, WebP or BMP, at most 20 MB. HEIC/HEIF is refused with 415 (see Errors) |
| `models` | no | letters separated by commas, for example `A,B,C`. Default `C`. |

**Request, form 2: gallery image** (`application/json`)

```json
{"gallery_id": "midjourney_fake_1", "models": "A,B,C"}
```

`models` is optional here too (default `"C"`).

**Response**

```json
{
  "image_id": "g-midjourney_fake_1",
  "width": 1024,
  "height": 1024,
  "time_ms": 81.3,
  "results": [
    {"model": "A", "logit": -2.207031, "prob": 0.099121, "t_95": -4.097265, "t_99": 0.524282,
     "verdict_at_05": "real", "verdict_at_t95": "fake"},
    {"model": "B", "logit": 6.547508, "prob": 0.998568, "t_95": -0.870976, "t_99": 1.910647,
     "verdict_at_05": "fake", "verdict_at_t95": "fake"},
    {"model": "C", "logit": -2.857422, "prob": 0.054299, "t_95": -7.589453, "t_99": -6.366875,
     "verdict_at_05": "real", "verdict_at_t95": "fake"}
  ]
}
```

(The example is a real Midjourney image from the test set, with its saved logits and the real
thresholds of the three models. `time_ms` is a typical value on our laptop GPU.)

- `image_id`: pass it to `/api/heatmap`. Treat it as an opaque string.
  - An upload gets a new random id (it starts with `u-`). The server keeps the last 16 uploaded
    images in memory and nothing on disk. An older id expires: `/api/heatmap` then answers 404 and
    the frontend should send the image to `/api/predict` again.
  - A gallery image always gets `g-` + its gallery id, and never expires.
- `width`, `height`: size of the image in pixels, as a browser shows it (a phone photo that is
  stored rotated is turned upright first).
- `time_ms`: server time for the whole request, in milliseconds.
- `results`: one entry per requested model, always in the order A, B, C (whatever the order in `models`).
- Note for the display: `prob` can be very small for Model C even when the verdict at t_95 is
  "fake" (Model C's t_95 is a logit of -7.59, a prob of 0.0005). Show the verdict, not only the prob.

---

## POST /api/heatmap

The occlusion heatmap of one image for one model: which parts of the image push the model towards
"fake". It takes about 2.4 seconds for Model B or C on our laptop GPU and about 0.3 seconds for
Model A, so show a spinner.

**Request** (`application/json`)

```json
{"image_id": "g-midjourney_fake_1", "model": "C"}
```

`model` is optional (default `"C"`). `image_id` comes from `/api/predict`.

**Response**

```json
{
  "image_id": "g-midjourney_fake_1",
  "model": "C",
  "grid": [
    [-1.411, -0.812, -0.581, -0.808, -0.280, 0.145, 0.115, -0.094, -0.613, -0.793, -0.531, -0.727, -0.898, -0.642, -0.817, -1.157],
    [-1.034, -0.655, -0.592, -0.812, -0.267, 0.283, 0.336, -0.042, -0.740, -0.692, -0.213, -0.508, -0.735, -0.466, -0.603, -0.878],
    [-0.930, -0.795, -0.695, -0.746, -0.313, 0.229, 0.131, -0.377, -0.925, -0.726, -0.016, -0.202, -0.614, -0.391, -0.530, -0.837],
    [-1.602, -1.653, -1.326, -0.955, -0.596, -0.290, -0.626, -0.773, -0.766, -0.732, -0.256, -0.291, -0.811, -0.678, -0.796, -1.212],
    [-1.389, -1.822, -1.854, -1.186, -0.509, -0.299, -0.670, -0.458, -0.213, -0.174, -0.136, -0.640, -1.109, -0.813, -0.734, -1.055],
    [-0.622, -1.029, -1.220, -0.875, -0.392, -0.008, -0.010, 0.119, 0.159, 0.096, -0.039, -0.719, -1.168, -0.893, -0.752, -0.848],
    [-0.539, -0.463, -0.301, -0.365, -0.372, 0.039, 0.403, 0.376, 0.136, -0.182, -0.258, -0.554, -0.896, -0.846, -0.949, -1.022],
    [-0.492, -0.201, 0.066, 0.026, 0.136, 0.284, 0.332, 0.272, 0.207, 0.106, 0.188, -0.038, -0.589, -0.645, -0.710, -0.843],
    [-0.320, -0.139, 0.061, 0.102, 0.433, 0.503, 0.198, 0.284, 0.694, 0.899, 0.903, 0.595, -0.199, -0.376, -0.316, -0.506],
    [-0.387, -0.313, -0.316, -0.304, 0.180, 0.339, 0.233, 0.581, 0.955, 1.115, 0.851, 0.406, -0.117, -0.220, -0.185, -0.392],
    [-0.702, -0.478, -0.466, -0.619, -0.200, 0.122, 0.319, 0.509, 0.462, 0.648, 0.406, -0.202, -0.667, -0.721, -0.597, -0.703],
    [-0.740, -0.559, -0.379, -0.427, -0.164, 0.216, 0.331, 0.299, 0.122, 0.319, 0.181, -0.629, -1.272, -1.227, -0.999, -1.084],
    [-0.275, -0.465, -0.437, -0.204, 0.009, 0.347, 0.466, 0.532, 0.500, 0.516, 0.354, -0.493, -1.174, -0.893, -0.631, -0.780],
    [-0.331, -0.773, -0.928, -0.515, -0.206, 0.192, 0.469, 0.542, 0.573, 0.654, 0.512, -0.096, -0.498, -0.255, -0.232, -0.450],
    [-1.704, -1.960, -2.017, -1.581, -1.115, -0.719, -0.387, -0.246, -0.387, -0.217, -0.347, -0.817, -0.709, -0.679, -1.114, -1.415],
    [-2.709, -2.692, -2.608, -2.282, -1.794, -1.443, -1.093, -0.848, -1.100, -0.997, -1.165, -1.601, -1.250, -1.315, -2.006, -2.383]
  ],
  "crop_box": [0, 0, 1024, 1024],
  "overlay_png_base64": "iVBORw0KGgoAAAANSUhEUgAAAcAAAAHACAIAAAC...",
  "time_ms": 2423.0
}
```

(The grid is the real saved map of this image for Model C. The base64 string is cut short here;
`time_ms` is a typical value on our laptop GPU.)

- `grid`: 16 rows of 16 numbers. `grid[0][0]` is the top-left cell, `grid[0][15]` the top-right one.
  A cell's value is how far the fake logit falls when that cell is hidden by a gray patch
  (the mean over the patches that covered it). **Positive = this part makes the image look more
  fake to the model. Negative = hiding it makes the image look more fake.** Values near 0 = no effect.
- `crop_box`: `[x0, y0, x1, y1]`, the square of the image that the model saw, in pixels of the
  original image (after a rotated phone photo is turned upright; the same pixels as `width` and
  `height` of `/api/predict`). `(x0, y0)` is the top-left corner, `(x1, y1)` the bottom-right one;
  whole numbers. The grid and the overlay picture cover exactly this square: each grid cell is
  1/16 of the box per side. The box depends on the model:
  - Models B and C: the shorter side is resized to 224 pixels and the central 224 x 224 square is
    cut out. So the box is the largest centered square of the image. Example image
    (1024 x 1024): `[0, 0, 1024, 1024]`. A photo of 1500 x 1000: `[250, 0, 1250, 1000]`.
  - Model A: the shorter side is resized to 256 pixels and the central 224 x 224 square is cut
    out. So the box is a centered square with 87.5% of the shorter side. Example image
    (1024 x 1024): `[64, 64, 960, 960]`. A photo of 1500 x 1000: `[312, 62, 1188, 938]`.
- `overlay_png_base64`: a PNG picture (448 x 448 pixels, about 150 to 200 KB) of the `crop_box` square with the heatmap drawn on
  top, as base64 without a `data:` prefix. Use it as
  `<img src={"data:image/png;base64," + overlay_png_base64}>`. The frontend can show this picture
  as it is, or draw its own overlay from `grid` and `crop_box`.
  How the picture is drawn (the same way as the heatmap figures of our report): a pale gray copy of
  the image, and on it one colour (orange) that is stronger where the map is higher. Only positive
  values are drawn, scaled so that the highest cell of this image has the full colour. If no cell
  is positive, the picture is only the gray image.
- 404 if the `image_id` is unknown or has expired.

---

## GET /api/gallery

The example images the user can pick instead of uploading: 2 real and 2 fake test images of each
of the 8 generators (32 images, always the same ones), then the 50 ChatGPT and the 50 Gemini
images of our extra test set (132 entries in all).

```json
[
  {"id": "midjourney_real_1", "generator": "midjourney", "label": "real", "source": "genimage",
   "thumb_url": "/api/gallery/midjourney_real_1/thumb", "image_url": "/api/gallery/midjourney_real_1/image"},
  {"id": "midjourney_real_2", "generator": "midjourney", "label": "real", "source": "genimage",
   "thumb_url": "/api/gallery/midjourney_real_2/thumb", "image_url": "/api/gallery/midjourney_real_2/image"},
  {"id": "midjourney_fake_1", "generator": "midjourney", "label": "fake", "source": "genimage",
   "thumb_url": "/api/gallery/midjourney_fake_1/thumb", "image_url": "/api/gallery/midjourney_fake_1/image"},
  {"id": "midjourney_fake_2", "generator": "midjourney", "label": "fake", "source": "genimage",
   "thumb_url": "/api/gallery/midjourney_fake_2/thumb", "image_url": "/api/gallery/midjourney_fake_2/image"},
  {"id": "chatgpt_01", "generator": "Chatgpt", "label": "fake", "source": "extra_test",
   "thumb_url": "/api/gallery/chatgpt_01/thumb", "image_url": "/api/gallery/chatgpt_01/image"},
  {"id": "gemini_01", "generator": "Gemini", "label": "fake", "source": "extra_test",
   "thumb_url": "/api/gallery/gemini_01/thumb", "image_url": "/api/gallery/gemini_01/image"}
]
```

(Shortened: the real list has 132 entries. On a computer without the `dataset` folder only the 100
extra images are listed, because the test images are not in git.)

- `id`: `<generator>_<real|fake>_<1|2>` for the test images, `chatgpt_01` to `chatgpt_50` and
  `gemini_01` to `gemini_50` for the extra images. Send it as `gallery_id` to `/api/predict`.
- `label`: the true answer, `"real"` or `"fake"`.
- `source`: `"genimage"` (the test set of our experiments) or `"extra_test"` (images we made with newer tools).
- Order: the 8 generators in the order given above, each with its 2 real then its 2 fake images;
  then Chatgpt 01 to 50; then Gemini 01 to 50.
- `thumb_url`, `image_url`: paths on this server (add the base URL in development).

## GET /api/gallery/{id}/image

The image file itself, in its original format (`image/png`, `image/jpeg`, ...). 404 for an unknown id.

## GET /api/gallery/{id}/thumb

A small JPEG of the image (`image/jpeg`, longer side 256 pixels). 404 for an unknown id.

---

## GET /api/results

The result tables and figures of the project, read from `results/tables/*.csv` and
`results/figures_report/` at the time of the request.

```json
{
  "tables": {
    "T1": {"caption": "Table T1. File-format shortcut: ...", "columns": ["Model", "Metric", "midjourney", "..."], "rows": [["B on orig", "accuracy (%)", 85.5, "..."]]},
    "T2": {
      "caption": "Table T2. Cross-generator accuracy (%) (threshold 0.5) of all models, trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each). ...",
      "columns": ["Model", "midjourney", "sdv14", "sdv15", "adm", "glide", "wukong", "vqdm", "biggan", "mean", "mean w/o biggan"],
      "rows": [
        ["A: ResNet-50, fine-tuned", 66.2, 99.1, 98.7, 49.5, 50.3, 97.0, 49.5, 49.4, 70.0, 72.9],
        ["B: linear probe on frozen CLIP (UnivFD-style)", 85.5, 97.2, 97.0, 59.6, 79.9, 90.8, 56.5, 56.5, 77.9, 80.9],
        ["C: CLIP ViT-L/14 + LoRA", 65.5, 100.0, 99.8, 50.0, 50.3, 99.8, 50.6, 50.0, 70.7, 73.7],
        ["UnivFD (published)", 71.6, 83.5, 84.8, 53.4, 75.3, 73.5, 55.1, null, null, 71.0]
      ]
    },
    "T5": {"caption": "Table T5. Threshold analysis. ...", "columns": ["Part", "Model", "t_95 (logit)", "..."], "rows": [["Accuracy at t_95", "C: CLIP ViT-L/14 + LoRA", null, "..."]]},
    "T6": {"caption": "Table T6. Deletion test of the heatmaps ...", "columns": ["Part", "Model", "Map", "..."], "rows": [["...", "A", "occlusion", "..."]]}
  },
  "figures": [
    {"name": "modelC_clip_lora_accuracy_per_generator.png",
     "url": "/api/results/figures/modelC_clip_lora_accuracy_per_generator.png",
     "caption": "C: CLIP ViT-L/14 + LoRA. Accuracy per generator (threshold 0.5)."},
    {"name": "modelC_clip_lora_heatmap_examples.png",
     "url": "/api/results/figures/modelC_clip_lora_heatmap_examples.png",
     "caption": "C: CLIP ViT-L/14 + LoRA. Example heatmaps: Grad-CAM, occlusion and attention rollout."}
  ]
}
```

(Shortened: captions are cut with "...", T2 has 10 rows, and there are 18 figures.)

- `tables`: always the four keys `T1`, `T2`, `T5`, `T6`.
  - `caption`: the full caption text of the table (long; it explains the columns).
  - `columns`: the column names. `rows`: one list per row, in the order of `columns`.
  - A cell is a number where the table has a number, a string where it has text, and `null`
    where it is empty.
  - T5 and T6 are several small tables in one: their first column `Part` says which part a
    row belongs to. Group the rows by `Part` to show them. Columns that a part does not use are `null`.
- `figures`: every PNG in `results/figures_report/`. `name` is the file name. `caption` is a short
  text made from the file name: the model, then what the figure shows.

## GET /api/results/figures/{name}

The figure file (`image/png`). `name` is a `name` from `/api/results`. 404 for an unknown name.

---

## GET /api/about

The numbers of the "How it works" page. The shape is the one the frontend wrote down in
`app/frontend/README.md` (section "API: /api/about shape"); that file has the table of all fields
with their meaning. The sentences live in the frontend, the API supplies the numbers.

Every number is read from the project's result files or measured when the request comes in
(tables T1, T3, T5 and T6, the split and index files, the saved holdout logits, `results/FINDINGS.md`).
A number whose source is missing on the server is left out of the answer; the page should then
leave it out too. Percentages are in % (81.2, not 0.812).

The real answer of the server:

```json
{
  "task": {
    "question": "Is this image a real photo, or was it made by an image generator?",
    "train_generator": "sdv14",
    "n_test_generators": 8,
    "n_unseen_generators": 7
  },
  "data": {
    "source": "GenImage",
    "real_source": "ImageNet photos",
    "train_real": 18000,
    "train_fake": 18000,
    "holdout_real": 2000,
    "holdout_fake": 2000,
    "test_real_per_generator": 1000,
    "test_fake_per_generator": 1000,
    "generators": [
      {"id": "midjourney", "name": "Midjourney", "resolution_px": 1024},
      {"id": "sdv14", "name": "Stable Diffusion v1.4", "resolution_px": 512},
      {"id": "sdv15", "name": "Stable Diffusion v1.5", "resolution_px": 512},
      {"id": "adm", "name": "ADM", "resolution_px": 256},
      {"id": "glide", "name": "GLIDE", "resolution_px": 256},
      {"id": "wukong", "name": "Wukong", "resolution_px": 512},
      {"id": "vqdm", "name": "VQDM", "resolution_px": 256},
      {"id": "biggan", "name": "BigGAN", "resolution_px": 128}
    ]
  },
  "jpeg_protocol": {
    "quality": 95,
    "real_format": "JPEG",
    "fake_format": "PNG",
    "model": "B",
    "mean_acc_orig": 82.3,
    "mean_acc_jpeg": 77.9,
    "largest_drop": {"generator": "biggan", "points": 15.4}
  },
  "models": [
    {
      "id": "A",
      "name": "A: ResNet-50, fine-tuned",
      "short_name": "A · ResNet-50",
      "input": "pixels",
      "in_demo": true,
      "unseen_acc_05": 65.8,
      "unseen_acc_t95": 66.8,
      "mean_ap": 73.4
    },
    {
      "id": "B",
      "name": "B: linear probe on frozen CLIP (UnivFD-style)",
      "short_name": "B · Frozen CLIP",
      "input": "CLIP features",
      "in_demo": true,
      "unseen_acc_05": 75.1,
      "unseen_acc_t95": 77.3,
      "mean_ap": 88.4
    },
    {
      "id": "C",
      "name": "C: CLIP ViT-L/14 + LoRA",
      "short_name": "C · CLIP + LoRA",
      "input": "pixels",
      "in_demo": true,
      "unseen_acc_05": 66.6,
      "unseen_acc_t95": 81.2,
      "mean_ap": 92.0
    },
    {
      "id": "D",
      "name": "D v2: CausalCLIP as in the paper (faithful)",
      "short_name": "D · CausalCLIP",
      "input": "CLIP features",
      "in_demo": false,
      "unseen_acc_05": 74.7,
      "unseen_acc_t95": 76.8,
      "mean_ap": 86.9
    }
  ],
  "threshold": {
    "model": "C",
    "real_holdout_images": 2000,
    "percentile": 95,
    "t_95_logit": -7.59,
    "real_median_logit": -8.96,
    "unseen_acc_at_05": 66.6,
    "unseen_acc_at_t95": 81.2,
    "fpr_on_real_test_mean_unseen7": 4.6,
    "tpr_at_5fpr_unseen": 68.2
  },
  "heatmap": {
    "method": "occlusion",
    "grid": 16,
    "patch_px": 28,
    "positions": 225,
    "seconds_per_image": 2.4,
    "passes_deletion_test": ["A", "C"],
    "gradcam_passes": false,
    "rollout_passes": false,
    "rollout_rank_corr_b_vs_c": 1.0,
    "flips_at_30pct": {"A": 14.5, "B": 14.2, "C": 9.8}
  },
  "limits": {
    "hard_generators": [{"id": "adm", "acc_t95": 54.2}, {"id": "vqdm", "acc_t95": 62.4}],
    "real_photos_source": "ImageNet",
    "seeds": 1,
    "noise_points": 2.0,
    "robustness_tested": false
  }
}
```

How the backend fills the fields where the frontend's table leaves room:

- `data.generators[].resolution_px`: measured on the first 20 fake test images of each generator.
  Left out on a server without the `dataset` folder.
- `models[].name`: the full label of the model as in the project's tables (for example
  `"B: linear probe on frozen CLIP (UnivFD-style)"`), so it can be matched with the `Model` column of
  T2 and T5. `models[].short_name` is the name for the screen: `"A · ResNet-50"`, `"B · Frozen CLIP"`,
  `"C · CLIP + LoRA"`, `"D · CausalCLIP"` (the dot is the character U+00B7).
  `models[].in_demo` is true for the models that are loaded on this server.
- `threshold.fpr_on_real_test_mean_unseen7`: the share of real test images called fake at t_95, as the
  mean over the 7 unseen generators (table T5, column "mean unseen (7)"), like the other headline
  numbers of this section. 4.6 for Model C. **This key replaces `fpr_on_real_test_mean`** of the
  frontend's first table; the old key is no longer sent.
- `threshold.t_95_logit` and `threshold.real_median_logit`: rounded to two decimals.
- `heatmap.seconds_per_image`: measured on this server, the mean time of the last heatmaps of Model C
  (the first one is made when the server starts). Left out on a CPU until a heatmap has been made.
- `heatmap.passes_deletion_test`: the models for which occlusion beats the best control in the main
  deletion test (detected fakes, blur fill). `gradcam_passes` and `rollout_passes` are true if that
  method beats the best control for at least one model in the same test.
- `limits.hard_generators`: the test generators on which Model C's accuracy at t_95 is below 65%.
- `limits.noise_points` and `limits.robustness_tested`: read from `results/FINDINGS.md` (the note on
  noise at the top, and the state of finding F10).
