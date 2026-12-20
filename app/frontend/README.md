# Frontend (React + Vite)

The web app of the demo: Detect, Compare, Results, How it works and the Sample library. It talks
only to the backend in `app/backend/` through `/api`. Fully offline: no CDNs, the fonts
(Instrument Serif, IBM Plex Sans, IBM Plex Mono) are bundled with `@fontsource`.

The look: seven colours and three typefaces, all listed in `src/styles/tokens.css`. Teal means
"real" and the things you can click; the warm colour is used only for an "AI-generated" verdict
and for the heatmap. Screenshots of every page at 1920 x 1080 and 1366 x 768 are in `screenshots/`.

## Run the dev server

Needs Node 20.19 or newer (tested with Node 22). From `app/frontend/`:

```
npm install        # once
npm run dev        # http://localhost:5173
```

`VITE_USE_MOCK` in `.env` chooses who answers `/api`:

| Setting | What happens |
|---|---|
| `VITE_USE_MOCK=true` | The dev server answers `/api` itself with fake responses that follow the API contract. The bottom of the sidebar says **MOCK DATA**. |
| `VITE_USE_MOCK=false` | The dev server forwards `/api` to the backend at `BACKEND_URL` (default `http://localhost:8000`). |

To switch without editing `.env`, put the line in `.env.local` (not in git), or in PowerShell:

```
$env:VITE_USE_MOCK = 'false'; npm run dev
```

The mock exists only in `npm run dev`. It reads the real report tables from `results/tables/`
and the real figures from `results/figures_report/`. The gallery pictures and all predictions and
heatmaps are fake. `MOCK_SCENARIO` in `.env` rehearses states: `ok`, `cpu` (no GPU), `down`
(every call fails like a stopped backend), `slow` (1.5 s extra per call).

## Build

```
npm run build      # writes app/frontend/dist (not in git)
npm run preview    # optional: serves dist on http://localhost:4173, /api forwarded to BACKEND_URL
```

In production the backend serves `dist/`. Routes are hash routes (`/#/compare`), so the backend
only needs to serve `dist/index.html` at `/` and the files in `dist/assets/`.

## Demo tips

- `#/?img=<gallery id>` opens a gallery image on Detect (the heatmap starts by itself after the
  prediction), `#/compare?img=<id>` opens it on Compare. Bookmark the examples you want to show.
  The Sample library (`#/library`) lists every gallery image; the switch at its top chooses whether
  a picked image opens on Detect or on Compare.
- The app polls `/api/health` every 10 s (every 3 s while the backend is down). While the backend
  answers, the bottom of the sidebar is empty. **MOCK DATA** there means the answers are fake (dev
  server with `VITE_USE_MOCK=true`).
- If the backend stops, the page says so at once (a dark block at the bottom of the sidebar says "Backend offline", and the page shows "Can't reach the backend"), also for a
  gallery image picked while it is down. When `/api/health` answers again, the page redoes what
  failed by itself (prediction, heatmap, gallery, tables): no need to click "Try again".
- Paste works anywhere on Detect and Compare (`Ctrl+V`), for example a screenshot.

## Troubleshooting

| Symptom | Cause |
|---|---|
| "Can't reach the backend" and "Backend offline" in the sidebar | The backend is not running on `BACKEND_URL`, or `VITE_USE_MOCK=false` was set before it started. Start it; the page recovers by itself within a few seconds. |
| Port 5173 is already in use | Another dev server is running; the port is fixed (`strictPort`) so the proxy and bookmarks stay valid. |
| The sidebar says MOCK DATA during the demo | `VITE_USE_MOCK=true` in `.env` or `.env.local`; set it to `false` and restart `npm run dev`, or use the build served by the backend. |

## What the frontend expects from the backend

The contract is the one agreed for the project. Points the frontend relies on, beyond it:

- **Errors** come as a status code, with `{"detail": "..."}` where possible (FastAPI style).
  `413` = file too large (limit 20 MB), `415` = unsupported format; for HEIC/HEIF the `detail`
  should contain "HEIC" or "HEIF". `502`/`503`/`504` and network failures show "backend offline".
  The frontend also checks size and format before uploading (JPEG, PNG, WebP, BMP; `.heic`/`.heif`
  get the iPhone message).
- **`POST /api/heatmap`** returns `crop_box: [x0, y0, x1, y1]`, the square the model saw, in
  original image pixels. The 16 x 16 `grid` (row-major, `grid[row][col]`, row 0 at the top) is
  drawn inside that box. Values are occlusion drops of the fake logit: positive = hiding that cell
  makes the image look less fake. The frontend shows the positive part, scaled by the largest value.
  `overlay_png_base64` is used only if `grid` is missing. A heatmap answer without `crop_box` is
  treated as an error (the frontend never guesses the crop).
- **`width` and `height`** in the `/api/predict` answer are the pixel size of the image as the browser
  shows it, and `crop_box` uses the same pixels. Browsers apply the EXIF orientation of phone photos,
  so the backend should too (`PIL.ImageOps.exif_transpose`) before measuring and cropping; otherwise
  the heatmap of a rotated photo lands in the wrong place.
- **`GET /api/results`** tables: `columns` is a list of names, `rows` a list of lists in the same
  order (lists of objects keyed by column also work). Empty cells are `null`. Numbers can be numbers
  or strings; strings are shown as they are. If the first column is `Part` (T5, T6), rows are grouped
  by it and columns that are empty in a whole group are hidden. The page shows one part at a time;
  the numbered list above the table switches between them. The chart in step 5 of "How it works"
  reads Model C's rows of the parts "Accuracy at the usual threshold 0.5 ..." and "Accuracy at t_95"
  of T5; if they are missing, the chart is left out.

## API: /api/about shape

`GET /api/about` feeds the seven sections of "How it works". The sentences live in the frontend;
the API supplies every number. Any field can be missing: the page then leaves that number out.
Percentages are in % (81.2, not 0.812).

| Section | Field | Type | Meaning |
|---|---|---|---|
| 1 Task | `task.question` | string | The question the detector answers |
| | `task.train_generator` | string | Id of the training generator (a `data.generators[].id`) |
| | `task.n_test_generators` | int | Generators in the test set |
| | `task.n_unseen_generators` | int | Test generators never seen in training |
| 2 Data | `data.source` | string | Dataset name |
| | `data.real_source` | string | Where the real images come from (`"ImageNet photos"`): shown as "real photos from ImageNet" (a trailing "photos" is dropped) |
| | `data.train_real`, `data.train_fake` | int | Training images |
| | `data.holdout_real`, `data.holdout_fake` | int | Holdout images (epoch choice, threshold) |
| | `data.test_real_per_generator`, `data.test_fake_per_generator` | int | Test images per generator |
| | `data.generators[]` | `{id, name, resolution_px}` | All test generators, in table order |
| 3 JPEG protocol | `jpeg_protocol.quality` | int | JPEG quality every image is re-encoded to |
| | `jpeg_protocol.real_format`, `jpeg_protocol.fake_format` | string | File formats in the raw dataset |
| | `jpeg_protocol.model` | string | Model of the shortcut comparison (T1) |
| | `jpeg_protocol.mean_acc_orig`, `jpeg_protocol.mean_acc_jpeg` | number | Its mean accuracy without and with the JPEG step |
| | `jpeg_protocol.largest_drop` | `{generator, points}` | The generator that lost most |
| 4 Models | `models[]` | object | One entry per model, A to D |
| | `models[].id` | string | `"A"` |
| | `models[].name` | string | Full label as in the project's tables (`"B: linear probe on frozen CLIP (UnivFD-style)"`): used in tables |
| | `models[].short_name` | string | Name for the screen (`"C · CLIP + LoRA"`, the dot is U+00B7): used in sentences, in the Compare rows and under the Detect result |
| | `models[].input` | string | `"pixels"` or `"CLIP features"` |
| | `models[].in_demo` | bool | Loaded in this demo |
| | `models[].unseen_acc_05`, `.unseen_acc_t95` | number | Mean accuracy on the unseen generators at 0.5 and at t_95 |
| | `models[].mean_ap` | number | Mean average precision over all test generators |
| 5 Threshold | `threshold.model` | string | Model of the demo verdict |
| | `threshold.real_holdout_images` | int | Real images the threshold is set from |
| | `threshold.percentile` | int | 95 |
| | `threshold.t_95_logit` | number | The threshold, as a logit |
| | `threshold.real_median_logit` | number | Where real photos sit |
| | `threshold.unseen_acc_at_05`, `threshold.unseen_acc_at_t95` | number | Unseen accuracy before and after |
| | `threshold.fpr_on_real_test_mean_unseen7` | number | Share of real test images called fake at t_95, mean over the 7 unseen generators (T5, "mean unseen (7)") |
| | `threshold.tpr_at_5fpr_unseen` | number | Fakes caught at 5% false alarms, unseen generators |
| 6 Heatmap | `heatmap.method` | string | `"occlusion"` |
| | `heatmap.grid`, `.patch_px`, `.positions` | int | 16, 28, 225 |
| | `heatmap.seconds_per_image` | number | Measured time per map |
| | `heatmap.passes_deletion_test` | string[] | Models where occlusion beats the best control |
| | `heatmap.gradcam_passes`, `heatmap.rollout_passes` | bool | Result of the same test (main test, blur fill) |
| | `heatmap.rollout_rank_corr_b_vs_c` | number | Rank correlation of rollout maps, Model B vs Model C |
| | `heatmap.flips_at_30pct` | `{A, B, C}` | % of detected fakes whose verdict flips after deleting the top 30% of cells |
| 7 Limits | `limits.hard_generators[]` | `{id, acc_t95}` | Generators still near chance for the demo model |
| | `limits.real_photos_source` | string | All real images come from here |
| | `limits.seeds` | int | Training runs per model |
| | `limits.noise_points` | number | Accuracy difference per generator that is noise |
| | `limits.robustness_tested` | bool | Whether test-time JPEG/blur/resize was tested |
| | `limits.size_test` | object | Size test of the demo model (table T9, finding F10). `real_to_train_size` and `real_to_smallest`: `{px, fpr_own, fpr_resized}`, % of real photos called AI-generated at their own size and after a resize to `px`. `fakes`: `{px, tpr_own, tpr_resized}`, % of fakes caught |
| | `limits.edited_photos` | object | Edited photos among the demo model's false alarms on COCO (table T8 and the tag sheet, finding F13): `photos`, `false_alarms`, `tagged_false_alarms`, `edited_false_alarms`, `tagged_other`, `edited_other` |

Example (the real answer of the backend, as in `docs/API.md` on the backend branch; the mock returns exactly this):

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
    "train_real": 18000, "train_fake": 18000,
    "holdout_real": 2000, "holdout_fake": 2000,
    "test_real_per_generator": 1000, "test_fake_per_generator": 1000,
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
    "real_format": "JPEG", "fake_format": "PNG",
    "model": "B",
    "mean_acc_orig": 82.3, "mean_acc_jpeg": 77.9,
    "largest_drop": {"generator": "biggan", "points": 15.4}
  },
  "models": [
    {"id": "A", "name": "A: ResNet-50, fine-tuned", "short_name": "A · ResNet-50",
     "input": "pixels", "in_demo": true,
     "unseen_acc_05": 65.8, "unseen_acc_t95": 66.8, "mean_ap": 73.4},
    {"id": "B", "name": "B: linear probe on frozen CLIP (UnivFD-style)", "short_name": "B · Frozen CLIP",
     "input": "CLIP features", "in_demo": true,
     "unseen_acc_05": 75.1, "unseen_acc_t95": 77.3, "mean_ap": 88.4},
    {"id": "C", "name": "C: CLIP ViT-L/14 + LoRA", "short_name": "C · CLIP + LoRA",
     "input": "pixels", "in_demo": true,
     "unseen_acc_05": 66.6, "unseen_acc_t95": 81.2, "mean_ap": 92.0},
    {"id": "D", "name": "D v2: CausalCLIP as in the paper (faithful)", "short_name": "D · CausalCLIP",
     "input": "CLIP features", "in_demo": false,
     "unseen_acc_05": 74.7, "unseen_acc_t95": 76.8, "mean_ap": 86.9}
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
    "grid": 16, "patch_px": 28, "positions": 225,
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
    "robustness_tested": true,
    "size_test": {
      "model": "C",
      "real_to_train_size": {"px": 512, "fpr_own": 4.3, "fpr_resized": 44.2},
      "real_to_smallest": {"px": 128, "fpr_own": 4.7, "fpr_resized": 20.8},
      "fakes": {"px": 375, "tpr_own": 67.0, "tpr_resized": 31.4}
    },
    "edited_photos": {
      "model": "C", "photos_source": "COCO", "photos": 200, "false_alarms": 23,
      "tagged_false_alarms": 23, "edited_false_alarms": 15, "tagged_other": 37, "edited_other": 1
    }
  }
}
```

### Honest about uncertain cases

Three things the screen adds on top of the API answer (constants in `src/lib/verdict.js`):

- **"Not sure".** If the logit is within 1 logit of the threshold in use (`UNSURE_BAND`), Detect and each
  Compare row read "Not sure" in the quiet text colour, and the sentence says so. On Compare the band is
  the short bar around the threshold tick. The band is a display choice, not a tuned value.
- **Small-image note.** An upload with a shorter side under 300 px (`SMALL_SIDE_PX`) gets one line under
  the verdict, linked to the size test on "How it works" (`#/about?at=size-test`).
- **Limits.** "How it works" step 7 shows the size test and the edited-photo false alarms from
  `limits.size_test` and `limits.edited_photos`.

Model D is CausalCLIP v2 (the faithful version, table T2 row "D v2"). `seconds_per_image` is
measured on the server (mean of the last heatmaps of Model C). Until `/api/about` answers, the
Compare cards and the Detect page show built-in screen names equal to the `short_name` values above.
