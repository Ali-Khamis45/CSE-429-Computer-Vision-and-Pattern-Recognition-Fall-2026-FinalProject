# Screenshots of the web app

Four pages of the app, 1920 x 1080 pixels, taken on 2026-12-19 from the real app (backend on the
RTX 3060 Laptop, built frontend, no mock data). For the report and the poster.

| File | Page | What it shows |
|---|---|---|
| `app_detect.png` | Detect | Gallery image `midjourney_fake_1` (a Midjourney image of the test set), Model C: logit -2.87, "AI-generated" at t_95, "Real" at 0.5, with the occlusion heatmap on |
| `app_compare.png` | Compare | The same image with Models A, B and C side by side (logits -2.21, +6.54, -2.87) |
| `app_results.png` | Results | The top of the page: table T1 |
| `app_how_it_works.png` | How it works | The top of the page: steps 1 and 2 |

How they were made: start the app (`run_app.bat`), then for each page

```
chrome --headless=new --window-size=1920,1080 --force-device-scale-factor=1 --hide-scrollbars --virtual-time-budget=20000 --screenshot=<file> <address>
```

with the addresses `http://localhost:8000/#/?img=midjourney_fake_1&hm=1`,
`http://localhost:8000/#/compare?img=midjourney_fake_1`, `http://localhost:8000/#/results` and
`http://localhost:8000/#/about`.

The numbers on the pages come from the backend: the logits are the app's own answers (they agree with
the saved logits of the runs, see `results/EXPERIMENTS_LOG.md`, entry of 2026-12-19 on the web app), and
the tables are `results/tables/`. `scripts/make_report.py` does not touch this folder.
