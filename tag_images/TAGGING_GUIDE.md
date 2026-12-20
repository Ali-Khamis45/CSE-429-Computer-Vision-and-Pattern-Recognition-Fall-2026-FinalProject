# Tagging guide

Two folders, each with 60 images and one sheet:

- `extra/001.jpg` ... `extra/060.jpg` and `extra/blank.csv`
- `genimage/001.jpg` ... `genimage/060.jpg` and `genimage/blank.csv`

The number in the file name is the `row` in that folder's `blank.csv`. The column `kind` says whether the image is a real photo (`real`) or an AI-generated image (`fake`). Look at each image on its own and tag what you see.

## Rules

- Put `1` in a tag column if the tag clearly applies. Leave it empty otherwise (also when unsure).
- Several tags per image are allowed. No tag at all is fine.
- Real rows use only the `real_` columns; fake rows use only the `fake_` columns. Leave the other group empty.
- Set `reviewed` to `1` for every row you have looked at.
- Do not change `row` or `kind`, and do not add, remove or rename columns. Rows may be in any order.
- Image size and shape differ between images; they are not a tag.
- Save the filled sheet as `filled.csv` in the same folder (keep `blank.csv` unchanged).

## Tags for real photos (`kind` = real)

| Column | Applies when |
|---|---|
| `real_black_and_white` | The photo is greyscale or close to it (a single tint such as sepia counts). |
| `real_filter_or_edit` | The photo has a visibly edited look: faded or shifted colours, a strong vignette, an added frame or border, heavy HDR, or strong over-saturation or sharpening (black-and-white alone does not count here). |
| `real_studio_or_product` | A posed studio or product shot: the subject on a plain or seamless background with controlled lighting. |
| `real_close_up_or_pattern` | A close-up or macro where the subject fills the frame, often with a blurred background, or an image that is mostly a repeating texture or pattern. |
| `real_night_or_low_light` | Taken at night or in dim light: dark overall, visible noise, or lit mainly by artificial lights. |
| `real_text_or_document` | Readable text is a main part of the image (a sign, page, screen, poster or label). |
| `real_other` | Something clearly unusual about the photo that none of the tags above covers. |

## Tags for AI-generated images (`kind` = fake)

| Column | Applies when |
|---|---|
| `fake_illustration_or_art` | The image looks like a drawing, painting, 3D render or cartoon rather than a photo. |
| `fake_smooth_or_low_detail` | It looks like a photo, but surfaces are overly smooth, waxy or blurry and fine texture is missing. |
| `fake_visible_artifacts` | Clear generation errors: malformed or merged objects, extra or missing parts, wrong anatomy, warped geometry or garbled patterns. |
| `fake_faces` | A human face is clearly visible. |
| `fake_text_in_image` | Letters or text-like marks appear, readable or garbled. |
| `fake_other` | Something clearly unusual about the image that none of the tags above covers. |
