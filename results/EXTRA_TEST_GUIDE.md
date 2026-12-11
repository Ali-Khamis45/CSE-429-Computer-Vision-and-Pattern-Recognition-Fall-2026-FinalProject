# Extra test set: how to collect the images

This guide is for the two of us. It says which images to make and take, how to save them, and where to put them. Please follow it exactly: small differences in how a file is saved can change the result (finding F1 in `FINDINGS.md`).

## What we collect and why

The extra test set from the proposal: about 200 fake images from newer tools and about 200 real photos from our phones. None of these tools is in GenImage, and none of the photos is from ImageNet.

It answers two questions:
1. Do our detectors catch images from generators that are newer than everything in GenImage?
2. Does the threshold set from real images only (`t_95`, finding F11) still call only about 5% of real photos fake when the photos are not ImageNet photos? This is the main limit we wrote down for our headline result.

Target numbers:

| Folder | What | How many |
|---|---|---:|
| `Real` | our own phone photos, 4 per prompt | 200 |
| `FakeChatgpt` | ChatGPT images, 1 per prompt | 50 |
| `FakeDesigner` | Microsoft Designer images, 1 per prompt | 50 |
| `FakeGemini` | Gemini images, 1 per prompt | 50 |
| `FakeIdeogram` | Ideogram images, 1 per prompt | 50 |

Fewer is fine if a tool's free limit runs out. Write down what is missing; do not fill gaps with images from another tool.

## Folder structure

```
extra_test\
    Real\               our phone photos
    FakeChatgpt\        one folder per tool; the tool name is the part after "Fake"
    FakeDesigner\
    FakeGemini\
    FakeIdeogram\
    sources.csv         one line per fake image (template below)
```

`extra_test\` is in `.gitignore`. It is never uploaded to GitHub, because it holds our personal photos.

## The 50 prompts

Every prompt is "a photo of a ..." followed by an ImageNet class, because the fake images of GenImage were made the same way (GenImage paper, p. 3 of the arXiv PDF: the prompts follow the template "photo of class"). All 50 classes are things we can also photograph in Egypt, so the fake set and the real set show similar content.

Type the prompt exactly as written. Add nothing (no "realistic", no "4k", no style words).

| # | Prompt | ImageNet class |
|---:|---|---|
| 01 | a photo of a banana | banana |
| 02 | a photo of an orange | orange |
| 03 | a photo of a lemon | lemon |
| 04 | a photo of a strawberry | strawberry |
| 05 | a photo of a pomegranate | pomegranate |
| 06 | a photo of a bell pepper | bell pepper |
| 07 | a photo of a cucumber | cucumber |
| 08 | a photo of a cauliflower | cauliflower |
| 09 | a photo of a pizza | pizza |
| 10 | a photo of a cheeseburger | cheeseburger |
| 11 | a photo of a French loaf | French loaf |
| 12 | a photo of an espresso | espresso |
| 13 | a photo of a tabby cat | tabby |
| 14 | a photo of an Egyptian cat | Egyptian cat |
| 15 | a photo of a Persian cat | Persian cat |
| 16 | a photo of a German shepherd | German shepherd |
| 17 | a photo of an Arabian camel | Arabian camel |
| 18 | a photo of a hen | hen |
| 19 | a photo of a sports car | sports car |
| 20 | a photo of a taxi | cab |
| 21 | a photo of a minivan | minivan |
| 22 | a photo of a pickup truck | pickup |
| 23 | a photo of a minibus | minibus |
| 24 | a photo of a motor scooter | motor scooter |
| 25 | a photo of a mountain bike | mountain bike |
| 26 | a photo of a jeep | jeep |
| 27 | a photo of a coffee mug | coffee mug |
| 28 | a photo of a cup | cup |
| 29 | a photo of a teapot | teapot |
| 30 | a photo of a water bottle | water bottle |
| 31 | a photo of a backpack | backpack |
| 32 | a photo of an umbrella | umbrella |
| 33 | a photo of sunglasses | sunglasses |
| 34 | a photo of a running shoe | running shoe |
| 35 | a photo of a wall clock | wall clock |
| 36 | a photo of a laptop | laptop |
| 37 | a photo of a computer keyboard | computer keyboard |
| 38 | a photo of a mobile phone | cellular telephone |
| 39 | a photo of a remote control | remote control |
| 40 | a photo of a table lamp | table lamp |
| 41 | a photo of a folding chair | folding chair |
| 42 | a photo of a dining table | dining table |
| 43 | a photo of a refrigerator | refrigerator |
| 44 | a photo of an electric fan | electric fan |
| 45 | a photo of a mosque | mosque |
| 46 | a photo of a park bench | park bench |
| 47 | a photo of a traffic light | traffic light |
| 48 | a photo of a street sign | street sign |
| 49 | a photo of a fountain | fountain |
| 50 | a photo of a seashore | seashore |

The class names were checked against the list of the 1,000 ImageNet classes. Where the ImageNet name is unusual, the prompt uses the everyday word (taxi for "cab", mobile phone for "cellular telephone").

## Rules for the fake images

1. **One new chat or session per image**, the same prompt in every tool, the tool's default settings (default size, default style).
2. **Keep the first image the tool gives.** Do not regenerate until it looks good, and do not pick the best of several. If the tool shows several images at once, keep the first one (top left). Picking by eye would bias the test.
3. **Download with the tool's own download button.** Keep the file exactly as it arrives. PNG, JPG and WebP are all fine.
4. **Never take a screenshot** and never use "save image as" on a small preview. A screenshot is a new image with another size and another compression.
5. **Never send an image through WhatsApp, Telegram, Messenger or similar apps.** They compress the image again and remove its file information. Move files with a USB cable, or with Google Drive / OneDrive (upload the file itself), or as an e-mail attachment at "actual size".
6. **Do not edit**: no crop, no resize, no upscaling, no filter, no removal of a watermark or logo. If the tool puts a logo in a corner, leave it and write "logo" in the notes column.
7. **Rename only.** Renaming a file does not change it. Name: number and class, for example `FakeChatgpt\01_banana.png`, `FakeIdeogram\20_taxi.jpg`. Keep the ending the tool gave (`.png`, `.jpg`, `.webp`).
8. If a tool refuses a prompt or the free limit is reached, skip it and write that in our notes. Do not change the prompt.
9. Add a line to `sources.csv` straight after each download (template below).

## Rules for the real photos

1. **Our own photos, taken with the phone's normal camera app** in the normal photo mode. No portrait mode, no night mode, no filters, no beauty mode, no panorama, no digital zoom.
2. **Four photos per prompt, each of a different object or place** (four different cups, not one cup four times). Different rooms, light and backgrounds are good.
3. The object of the prompt is the main thing in the photo, as in an ordinary snapshot. Landscape or upright are both fine.
4. **No faces of people** and, where possible, no readable car plates or house numbers. Some photos may appear as examples in the report.
5. **Original files only**, moved with a USB cable or uploaded to Google Drive / OneDrive at original quality. No WhatsApp, no Telegram, no screenshots, no edits, no crops.
6. Quick check: an original phone photo is usually 1 MB or more and several thousand pixels wide. A file of a few hundred KB has probably been compressed by an app. Take it again from the phone.
7. iPhone: set Settings > Camera > Formats to "Most Compatible" before taking the photos, so the files are JPG. If photos already exist as `.heic`, keep them as they are and tell Ali; do not convert them with an app.
8. Name: number, class and a counter, for example `Real\28_cup_1.jpg` to `Real\28_cup_4.jpg`.
9. Old photos from the phone's gallery are fine if they are our own, were never edited or sent through a chat app, and fit a prompt.

Some classes need a trip (camel, mosque, seashore, fountain). If one is not possible, leave it out and say so; do not use a photo from the internet.

## `sources.csv`: one line per fake image

The file `extra_test\sources.csv` already exists with the header line. Add one line per fake image. Real photos do not need a line.

| Column | What to write |
|---|---|
| `file` | folder and file name, for example `FakeChatgpt/01_banana.png` |
| `tool` | `Chatgpt`, `Designer`, `Gemini` or `Ideogram` (the folder name without "Fake") |
| `prompt` | the prompt exactly as typed |
| `date` | the day the image was made, as `YYYY-MM-DD` |
| `notes` | optional: the model name the tool shows, "logo", or anything unusual |

Example:

```
file,tool,prompt,date,notes
FakeChatgpt/01_banana.png,Chatgpt,a photo of a banana,2026-12-12,
FakeIdeogram/20_taxi.jpg,Ideogram,a photo of a taxi,2026-12-12,logo
```

Open the file in a text editor or in Excel. If Excel is used, save as "CSV (comma delimited)" and keep the date as text in the form above.

## When the images are ready

Tell Ali how many images are in each folder and what is missing. The experiment itself is described in `EXPERIMENTS_LOG.md` once it has run; nothing is trained, the saved models only read the new images.
