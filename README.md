<div align="center">

# Spot Says

Record your dog, or upload a sound, photo or video, and get a sentence back. Everything runs in your browser.

[![CI](https://github.com/Gitguy268/spot-says/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/spot-says/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-1d4ed0)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/models-CC_BY--NC--SA_4.0-ffd23c)](NOTICE)

**[Open the site](https://gitguy268.github.io/spot-says/)** &nbsp; [Models on Hugging Face](https://huggingface.co/Lucasgitguy-co/Spot-Says)

![A photo of Spot, a black Labrador, next to a yellow speech bubble with the sentence the page made for it](docs/spot-says.png)

</div>

Nobody can really translate a dog. This page guesses the situation and the mood, and puts that guess into words. I named it after Spot, my black Lab.

It is fairly good at reading a mood from a photo. It is poor at telling from a bark what the dog is doing, and the page shows how sure it is. The numbers are [below](#scores).

## What happens to your file

| You choose | What the page does |
|---|---|
| A recording or a sound | Checks that there is a dog in it, guesses the activity and how excited the dog is, and picks a fitting sentence from a fixed list |
| A photo | Guesses the mood, names the signs it sees, such as an open mouth or hanging ears, and a language model describes the picture |
| A video | The same as a photo, with three stills. If the dog can be heard, the excitement comes from the sound |
| A sound or picture without a dog | Says so |

You can save the result as a picture with the sentence in a speech bubble. That picture is made on your device too.

Your file never leaves your device. The page downloads models, and nothing is sent back. The browser test records all traffic to check this.

The language model is Qwen3.5-0.8B, about 645 MB, downloaded once when you choose a photo or video. It needs WebGPU. Without WebGPU the sentence comes from the fixed list, and the page tells you. For Dutch there is a small translator of about 115 MB.

## Run it yourself

```sh
git clone https://github.com/Gitguy268/spot-says
open spot-says/site/start.command
```

This needs Node.js and Python 3. On Linux or Windows, run `npm ci`, `npm run vendor` and `python3 -m http.server 8729 -d site`, then open <http://localhost:8729>.

## Scores

Measured once on test sets that I did not use for any choice. Macro-F1 counts every class equally, and 1.0 is perfect.

| Model | Task | Test set | Macro-F1 | 95% range | Always guessing one class is right | Model is right | Target |
|---|---|---|---|---|---|---|---|
| Bark | Activity, 8 classes | 500 clips | 0.24 | 0.20 to 0.28 | 19% | 26% | 0.50, missed |
| Bark | Excitement, 3 classes | 200 clips, other dogs | 0.49 | 0.42 to 0.55 | 34% | 49% | 0.50, missed |
| Bark | Negative, neutral, positive | 200 clips, other dogs | 0.47 | 0.40 to 0.54 | 34% | 48% | 0.50, missed |
| Mood | Sad, angry, relaxed, happy | 568 photos | 0.84 | 0.80 to 0.87 | 35% | 85% | 0.80, reached |
| Mood | The same, photos from another source | 926 photos | 0.63 | 0.59 to 0.66 | 29% | 66% | better than 1.0, reached |

The mood test set has 800 photos, but 232 of them are edited copies of training photos (rotated, mirrored or recoloured). With those included the score is 0.89. The table shows the score without them.

Version 1.0 scored 0.80 on the first photo set and 0.57 on the second. The second set is harder and its labels are messier: many photos in its angry folder show calm dogs. I would expect a new photo of your dog to do about as well as that second set.

In the activity set, 21 of the 500 clips are nearly the same as a training clip. Without them the score is 0.22. That set has no dog names, so the same dog can be on both sides.

<details>
<summary>Why the activity score is so low</summary>

I also tried Dasheng-base, an audio model 17 times larger. On held-back training clips it reached 0.27, against 0.25 for the small one. So a bigger model does not fix it. The clips are short, and the labels describe what the dog was doing, which you often can't hear in one bark.

</details>

The signs, checked on 260 photos that Claude labelled by eye. Always guessing gives 0.50 for two answers and 0.33 for three. A sign needed 0.70 to get on the page.

| Sign | Answers | Photos | Balanced accuracy |
|---|---|---|---|
| Mouth | closed, open | 238 | 0.96 |
| Ears | up, hanging | 183 | 0.97 |
| Posture | standing, sitting, lying | 158 | 0.91 |
| Tail | high, low, not visible | 230 | 0.82 |

<details>
<summary>What I tried for 1.1 that didn't work</summary>

The bark model is still the one from 1.0. I tested two much larger models that were trained on animal sounds, [Dog-HuBERT](https://huggingface.co/ArlingtonCL2/canine-phonetic-models) and [AVES2](https://huggingface.co/EarthSpeciesProject/esp-aves2-sl-beats-all), as a base. In cross-validation on the training clips each gained 0.013 on how the dog feels and at most 0.002 on excitement. I had set the bar at 0.03 for both. All models together gained 0.033 and 0.005, which still misses the second one.

For videos, the language model also had to choose what the dog was doing. It was right for 12 of 22 photos, and for 5 of 14 when the dog wasn't resting, so I left that out.

</details>

### What makes a dog look happy or sad

I wanted to know which signs people go by when they call a dog happy or sad. These are the signs in the training photos of two sets, with the mood that people gave each photo:

| In the photo | Happy | Relaxed | Sad | Angry |
|---|---|---|---|---|
| Mouth open | 99% and 100% | 2% and 5% | 6% and 2% | 91% and 65% |
| Ears up | 41% and 37% | 28% and 17% | 16% and 14% | 58% and 43% |
| Lying down | 23% and 34% | 52% and 99% | 45% and 55% | 32% and 31% |

The first number is [Dog_Emotion_Dataset_v2](https://huggingface.co/datasets/Dewa/Dog_Emotion_Dataset_v2), the second [Dog Emotions, 5 classes](https://www.kaggle.com/datasets/dougandrade/dog-emotions-5-classes).

So in these photos an open mouth decides nearly everything between happy and sad. That says as much about the people who sorted the photos as about the dogs. In studies where the situation was known, an open mouth was more common in [frustrated dogs](https://www.nature.com/articles/s41598-022-27079-w), and people often [judge the surroundings instead of the dog](https://www.sciencenews.org/article/reading-dog-mood-physical-environmental). The model learned to see dogs the way people do, and that can be wrong. A dog that pants may just be hot.

<details>
<summary>How the signs were labelled</summary>

Qwen3.5-4B looked at the 13,325 mood photos and wrote down the mouth, ears, tail and posture. The percentages above come from those answers. The model also learned from 11,300 other photos where people had marked points on the face or noted the posture.

Before I saw those answers, Claude labelled 260 separate photos by eye. Qwen agreed on 90% of the mouths, 98% of the ears, 98% of the tails and 95% of the postures. It called 15 of 16 bared teeth an open mouth and hardly ever saw flat ears. The model therefore can't tell you about those two, although flat ears are one of the better signs of frustration.

</details>

### Tested

| What | Result |
|---|---|
| Browser gives the same answer as PyTorch | 50 of 50 clips and 50 of 50 photos |
| Dog-sound check on ESC-50 | keeps 97% of dog clips, lets through 2% of other sounds |
| Dog-sound check on the activity clips | finds a dog in 77%, mostly missing clips under half a second |
| Mood when the background is replaced by one from another photo | changes in 13% of 508 photos. Hiding the dog changes it in 67% |
| Whole page with the language model | Chromium with WebGPU: sound, recording, video, photo, saved picture, no dog, broken file, English and Dutch |
| Whole page without the language model | Chromium, Firefox and WebKit |
| Descriptions of 40 dog photos, checked by Claude | 35 described, some with a wrong detail. 3 dogs not seen, 2 fell back to the list |

### Not tested

- Recordings of Spot. I only had photos of him.
- Real phones. I checked the phone layout in a simulated iPhone.
- The record button in Safari. The test browser for Safari has no microphone.
- Whether a sentence matches what a dog really wanted. No data exists for that.

## Known limits

- "Sad" or "angry" is a guess from one picture. It is no health check. Call your vet if you are worried.
- Very dark photos, extreme close-ups and dogs that are partly hidden may get "I don't see a dog here".
- The mood can be wrong. It called one of 15 photos of Spot angry, a picture with metal teeth edited in. Version 1.0 called three of them angry.
- The Dutch descriptions are machine translated and sometimes stiff.
- Only the first two minutes of a recording are used.
- HEIC photos from an iPhone only open in Safari.

## Train it again

<details>
<summary>Downloads and commands</summary>

Training took under an hour per model on a MacBook Air with an M4.

| Put in | From |
|---|---|
| `raw/mn10_as.pt` | [EfficientAT v0.0.1](https://github.com/fschmid56/EfficientAT/releases/tag/v0.0.1), `mn10_as_mAP_471.pt` |
| `raw/act/` | the zips and label files of [Barkopedia_Dog_Act_Env](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env), without their folders |
| `raw/emo/` | [BarkopediaDogEmotionClassification_Data](https://huggingface.co/datasets/ArlingtonCL2/BarkopediaDogEmotionClassification_Data), plus the four label files of [EmotionalCanines](https://github.com/tmdang1101/EmotionalCanines) with `gh_` in front of the name |
| `raw/five/` | [Dog Emotions, 5 classes](https://www.kaggle.com/datasets/dougandrade/dog-emotions-5-classes), unpacked |
| `raw/flw/` | [DogFLW](https://www.kaggle.com/datasets/georgemartvel/dogflw), unpacked |
| `raw/pose/` | [DogPoseCV](https://huggingface.co/datasets/stockeh/dog-pose-cv), with `images.tar.gz` and `labels.tar.gz` unpacked |
| `raw/mood/train.parquet`, `test.parquet` | [Dog_Emotion_Dataset_v2](https://huggingface.co/datasets/Dewa/Dog_Emotion_Dataset_v2) |

```sh
pip install -r requirements.txt
# label_signs.py runs on Kaggle with two T4 GPUs and takes about an hour. Save its signs.jsonl in raw/
python data.py
python train.py bark --out runs/bark --steps 2000 --lr 1.5e-4 --eval-every 200
# starts from the 1.0 weights: train those first with the code of commit 58bc035, and put them in runs/mood-1.0
python train.py mood --out runs/mood --steps 1500 --start runs/mood-1.0/best.pt --keep 0.3
python eval.py --split dev   # for choices
python eval.py               # once, at the end
python export.py
```

</details>

## Licence and credits

The code is MIT. The two trained models are CC BY-NC-SA 4.0, so not for commercial use, because part of the training data has that licence. The idea of going from sound to intent to sentence comes from [BarkLM](https://github.com/GudevPatrik/BarkLM), and so does part of the English phrase list. All sources are in [NOTICE](NOTICE).
