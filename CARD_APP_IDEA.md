# Idea: Turkish Learning Cards with Generated Images

## Goal

A flashcard app for learning Turkish verbs. Each card shows a verb, example sentences, a translation, grammar notes, and an illustration of the sentence. Images and (later) short video clips make the examples memorable and help the meaning stick.

## Languages

* **Target language:** Turkish (fixed).
* **Source language:** the user's choice, English or Russian. Shown for translations and sense glosses. The choice can be changed in settings.

## Data

The card content comes from `assets/output/sentences.json`. Each entry is one sense of one verb with one example sentence:

| Field | Use on the card |
|---|---|
| `verb` | Initial (dictionary) form of the word, shown on the front |
| `root` | Verb root, shown in the grammar section |
| `sense_en` / `sense_ru` | Meaning in the source language |
| `sentence_tr` | Example sentence in Turkish |
| `verb_form` | The inflected form used in the sentence |
| `translation_en` / `translation_ru` | Translation of the sentence into the source language |
| `grammar_features` | Grammar notes for the sentence, for example `locative -DA`, `dative -(y)A` |
| `source_type` / `source_note` | Where the sentence came from, for example `proverb` |

### Images

Images are not in the JSON yet. Each sentence needs an image and a link to it. Proposed new fields per entry:

| Field | Meaning |
|---|---|
| `image_prompt` | The text prompt used to generate the image |
| `image_path` | Local path to the generated image, for example `words_media/001-olmak-1.png` |
| `image_url` | Optional URL if the image is hosted in a bucket |
| `image_status` | `pending`, `generated`, or `failed` |
| `image_model` | Model used, for example Sana, so the image can be regenerated later |

Generation runs over every entry in `sentences.json` that has no image yet. Each entry's `id` is used as the file name, so the link from JSON to image is stable.

## Card Design

### Front (initial state)

* The verb in its initial form, in Turkish.
* A button **Show examples**.

### Examples

* **Show examples** opens the example sentences for this verb, one at a time.
* The user moves between them with **Next** and **Previous**.
* Each example shows:
  * the Turkish sentence, with the verb form highlighted,
  * the image, if it exists. If not, a placeholder.
* Buttons on each example:
  * **Display image prompt**: shows the prompt the image was generated from. Lets the user see how the sentence was illustrated.
  * **Show image**: loads the image from `image_path` or `image_url`.
  * **Show translation**: shows `translation_en` or `translation_ru`, depending on the source language setting.

### Grammar reference

* Each example can include a grammar section built from `grammar_features`.
* It lists the case or tense used with the verb, for example `dative -(y)A` or `locative -DA`.
* Verbs that take a specific case, such as a verb that requires dative, should show that case on the card.
* The grammar section is optional. It only appears when there is something to show.

### Layout

Reference screenshots (stored outside the repo):

* `/Users/dklmn/.cursor/projects/Users-dklmn-Projects-production-ai-agents-for-media-generation/assets/image-90115ce5-541e-4bfd-809b-fda18c1c95a9.jpg`: card with an image, word, short definition, and example sentence (a card-style layout to follow).
* `/Users/dklmn/.cursor/projects/Users-dklmn-Projects-production-ai-agents-for-media-generation/assets/image-376dbba6-8313-421b-8a8b-b8410da9d43d.jpg`: "New word" card with the word and a "Want to learn it?" prompt.
* `/Users/dklmn/.cursor/projects/Users-dklmn-Projects-production-ai-agents-for-media-generation/assets/image-e144a858-c211-4449-a957-7a0c717f1731.png`: expanded word view with an overview and examples in context.

These are visual references, not a spec. The idea is a similar clean dark card with the image at the top and the text below.

## Image Generation

* Use one text-to-image model for every sentence, so the style is consistent across the deck. Candidates from Module 1: Sana (default, on an L40S Endpoint), or Qwen-Image or Z-Image-Turbo for higher quality.
* Build the prompt from `sentence_tr` plus the translation, so the image shows the meaning of the sentence, not the Turkish words.
* Keep the style fixed in a shared prefix, for example "flat illustration, soft colors, no text". This keeps the images consistent.
* Save each image under `assets/output/words_media/<id>.png` (the folder is `WORDS_MEDIA_DIR` in `.env`). Write `image_path`, `image_prompt`, `image_model`, and `image_status` back to the JSON.
* Log time and cost per image. Module 1 covers how to measure this.

Implemented in `image_pipeline.py`. It writes `<WORDS_MEDIA_DIR>/<id>.png`, links them in `assets/output/sentences_with_images.json` (so `sentences.json` stays the untouched output of `verb_sentences.py`), and records each run's times and cost in `assets/output/runs/<run_id>/metrics.json`, in the shape of the Module 1 example runs.

## Later: Video

Some sentences can become short video clips, for example a sentence about an action such as `yapmak` (to make). Video is much more expensive than images, so it comes after the image pipeline works. Plan:

* Image-to-video from the generated image (Wan2.2-I2V-A14B, see Module 2 and 3).
* Store clips the same way: `video_path` and `video_status` fields.

## Open Questions

1. Should the app work offline, with images bundled, or stream them from a bucket?
2. Is the app a web page, a mobile app, or a desktop app?
3. How many verbs and sentences are in the first version? The current `sentences.json` is about 569 lines.
4. Should the user be able to mark cards as "I know it", like in the reference screenshots, and schedule reviews?
5. Should the app use spaced repetition, and if so, which algorithm?
