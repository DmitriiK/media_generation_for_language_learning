# Media Generation for Language Learning

Turkish verbs turned into picture-friendly example sentences, each with a Russian and English translation and an illustration. The output is meant for a flashcard app that helps learners remember verb meanings through images.

This project came out of the [Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) course. The course repo teaches how to generate consistent media on serverless GPUs. This repo applies those techniques to a language-learning use case. The image pipeline reuses the course's Module 1 code, which is copied into `vendor/`.

## What it does

1. **Sentences** (`verb_sentences.py`): for each verb in `assets/input/verbs.json` (298 verbs), it asks an LLM for one concrete Turkish sentence per meaning, at B1 level or below, with Russian and English translations. A famous proverb or line from `assets/input/quotes.json` is used when one fits. Each sentence goes through rule checks and an LLM review, and retries with the problems as feedback. Verbs that still fail are kept with `needs_review` status rather than dropped.
2. **Images** (`image_pipeline.py`): it generates one illustration per sentence on a Sana endpoint (a serverless GPU). The pipeline records a manifest, a per-run cost and timing record, and reuses images whose prompt, seed and settings haven't changed.
3. **Output** (`assets/output/`): `sentences_with_images.json` links each sentence to its image, and `words_media/` holds the PNGs. Each entry has the verb, root, sense in Russian and English, Turkish sentence, verb form, grammar features and image fields.

So far the first 20 verbs are done: 28 senses, all with images. `scripts/manual_first20.py` wrote those sentences by hand, without LLM calls.

A planned card app design is in [CARD_APP_IDEA.md](CARD_APP_IDEA.md).

## Setup

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
cp .env.example .env   # then fill in the values
```

Sentence generation needs an OpenAI-compatible API key (`LLM_API_KEY` or `OPENAI_API_KEY`). Image generation needs `BASE_URL` and `TOKEN` for a Sana endpoint. Follow the course's [Module 1](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/tree/main/01-consistent-media-generation-on-serverless-gpus) to start one. Stop the endpoint when you finish, because it bills while running.

## Usage

```bash
uv run python verb_sentences.py --limit 5            # sentences for five verbs
uv run python verb_sentences.py                      # all verbs; resumes where it stopped
uv run python verb_sentences.py --retry-failed       # redo only needs_review verbs

uv run python image_pipeline.py --dry-run            # prompts and plan, no network
uv run python image_pipeline.py --limit 10 --gpu L40S
uv run python image_pipeline.py --gpu L40S --startup-s 240   # all sentences; resumes
```

Run the offline tests with `uv run pytest`. The tests use a fake image generator, so they need no network or GPU.

## Layout

| Path | Contents |
|---|---|
| `verb_sentences.py` | Sentence generation, checks and review |
| `image_pipeline.py` | Image generation against a Sana endpoint |
| `scripts/manual_first20.py` | Hand-written sentences for the first 20 verbs |
| `vendor/` | Endpoint client and cost helpers copied from the course repo |
| `assets/input/` | Verbs and quotes |
| `assets/output/` | Generated sentences, images and run records |
| `test_*.py` | Offline tests |

## Related

- Course: [DataTalksClub/production-ai-agents-for-media-generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation)
