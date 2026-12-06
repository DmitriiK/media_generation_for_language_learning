"""Example-sentence pipeline: Turkish verbs -> picture-friendly Turkish sentences with RU/EN translations.

Input:  assets/input/verbs.json (Turkish verb, Russian and English meanings).
Output: assets/output/verb_sentences.jsonl (one record per verb, the resumable source of truth),
        assets/output/sentences.json and sentences.csv (one row per verb sense, for image generation).

For every verb and every meaning of it, one Turkish sentence (target language, level B1 at most)
plus a Russian and an English translation (source languages). Sentences are concrete and
drawable, realistic and simple. A famous proverb, poem or song line is used when one fits.

Stages per verb: generate (LLM, structured output) -> rule checks -> LLM review -> retry with
the problems as feedback. A verb that still has problems after the last attempt is kept with
status "needs_review" so you can look at it; nothing is dropped silently.

    uv run python verb_sentences.py --limit 5            # try five verbs
    uv run python verb_sentences.py                      # all verbs; resumes where it stopped
    uv run python verb_sentences.py --retry-failed       # redo only the needs_review verbs

Any OpenAI-compatible API works: set LLM_API_KEY (or OPENAI_API_KEY), LLM_BASE_URL, LLM_MODEL
in the environment or in .env next to this file (see .env.example).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel

HERE = Path(__file__).parent
DEFAULT_INPUT = HERE / "assets" / "input" / "verbs.json"
DEFAULT_QUOTES = HERE / "assets" / "input" / "quotes.json"
DEFAULT_OUTPUT = HERE / "assets" / "output"

DEFAULT_MODEL = "gpt-5.4"
MAX_SENSES = 5  # per verb; more would only be rare senses
MIN_WORDS, MAX_WORDS = 3, 12  # Turkish sentence length; "not very long"

# ---------------------------------------------------------------------------
# B1 grammar menu. Each verb gets a few of these, so the corpus is not all "-iyor" and "-di".
# ---------------------------------------------------------------------------

GRAMMAR_FOCUS = [
    "present continuous -(I)yor",
    "definite past -DI",
    "reported past -mIş",
    "future -(y)AcAk",
    "aorist -(A/I)r or negative aorist -mAz",
    "necessity -mAlI",
    "ability -(y)Abil- or inability -(y)AmA-",
    "suggestion -(y)AlIm or imperative (-sIn, -(y)In, plain stem)",
    "real condition -sA",
    "-ken (while doing)",
    "-(y)ArAk (doing X by / while doing Y)",
    "purpose -mAk için",
    "-DIktAn sonra or -mAdAn önce",
    "noun clause -DIğI / -AcAğI with possessive (e.g. onun geldiğini gördüm)",
    "participle -An / -DIk as relative clause (e.g. uyuyan kedi)",
    "passive -Il- / -In- or causative -DIr- / -t-",
    "negative -mA- with question -mI",
    "-(y)IncA (when)",
    "wanting: -mAk istemek",
]

# Scene seeds: a person and a place per sense, so sentences do not all repeat the same scene.
# Everyday and realistic; the model may change them to what is natural for the verb.
CHARACTERS = [
    "a girl", "a boy", "a mother", "a father", "a grandmother", "a grandfather", "a teacher",
    "a student", "a doctor", "a waiter", "a taxi driver", "a farmer", "a baker", "a policeman",
    "a neighbour", "two friends", "a little child", "a woman", "a man", "an old man", "a cook",
    "a shop assistant", "a football player", "a tourist", "a dog", "a cat", "a bird", "a horse",
]
PLACES = [
    "at home", "in the kitchen", "in the park", "at school", "in the street", "at the market",
    "in a cafe", "at the bus stop", "on the beach", "at the train station", "in the garden",
    "in a shop", "in a restaurant", "at the airport", "in the classroom", "in the living room",
    "by the river", "in a library", "on a bus", "in a bakery", "at the sea", "in the village",
    "in a hotel", "in a supermarket", "on the balcony", "in the bedroom", "in the forest",
]

NOUN_AFFIXES = (
    "plural -lAr, possessive (-(I)m, -(I)n, -(s)I), accusative -(y)I, dative -(y)A, "
    "locative -DA, ablative -DAn, genitive -(n)In, instrumental -(y)lA / ile"
)

# ---------------------------------------------------------------------------
# Data models. `Sense` and `Review` are also the structured-output schemas for the LLM, so they
# have no defaults and no constraints (strict schemas); the rules are checked in `check_rules`.
# ---------------------------------------------------------------------------

SourceType = Literal["original", "proverb", "poem", "song", "film_or_book", "adapted_quote"]


class Sense(BaseModel):
    sense_en: str  # short gloss of this meaning, English
    sense_ru: str  # the same, Russian
    from_input: bool  # True if the meaning is in the input hints, False if you added a common one
    sentence_tr: str  # the Turkish example sentence
    verb_form: str  # the verb exactly as it appears in sentence_tr (a phrase for compound verbs)
    grammar_features: list[str]  # affixes and forms used, e.g. "-(y)AcAk", "dative -(y)A"
    translation_ru: str
    translation_en: str
    source_type: SourceType
    source_note: str  # author, title or "atasözü" for quotes; empty string for original


class VerbSentences(BaseModel):
    senses: list[Sense]


class SenseVerdict(BaseModel):
    index: int  # 0-based index of the sense
    ok: bool
    problems: list[str]  # empty when ok


class Review(BaseModel):
    verdicts: list[SenseVerdict]
    uncovered_meanings: list[str]  # input meanings that no sense covers (empty if all covered)


@dataclass(frozen=True)
class VerbEntry:
    """One distinct verb. Duplicates in the input (sormak, beklemek) are merged."""

    verb: str
    root: str
    ru: str
    en: str
    ids: tuple[int, ...]
    related: tuple[str, ...]
    note: str

    @property
    def max_senses(self) -> int:
        """Meanings listed in the input (the longer of the two lists) plus one that may be added."""
        return min(MAX_SENSES, max(len(_split_meanings(self.ru)), len(_split_meanings(self.en))) + 1)

    def hints(self, focus: list[str], scenes: list[dict], quotes: list[dict]) -> dict:
        return {
            "verb": self.verb,
            "root": self.root,
            "meanings_ru": self.ru,
            "meanings_en": self.en,
            "related_verbs": list(self.related),
            "usage_note_ru": self.note,
            "max_senses": self.max_senses,
            "grammar_focus_pool": focus,
            "scene_ideas_pool": scenes,
            "known_quotes": quotes,
        }


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def _split_meanings(text: str) -> list[str]:
    """Split 'a, b (c, d), e' on commas outside parentheses."""
    return [p.strip() for p in re.split(r",\s*(?![^()]*\))", text) if p.strip()]


def load_verbs(path: Path) -> list[VerbEntry]:
    """Read verbs.json and merge entries with the same verb (union of meanings, input order)."""
    rows = json.loads(Path(path).read_text())
    merged: dict[str, dict] = {}
    for row in rows:
        m = merged.setdefault(
            row["verb"],
            {"root": row["root"], "ru": [], "en": [], "ids": [], "related": [], "note": []},
        )
        m["ids"].append(row["id"])
        for lang in ("ru", "en"):
            for part in _split_meanings(row[lang]):
                if part not in m[lang]:
                    m[lang].append(part)
        for rel in row.get("related", []):
            if rel not in m["related"]:
                m["related"].append(rel)
        if row.get("note") and row["note"] not in m["note"]:
            m["note"].append(row["note"])
    return [
        VerbEntry(
            verb=verb,
            root=m["root"],
            ru=", ".join(m["ru"]),
            en=", ".join(m["en"]),
            ids=tuple(m["ids"]),
            related=tuple(m["related"]),
            note="; ".join(m["note"]),
        )
        for verb, m in merged.items()
    ]


def load_quotes(path: Path | None) -> dict[str, list[dict]]:
    """Curated well-known lines (proverbs, poems) by verb. Missing file -> no quotes."""
    if path is None or not Path(path).is_file():
        return {}
    by_verb: dict[str, list[dict]] = {}
    for q in json.loads(Path(path).read_text()):
        for verb in q["verbs"]:
            by_verb.setdefault(verb, []).append(
                {k: q[k] for k in ("text", "source_type", "source_note")}
            )
    return by_verb


def pick_focus(entry: VerbEntry, seed: int, k: int = MAX_SENSES) -> list[str]:
    """Deterministic grammar focus list for a verb: sense i uses focus[i]."""
    return random.Random(f"{seed}:{entry.verb}").sample(GRAMMAR_FOCUS, k)


def pick_scenes(entry: VerbEntry, seed: int, k: int = MAX_SENSES) -> list[dict]:
    """Deterministic (character, place) idea per sense."""
    rng = random.Random(f"{seed}:scenes:{entry.verb}")
    return [{"who": w, "where": p} for w, p in zip(rng.sample(CHARACTERS, k), rng.sample(PLACES, k), strict=True)]


# ---------------------------------------------------------------------------
# Rule checks: everything that does not need a language model
# ---------------------------------------------------------------------------

COORDINATORS = {"ve", "ama", "fakat", "ancak", "çünkü", "ya da"}
WORD = re.compile(r"\w+(?:['’]\w+)*")
CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def tr_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i (str.lower turns 'I' into 'i', and 'İ' into 'i̇')."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def words(text: str) -> list[str]:
    return WORD.findall(tr_lower(text))


def lemma_prefixes(verb: str) -> list[str]:
    """Stem starts every inflected form of the verb keeps: ye- for yiyor, gi- for gidiyor.

    One prefix per word of the lemma ('satın almak' -> ['satı', 'a']). The last letter of each
    stem is dropped because it can change (git -> gid, et -> ed); words of two letters keep one.
    """
    parts = verb.split()
    parts[-1] = re.sub(r"m[ae]k$", "", parts[-1])
    return [tr_lower(w)[: max(1, len(w) - 1)] for w in parts]


def check_rules(
    result: VerbSentences, entry: VerbEntry | None = None, quotes: list[dict] | None = None
) -> dict[int, list[str]]:
    """Return {sense index: problems}. Index -1 is for problems of the whole result."""
    problems: dict[int, list[str]] = {}

    def add(i: int, msg: str) -> None:
        problems.setdefault(i, []).append(msg)

    limit = entry.max_senses if entry else MAX_SENSES
    if not 1 <= len(result.senses) <= limit:
        add(-1, f"need between 1 and {limit} senses, got {len(result.senses)}: merge synonyms and "
                "drop senses that only show another grammar form")
    if sum(not s.from_input for s in result.senses) > 1:
        add(-1, "at most one sense may be added beyond the input meanings (from_input=false)")
    if quotes and not any(
        quote_check(s, quotes) == "curated" or s.source_type == "adapted_quote" for s in result.senses
    ):
        add(-1, "no sense uses a line from known_quotes: " + " | ".join(q["text"] for q in quotes))
    seen_sentences: set[str] = set()
    seen_senses: set[str] = set()
    for i, s in enumerate(result.senses):
        tokens = words(s.sentence_tr)
        if not MIN_WORDS <= len(tokens) <= MAX_WORDS:
            add(i, f"sentence_tr has {len(tokens)} words, must be {MIN_WORDS}-{MAX_WORDS}")
        if s.source_type == "original" and COORDINATORS & set(tokens):
            add(i, "do not join two actions with ve / ama / fakat / çünkü: one simple event")
        if CYRILLIC.search(s.sentence_tr) or CYRILLIC.search(s.translation_en):
            add(i, "sentence_tr and translation_en must not contain Cyrillic")
        if not CYRILLIC.search(s.translation_ru):
            add(i, "translation_ru must be Russian (Cyrillic)")
        form = words(s.verb_form)
        if not form or not set(form) <= set(tokens):
            add(i, f"verb_form '{s.verb_form}' is not written exactly as in sentence_tr")
        elif entry and not all(
            any(t.startswith(pre) for t in form) for pre in lemma_prefixes(entry.verb)
        ):
            add(i, f"verb_form '{s.verb_form}' is not a form of '{entry.verb}': use the verb "
                   "itself, not a synonym or a different verb")
        if not 1 <= len(s.grammar_features) <= 6:
            add(i, "grammar_features needs 1-6 short entries")
        elif any(len(g) > 45 for g in s.grammar_features):
            add(i, "grammar_features entries must be short labels (max 45 chars), no explanations")
        if len(s.sense_en.split()) > 6:
            add(i, "sense_en must be a short gloss (max 6 words)")
        if s.source_type == "original" and s.source_note:
            add(i, "source_note must be empty for source_type 'original'")
        if s.source_type != "original" and not s.source_note:
            add(i, "a quote needs source_note (author, title or 'atasözü')")
        key = tr_lower(s.sentence_tr).strip()
        if key in seen_sentences:
            add(i, "duplicate sentence within the verb")
        seen_sentences.add(key)
        gloss = tr_lower(s.sense_en).strip()
        if gloss in seen_senses:
            add(i, f"two senses have the same sense_en '{s.sense_en}': merge them")
        seen_senses.add(gloss)
        if not (s.sense_en.strip() and s.sense_ru.strip()):
            add(i, "sense_en and sense_ru are required")
        if not (s.translation_ru.strip() and s.translation_en.strip()):
            add(i, "both translations are required")
    return problems


# ---------------------------------------------------------------------------
# LLM access (OpenAI-compatible) with token accounting
# ---------------------------------------------------------------------------

T = TypeVar("T", bound=BaseModel)


class LLM:
    """Thin wrapper over chat.completions.parse. Replace it in tests: only `parse` is used."""

    def __init__(self, api_key: str, base_url: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5, timeout=120)
        self.usage = Counter()
        self._lock = threading.Lock()

    def parse(self, model: str, system: str, user: str, schema: type[T]) -> T:
        response = self.client.chat.completions.parse(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
        )
        if response.usage:
            with self._lock:
                self.usage["prompt_tokens"] += response.usage.prompt_tokens
                self.usage["completion_tokens"] += response.usage.completion_tokens
                self.usage["calls"] += 1
        message = response.choices[0].message
        if message.parsed is None:
            raise ValueError(f"model returned no parsable output (refusal: {message.refusal})")
        return message.parsed


GENERATE_SYSTEM = f"""\
You write example sentences for a Turkish vocabulary course. Learners are Russian and English \
speakers; Turkish is the target language. Every sentence will be turned into an image by a \
text-to-image model, so it must describe something you can see.

For the given verb, produce one example sentence for EACH distinct meaning of the verb.
- Senses are MEANINGS, never grammar forms. Start from meanings_ru / meanings_en (two lists that \
are not aligned with each other: "to love, to like" is ONE meaning, "to eat" is ONE meaning). Merge \
synonyms into one sense. Two senses need a different picture and a different Russian/English \
translation of the verb itself (e.g. peel / undress / rob). Never make an extra sense to show \
another tense or construction. One meaning means one sense. Add a common A1-B1 meaning only if \
clearly missing (from_input=false, at most one). No rare, archaic or slang meanings. At most \
max_senses senses.
- Sense labels: sense_en and sense_ru are short glosses (1-4 words), e.g. "to peel", "to rob".
- Level: CEFR B1 at most, for vocabulary and grammar. Use everyday words (çay, otobüs, ekmek, \
balon, şapka, top, pasta...). No literary words, no long subordinate chains.
- Length: {MIN_WORDS}-{MAX_WORDS} words, as short as the grammar focus allows. One simple event: \
one subject, one action. Do NOT join two actions with "ve", "ama", "fakat", "çünkü" or a comma list \
("Fil mutfakta yoga yaptı ve çorba içti" is wrong). A second clause is allowed only when the \
grammar focus itself needs it (-ken, -IncA, -DIktAn sonra, -DIğI...), and then it stays short.
- Concrete and drawable: a visible subject (person, animal, object), a visible action, a place. \
No abstract nouns as the main idea, no invisible thoughts without a visible sign. Realistic and \
ordinary: things that really happen in daily life, with believable people, animals, objects \
and places. No fantasy, no absurd or "funny" combinations (no pirates on buses, no elephants doing \
yoga, no golden tea). Use scene_ideas_pool[i] (who, where) as inspiration for sense i, but change \
it freely to what is natural for the verb; do not default to cats. The Turkish must stay natural \
and logical, and the verb used literally in the labelled meaning. A different scene (subject, \
place) for every sense.
- The verb must really be used in that sense. Any inflection is fine. For compound verbs \
(merak etmek, satın almak, cevap vermek...) the whole phrase appears. Respect the usage note \
(required case of the object). Never replace the verb by a synonym: for olmak, "var" or "yok" \
do not count, but "oldu", "olacak", "olur" do ("Yarın hava çok sıcak olacak", "Pasta çok güzel \
oldu"). verb_form is the verb exactly as written in the sentence.
- Grammar variety: sense i (counting from 0) must use grammar_focus_pool[i] on the main verb. If that form is impossible or unnatural for this verb, use the \
closest other B1 form and say so in grammar_features. Besides, use at least two different noun \
affixes in the sentence ({NOUN_AFFIXES}). List every notable affix/form in grammar_features. \
With converbs (-ken, -(y)ArAk, -(y)IncA) both actions have the same subject. Keep \
everything else simple. grammar_features is a clean list of 2-5 short labels like "-(y)AcAk", \
"dative -(y)A": no explanations.
- Famous lines (required when known_quotes is not empty): known_quotes lists well-known proverbs and \
poem lines that contain this verb. At least one sense MUST use one of them, word for word, as its \
sentence_tr, or inside a short scene in the same sentence ("Keçi 'Ye kürküm ye!' dedi" style, but the \
verb of the quote must be the verb of the sense). Copy its source_type and source_note. Its grammar \
replaces the grammar focus for that sense, and its scene idea is up to you. A quote only replaces \
the sentence of a sense that exists anyway: NEVER add a sense for a quote (one meaning stays one \
sense, so a one-meaning verb gets just the quote). Other senses stay original. If a quote is too hard for B1, simplify it keeping its spirit (source_type adapted_quote, \
source_note = what it is based on). Never guess or invent a quote or an attribution; without \
a known quote use an original sentence (source_type original, source_note empty).
- Translations: natural Russian and natural English, faithful to the Turkish, same short length. \
No notes, no brackets. Same number, person and tense as the Turkish; add nothing, drop nothing.
"""

REVIEW_SYSTEM = f"""\
You are a strict but fair examiner of Turkish as a foreign language (CEFR) who also writes \
prompts for image generators. You check example sentences for one Turkish verb. For every sense \
decide ok=true/false and list concrete problems (empty list when ok). Flag only real problems:
1. Level above B1: name the word or form that is too advanced.
2. Turkish is ungrammatical, unnatural, or has wrong vowel harmony / case for the verb.
3. The verb is not actually used, or used in a different meaning than the labelled sense.
4. Not drawable: abstract, no visible subject/action.
5. A translation (ru or en) is wrong, unnatural, or says something different: check number \
(singular/plural), person, tense, and invented or missing words.
5b. The scene is not realistic: absurd, fantasy or silly combinations ("a pirate wants golden tea", \
"an elephant does yoga in the kitchen" are wrong), illogical, or nonsense; or a converb clause \
(-ken, -(y)ArAk, -(y)IncA) has two different subjects.
6. Length over {MAX_WORDS} words, or two actions joined by ve / ama / a comma list without need.
7. A quote (source_type other than original) that you do not recognise with confidence, \
or with the wrong author or title. An invented attribution is a serious problem.
9. Two senses that differ only by grammar form, tense or synonym are one sense: flag the extra one \
("not a distinct meaning").
Also fill uncovered_meanings with any common meaning from the input hints that no sense covers \
(ignore rare ones). Do not flag style preferences. Do not rewrite the sentences.
"""


def render_feedback(problems: dict[int, list[str]], result: VerbSentences | None) -> str:
    lines = []
    for i, msgs in sorted(problems.items()):
        label = "result" if i < 0 or result is None else f"sense {i} ({result.senses[i].sense_en})"
        lines.extend(f"- {label}: {m}" for m in msgs)
    return "\n".join(lines)


def generate(
    llm: LLM, model: str, entry: VerbEntry, focus: list[str], scenes: list[dict],
    quotes: list[dict], feedback: str, previous: str,
) -> VerbSentences:
    user = "Verb data:\n" + json.dumps(
        entry.hints(focus, scenes, quotes), ensure_ascii=False, indent=2
    )
    if feedback:
        user += (
            "\n\nYour previous answer:\n" + previous
            + "\n\nIt had these problems:\n" + feedback
            + "\n\nWrite the complete corrected answer (all senses). Fix every problem; keep what was fine."
        )
    return llm.parse(model, GENERATE_SYSTEM, user, VerbSentences)


def review(llm: LLM, model: str, entry: VerbEntry, result: VerbSentences) -> dict[int, list[str]]:
    user = (
        "Input hints:\n"
        + json.dumps({"verb": entry.verb, "meanings_ru": entry.ru, "meanings_en": entry.en,
                      "usage_note_ru": entry.note}, ensure_ascii=False)
        + "\n\nSenses to check:\n"
        + json.dumps([dict(index=i, **s.model_dump()) for i, s in enumerate(result.senses)],
                     ensure_ascii=False, indent=2)
    )
    verdict = llm.parse(model, REVIEW_SYSTEM, user, Review)
    problems: dict[int, list[str]] = {}
    for v in verdict.verdicts:
        if not v.ok or v.problems:
            i = v.index if 0 <= v.index < len(result.senses) else -1
            problems.setdefault(i, []).extend(v.problems or ["rejected by reviewer"])
    if verdict.uncovered_meanings:
        problems.setdefault(-1, []).append(
            "meanings without a sense: " + "; ".join(verdict.uncovered_meanings)
        )
    return problems


# ---------------------------------------------------------------------------
# One verb, end to end
# ---------------------------------------------------------------------------


@dataclass
class Config:
    model: str = DEFAULT_MODEL
    review_model: str = DEFAULT_MODEL
    max_attempts: int = 3
    do_review: bool = True
    seed: int = 7
    workers: int = 8
    force: bool = False
    retry_failed: bool = False
    limit: int | None = None
    only: list[str] = field(default_factory=list)


def quote_check(sense: Sense, quotes: list[dict]) -> str:
    """'' for original sentences, 'curated' for a line from quotes.json, else 'unverified'."""
    if sense.source_type == "original":
        return ""
    sentence = f" {' '.join(words(sense.sentence_tr))} "  # punctuation and case do not matter
    used = any(f" {' '.join(words(q['text']))} " in sentence for q in quotes)
    return "curated" if used else "unverified"


def process_verb(llm: LLM, cfg: Config, entry: VerbEntry, quotes: list[dict] | None = None) -> dict:
    """Generate, check and review one verb; retry with feedback. Always returns a record."""
    quotes = quotes or []
    focus, scenes = pick_focus(entry, cfg.seed), pick_scenes(entry, cfg.seed)
    feedback, previous = "", ""
    best: tuple[int, VerbSentences, dict[int, list[str]], int] | None = None
    for attempt in range(1, cfg.max_attempts + 1):
        result = generate(llm, cfg.model, entry, focus, scenes, quotes, feedback, previous)
        # A quote is a bonus: demanded on every attempt but the last, so it cannot sink a verb
        required = quotes if attempt < cfg.max_attempts or cfg.max_attempts == 1 else None
        problems = check_rules(result, entry, required)
        if not problems and cfg.do_review:  # skip the paid review while the rules already fail
            problems = review(llm, cfg.review_model, entry, result)
        score = sum(len(m) for m in problems.values())
        if best is None or score < best[0]:
            best = (score, result, problems, attempt)
        if not problems:
            break
        feedback = render_feedback(problems, result)
        previous = result.model_dump_json()
    assert best is not None
    score, result, problems, attempt = best
    return {
        "ids": list(entry.ids),
        "verb": entry.verb,
        "root": entry.root,
        "input_ru": entry.ru,
        "input_en": entry.en,
        "status": "ok" if not problems else "needs_review",
        "attempts": attempt if not problems else cfg.max_attempts,
        "issues": [f"{k}: {m}" for k, msgs in sorted(problems.items()) for m in msgs],
        "grammar_focus": focus,
        "model": cfg.model,
        "reviewed": cfg.do_review,
        "senses": [{**s.model_dump(), "quote_check": quote_check(s, quotes)} for s in result.senses],
    }


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "id", "verb", "root", "sense_en", "sense_ru", "sentence_tr", "verb_form", "translation_ru",
    "translation_en", "grammar_features", "source_type", "source_note", "quote_check", "status",
]


def slug(text: str) -> str:
    ascii_text = text.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


def flatten(records: list[dict]) -> list[dict]:
    """One row per sense. id = <verb id>-<sense number>, stable across runs for the same input."""
    rows = []
    for rec in records:
        for n, s in enumerate(rec["senses"], start=1):
            rows.append({
                "id": f"{rec['ids'][0]:03d}-{slug(rec['verb'])}-{n}",
                "verb": rec["verb"],
                "root": rec["root"],
                **{k: s[k] for k in ("sense_en", "sense_ru", "sentence_tr", "verb_form",
                                     "translation_ru", "translation_en", "grammar_features",
                                     "source_type", "source_note", "quote_check")},
                "status": rec["status"],
            })
    return rows


def read_records(path: Path) -> dict[str, dict]:
    """Latest record per verb from the jsonl (later lines win)."""
    records: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                records[rec["verb"]] = rec
    return records


def write_exports(out_dir: Path, order: list[VerbEntry], records: dict[str, dict]) -> list[dict]:
    ordered = [records[e.verb] for e in order if e.verb in records]
    rows = flatten(ordered)
    (out_dir / "sentences.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    with open(out_dir / "sentences.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "grammar_features": "; ".join(row["grammar_features"])})
    return rows


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(llm: LLM, cfg: Config, input_path: Path, out_dir: Path, quotes_path: Path | None = None) -> dict:
    quotes = load_quotes(quotes_path)
    entries = load_verbs(input_path)
    if cfg.only:
        wanted = set(cfg.only)
        entries = [e for e in entries if e.verb in wanted]
    if cfg.limit:
        entries = entries[: cfg.limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "verb_sentences.jsonl"
    records = read_records(jsonl)

    def is_done(e: VerbEntry) -> bool:
        rec = records.get(e.verb)
        if rec is None or cfg.force:
            return False
        return not (cfg.retry_failed and rec["status"] != "ok")

    todo = [e for e in entries if not is_done(e)]
    print(f"{len(entries)} verbs selected, {len(entries) - len(todo)} already done, {len(todo)} to do")

    lock, errors = threading.Lock(), []
    with open(jsonl, "a", encoding="utf-8") as sink, ThreadPoolExecutor(cfg.workers) as pool:
        futures = {pool.submit(process_verb, llm, cfg, e, quotes.get(e.verb)): e for e in todo}
        for n, fut in enumerate(as_completed(futures), start=1):
            entry = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # one bad verb must not stop the run; it is retried next time
                errors.append((entry.verb, repr(exc)))
                print(f"[{n}/{len(todo)}] {entry.verb}: ERROR {exc!r}", file=sys.stderr)
                continue
            with lock:
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sink.flush()
                records[entry.verb] = rec
            print(f"[{n}/{len(todo)}] {entry.verb}: {rec['status']}, {len(rec['senses'])} senses")

    rows = write_exports(out_dir, load_verbs(input_path), records)
    status = Counter(r["status"] for r in records.values())
    summary = {
        "verbs": len(records), "ok": status["ok"], "needs_review": status["needs_review"],
        "errors": errors, "sentences": len(rows), "usage": dict(llm.usage),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def load_dotenv(path: Path) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file; a missing file gives {}."""
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return values


def settings() -> tuple[str, str | None, str]:
    """API key, base URL and model from the environment, then the .env next to this file."""
    saved = load_dotenv(HERE / ".env")

    def get(*names: str) -> str:
        for name in names:
            if os.getenv(name) or saved.get(name):
                return os.getenv(name) or saved[name]
        return ""

    key = get("LLM_API_KEY", "OPENAI_API_KEY")
    if not key:
        sys.exit("Set LLM_API_KEY (or OPENAI_API_KEY) in the environment or in .env next to verb_sentences.py")
    return key, get("LLM_BASE_URL") or None, get("LLM_MODEL") or DEFAULT_MODEL


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--quotes", type=Path, default=DEFAULT_QUOTES, help="curated proverbs and poem lines")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--limit", type=int, help="only the first N verbs")
    p.add_argument("--only", nargs="+", default=[], metavar="VERB", help="only these verbs")
    p.add_argument("--model", help="generation model (default: LLM_MODEL or " + DEFAULT_MODEL + ")")
    p.add_argument("--review-model", help="review model (default: same as --model)")
    p.add_argument("--no-review", action="store_true", help="rule checks only, no LLM review")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=7, help="seed of the grammar focus assignment")
    p.add_argument("--force", action="store_true", help="redo verbs that are already done")
    p.add_argument("--retry-failed", action="store_true", help="redo verbs with status needs_review")
    args = p.parse_args(argv)

    key, base_url, env_model = settings()
    model = args.model or env_model
    cfg = Config(
        model=model, review_model=args.review_model or model, max_attempts=args.max_attempts,
        do_review=not args.no_review, seed=args.seed, workers=args.workers, force=args.force,
        retry_failed=args.retry_failed, limit=args.limit, only=args.only,
    )
    run(LLM(key, base_url), cfg, args.input, args.output_dir, args.quotes)


if __name__ == "__main__":
    main()
