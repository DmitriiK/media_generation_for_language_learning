"""Offline tests for verb_sentences.py: a stub LLM stands in for the API (no key, no network)."""
import json
from collections import Counter

import verb_sentences as vs

VERBS = [
    {"id": 1, "verb": "yemek", "root": "ye", "ru": "есть, кушать", "en": "to eat", "related": [], "note": ""},
    {"id": 2, "verb": "sormak", "root": "sor", "ru": "спрашивать", "en": "to ask", "related": [], "note": ""},
    {"id": 3, "verb": "sormak", "root": "sor", "ru": "спрашивать, задавать", "en": "to ask", "related": ["sorulmak"], "note": ""},
    {"id": 4, "verb": "soymak", "root": "soy", "ru": "чистить (фрукты), раздевать", "en": "to peel, to undress", "related": [], "note": ""},
]


def sense(**kw):
    base = {
        "sense_en": "to eat", "sense_ru": "есть", "from_input": True,
        "sentence_tr": "Kedi bahçede balık yiyor.", "verb_form": "yiyor",
        "grammar_features": ["-(I)yor", "locative -DA"],
        "translation_ru": "Кот ест рыбу в саду.",
        "translation_en": "The cat is eating fish in the garden.",
        "source_type": "original", "source_note": "",
    }
    return vs.Sense(**{**base, **kw})


class StubLLM:
    """Returns queued answers by schema type and records the prompts."""

    def __init__(self, generated, reviews=()):
        self.generated, self.reviews, self.calls = list(generated), list(reviews), []
        self.usage = Counter()

    def parse(self, model, system, user, schema):
        self.calls.append((schema, user))
        queue = self.generated if schema is vs.VerbSentences else self.reviews
        return queue.pop(0)


def ok_review(n=1):
    return vs.Review(
        verdicts=[vs.SenseVerdict(index=i, ok=True, problems=[]) for i in range(n)],
        uncovered_meanings=[],
    )


def test_load_verbs_merges_duplicates_and_splits_meanings(tmp_path):
    path = tmp_path / "verbs.json"
    path.write_text(json.dumps(VERBS))
    entries = vs.load_verbs(path)
    assert [e.verb for e in entries] == ["yemek", "sormak", "soymak"]
    sormak = entries[1]
    assert sormak.ids == (2, 3)
    assert sormak.ru == "спрашивать, задавать"
    assert sormak.related == ("sorulmak",)
    assert entries[2].ru == "чистить (фрукты), раздевать"


def test_tr_lower_handles_dotted_and_dotless_i():
    assert vs.tr_lower("IŞIK İLE") == "ışık ile"
    assert vs.words("Ankara'ya gidiyor.") == ["ankara'ya", "gidiyor"]


def test_pick_focus_is_deterministic_and_varies_by_verb():
    e1 = vs.VerbEntry("yemek", "ye", "", "", (1,), (), "")
    e2 = vs.VerbEntry("içmek", "iç", "", "", (2,), (), "")
    assert vs.pick_focus(e1, 7) == vs.pick_focus(e1, 7)
    assert len(set(vs.pick_focus(e1, 7))) == vs.MAX_SENSES
    assert vs.pick_focus(e1, 7) != vs.pick_focus(e2, 7)


def test_check_rules_accepts_good_and_flags_bad():
    assert vs.check_rules(vs.VerbSentences(senses=[sense()])) == {}
    bad = vs.VerbSentences(senses=[
        sense(sentence_tr="Kedi.", verb_form="yer"),  # too short, verb_form not in sentence
        sense(translation_ru="The cat eats.", source_type="poem", source_note=""),
    ])
    problems = vs.check_rules(bad)
    assert any("words" in m for m in problems[0])
    assert any("verb_form" in m for m in problems[0])
    assert any("Russian" in m for m in problems[1])
    assert any("source_note" in m for m in problems[1])
    assert any("same sense_en" in m for m in problems[1])


def test_check_rules_flags_long_sentence_and_cyrillic():
    long = " ".join(["bahçede"] * 13) + " yiyor"
    problems = vs.check_rules(vs.VerbSentences(senses=[sense(sentence_tr=long, translation_en="Кот")]))
    assert any("words" in m for m in problems[0])
    assert any("Cyrillic" in m for m in problems[0])


def test_process_verb_ok_first_try():
    entry = vs.VerbEntry("yemek", "ye", "есть", "to eat", (1,), (), "")
    llm = StubLLM([vs.VerbSentences(senses=[sense()])], [ok_review()])
    rec = vs.process_verb(llm, vs.Config(), entry)
    assert rec["status"] == "ok" and rec["attempts"] == 1 and rec["issues"] == []
    assert rec["senses"][0]["sentence_tr"] == "Kedi bahçede balık yiyor."
    assert len(llm.calls) == 2  # one generation, one review


def test_process_verb_retries_with_feedback_then_succeeds():
    entry = vs.VerbEntry("yemek", "ye", "есть", "to eat", (1,), (), "")
    bad = vs.VerbSentences(senses=[sense(sentence_tr="Kedi.", verb_form="yiyor")])
    llm = StubLLM([bad, vs.VerbSentences(senses=[sense()])], [ok_review()])
    rec = vs.process_verb(llm, vs.Config(), entry)
    assert rec["status"] == "ok" and rec["attempts"] == 2
    second_prompt = llm.calls[1][1]  # the rules failed, so no review call in between
    assert "It had these problems" in second_prompt and "words" in second_prompt


def test_process_verb_review_problems_become_needs_review():
    entry = vs.VerbEntry("yemek", "ye", "есть", "to eat", (1,), (), "")
    rejected = vs.Review(
        verdicts=[vs.SenseVerdict(index=0, ok=False, problems=["'bahçe' is fine but quote is fake"])],
        uncovered_meanings=["to defeat"],
    )
    llm = StubLLM([vs.VerbSentences(senses=[sense()])] * 2, [rejected, rejected])
    rec = vs.process_verb(llm, vs.Config(max_attempts=2), entry)
    assert rec["status"] == "needs_review" and rec["attempts"] == 2
    assert any("quote is fake" in i for i in rec["issues"])
    assert any("to defeat" in i for i in rec["issues"])


def test_run_writes_exports_and_resumes(tmp_path):
    path = tmp_path / "verbs.json"
    path.write_text(json.dumps(VERBS[:1]))
    out = tmp_path / "out"
    cfg = vs.Config(workers=1)
    llm = StubLLM([vs.VerbSentences(senses=[sense()])], [ok_review()])
    summary = vs.run(llm, cfg, path, out)
    assert summary["ok"] == 1 and summary["sentences"] == 1

    rows = json.loads((out / "sentences.json").read_text())
    assert rows[0]["id"] == "001-yemek-1"
    assert rows[0]["grammar_features"] == ["-(I)yor", "locative -DA"]
    assert "Kedi bahçede balık yiyor." in (out / "sentences.csv").read_text(encoding="utf-8")

    again = StubLLM([])  # would raise IndexError if the verb were generated again
    vs.run(again, cfg, path, out)
    assert again.calls == []
    assert len((out / "verb_sentences.jsonl").read_text().splitlines()) == 1


def test_run_survives_an_error_and_retries_it_next_time(tmp_path):
    path = tmp_path / "verbs.json"
    path.write_text(json.dumps(VERBS[:1]))
    out = tmp_path / "out"
    summary = vs.run(StubLLM([]), vs.Config(workers=1), path, out)  # stub raises IndexError
    assert summary["errors"] and summary["ok"] == 0
    summary = vs.run(StubLLM([vs.VerbSentences(senses=[sense()])], [ok_review()]),
                     vs.Config(workers=1), path, out)
    assert summary["ok"] == 1


def test_sense_cap_comes_from_the_input_meanings():
    entry = vs.VerbEntry("sevmek", "sev", "любить", "to love, to like", (1,), (), "")
    assert entry.max_senses == 3  # two listed meanings plus one that may be added
    padded = vs.VerbSentences(senses=[
        sense(sense_en=f"to love {i}", sentence_tr=f"Kedi {i} bahçede balık yiyor.") for i in range(4)
    ])
    assert any("senses" in m for m in vs.check_rules(padded, entry)[-1])
    two_added = vs.VerbSentences(senses=[
        sense(from_input=False), sense(from_input=False, sense_en="to feed",
                                       sentence_tr="Kedi evde balık yiyor.")])
    assert any("at most one" in m for m in vs.check_rules(two_added, entry)[-1])


def test_verb_form_must_belong_to_the_verb():
    olmak = vs.VerbEntry("olmak", "ol", "быть", "to be", (1,), (), "")
    synonym = vs.VerbSentences(senses=[sense(sentence_tr="Odada iki kedi vardı.", verb_form="vardı")])
    assert any("not a form of" in m for m in vs.check_rules(synonym, olmak)[0])
    fine = vs.VerbSentences(senses=[sense(sentence_tr="Pasta çok güzel oldu.", verb_form="oldu")])
    assert vs.check_rules(fine, olmak) == {}


def test_lemma_prefixes_survive_stem_changes_and_compounds():
    assert vs.lemma_prefixes("yemek") == ["y"]
    assert vs.lemma_prefixes("gitmek") == ["gi"]
    assert vs.lemma_prefixes("satın almak") == ["satı", "a"]
    assert all(
        any(t.startswith(p) for t in vs.words(form))
        for verb, form in [("yemek", "yiyor"), ("gitmek", "gidiyor"), ("etmek", "ediyor"),
                           ("satın almak", "satın aldı"), ("özür dilemek", "özür diledi"),
                           ("kaybetmek", "kaybetti")]
        for p in vs.lemma_prefixes(verb)
    )


def test_quotes_are_loaded_by_verb_and_checked_against_the_curated_list(tmp_path):
    path = tmp_path / "quotes.json"
    path.write_text(json.dumps([{
        "text": "Damlaya damlaya göl olur.", "verbs": ["olmak"],
        "source_type": "proverb", "source_note": "atasözü",
    }]))
    quotes = vs.load_quotes(path)
    assert list(quotes) == ["olmak"] and quotes["olmak"][0]["source_note"] == "atasözü"
    assert vs.load_quotes(tmp_path / "missing.json") == {}

    exact = sense(sentence_tr="Damlaya damlaya göl olur", source_type="proverb", source_note="atasözü")
    other = sense(sentence_tr="Kedi bahçede olur.", source_type="poem", source_note="Birisi")
    assert vs.quote_check(exact, quotes["olmak"]) == "curated"
    assert vs.quote_check(other, quotes["olmak"]) == "unverified"
    assert vs.quote_check(sense(), quotes["olmak"]) == ""
    entry = vs.VerbEntry("olmak", "ol", "быть", "to be", (1,), (), "")
    assert "known_quotes" in entry.hints([], [], quotes["olmak"])


def test_a_known_quote_is_required_and_can_sit_inside_a_scene():
    quotes = [{"text": "Ye kürküm ye!", "source_type": "proverb", "source_note": "atasözü"}]
    plain = vs.VerbSentences(senses=[sense()])
    assert any("known_quotes" in m for m in vs.check_rules(plain, None, quotes)[-1])
    scene = sense(sentence_tr="Keçi dedi: ye kürküm ye.", verb_form="ye",
                  source_type="proverb", source_note="atasözü")
    assert vs.quote_check(scene, quotes) == "curated"
    assert vs.check_rules(vs.VerbSentences(senses=[scene]), None, quotes) == {}
    assert vs.check_rules(plain) == {}  # no quotes known: nothing required


def test_missing_quote_is_not_required_on_the_last_attempt():
    entry = vs.VerbEntry("yemek", "ye", "есть", "to eat", (1,), (), "")
    quotes = [{"text": "Ye kürküm ye!", "source_type": "proverb", "source_note": "atasözü"}]
    answers = [vs.VerbSentences(senses=[sense()])] * 2
    llm = StubLLM(answers, [ok_review()])
    rec = vs.process_verb(llm, vs.Config(max_attempts=2), entry, quotes)
    assert rec["status"] == "ok" and rec["attempts"] == 2
    assert "known_quotes" in llm.calls[0][1] and "Ye kürküm ye!" in llm.calls[1][1]


def test_original_sentences_must_not_join_actions_with_ve_or_ama():
    joined = sense(sentence_tr="Fil mutfakta yoga yaptı ve çorba içti.", verb_form="yaptı")
    assert any("ve / ama" in m for m in vs.check_rules(vs.VerbSentences(senses=[joined]))[0])
    # proverbs and poem lines keep their own words
    poem = sense(sentence_tr="Yaşamak bir ağaç gibi tek ve hür.", verb_form="Yaşamak",
                 source_type="poem", source_note="Nazım Hikmet, Davet")
    assert not any("ve / ama" in m for m in vs.check_rules(vs.VerbSentences(senses=[poem])).get(0, []))
