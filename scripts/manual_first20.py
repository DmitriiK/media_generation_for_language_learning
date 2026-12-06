"""Hand-written example sentences for the first 20 verbs (no LLM calls).

Validates them with the pipeline's own rule checks and writes the same output files:
    uv run python scripts/manual_first20.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import verb_sentences as vs  # noqa: E402

QUOTES = vs.load_quotes(vs.DEFAULT_QUOTES)


def S(sense_en, sense_ru, tr, form, features, ru, en, src="original", note=""):
    return vs.Sense(
        sense_en=sense_en, sense_ru=sense_ru, from_input=True, sentence_tr=tr, verb_form=form,
        grammar_features=features, translation_ru=ru, translation_en=en,
        source_type=src, source_note=note,
    )


DATA = {
    "olmak": [
        S("to be", "быть", "Yarın sahilde hava çok sıcak olacak.", "olacak",
          ["future -(y)AcAk", "locative -DA"],
          "Завтра на пляже будет очень жарко.", "Tomorrow the weather at the beach will be very hot."),
        S("to become", "становиться", "Damlaya damlaya göl olur.", "olur",
          ["aorist -(A/I)r", "-(y)A -(y)A repetition"],
          "Капля за каплей становится озером.", "Drop by drop, it becomes a lake.",
          "proverb", "atasözü"),
    ],
    "yapmak": [
        S("to make", "делать", "Annem mutfakta bize pasta yapıyor.", "yapıyor",
          ["present continuous -(I)yor", "locative -DA", "dative -(y)A", "possessive -(I)m"],
          "Мама делает нам торт на кухне.", "My mother is making us a cake in the kitchen."),
        S("to do", "делать (выполнять)", "Öğrenci okuldan sonra ödevini yapmalı.", "yapmalı",
          ["necessity -mAlI", "ablative -DAn", "accusative -(y)I", "possessive -(s)I"],
          "Ученик должен сделать домашнее задание после школы.",
          "The student must do his homework after school."),
    ],
    "etmek": [
        S("to do (with nouns)", "делать (со словами)", "Çocuk parmağıyla kuşa işaret ediyor.", "işaret ediyor",
          ["present continuous -(I)yor", "instrumental -(y)lA", "dative -(y)A", "possessive -(s)I"],
          "Ребёнок показывает пальцем на птицу.", "The child is pointing at the bird with his finger."),
    ],
    "demek": [
        S("to say", "сказать", "Küçük kız öğretmenine \"Günaydın\" dedi.", "dedi",
          ["definite past -DI", "dative -(y)A", "possessive -(s)I"],
          "Маленькая девочка сказала своему учителю: «Доброе утро».",
          "The little girl said \"Good morning\" to her teacher."),
    ],
    "gelmek": [
        S("to come", "приходить", "Çocuk koşarak annesinin yanına geldi.", "geldi",
          ["-(y)ArAk", "definite past -DI", "genitive -(n)In", "dative -(y)A"],
          "Ребёнок пришёл к маме бегом.", "The child came to his mother running."),
    ],
    "gitmek": [
        S("to go", "идти", "Ali her sabah otobüsle okula gidiyor.", "gidiyor",
          ["present continuous -(I)yor", "instrumental -(y)lA", "dative -(y)A"],
          "Али каждое утро ездит в школу на автобусе.", "Ali goes to school by bus every morning."),
        S("to leave", "уходить", "Yağmur başlamadan önce herkes parktan gitti.", "gitti",
          ["-mAdAn önce", "definite past -DI", "ablative -DAn"],
          "Все ушли из парка до начала дождя.", "Everyone left the park before the rain started."),
    ],
    "bilmek": [
        S("to know", "знать", "Çok yaşayan bilmez, çok gezen bilir.", "bilmez",
          ["participle -An", "negative aorist -mAz", "aorist -(A/I)r"],
          "Кто много живёт, не знает; кто много путешествует, знает.",
          "He who lives long does not know; he who travels much knows.",
          "proverb", "atasözü"),
        S("to know how to", "уметь", "Dedem balık tutmayı çok iyi biliyor.", "biliyor",
          ["present continuous -(I)yor", "verbal noun -mA", "accusative -(y)I", "possessive -(I)m"],
          "Мой дедушка очень хорошо умеет ловить рыбу.", "My grandfather knows how to fish very well."),
    ],
    "görmek": [
        S("to see", "видеть", "Çocuk pencereden karın yağdığını gördü.", "gördü",
          ["noun clause -DIğI", "definite past -DI", "ablative -DAn", "genitive -(n)In"],
          "Ребёнок увидел из окна, что идёт снег.", "The child saw from the window that it was snowing."),
    ],
    "vermek": [
        S("to give", "давать", "Küçük kız kediye süt vermek istiyor.", "vermek istiyor",
          ["wanting -mAk istemek", "dative -(y)A"],
          "Маленькая девочка хочет дать кошке молоко.", "The little girl wants to give the cat some milk."),
    ],
    "almak": [
        S("to buy", "покупать", "Annem pazardan domates aldı.", "aldı",
          ["definite past -DI", "ablative -DAn", "possessive -(I)m"],
          "Мама купила помидоры на рынке.", "My mother bought tomatoes at the market."),
        S("to take", "брать", "Misafir sepetten bir elma alabilir.", "alabilir",
          ["ability -(y)Abil-", "aorist -(A/I)r", "ablative -DAn"],
          "Гость может взять яблоко из корзины.", "The guest can take an apple from the basket."),
    ],
    "bulmak": [
        S("to find", "находить", "Su akar, yolunu bulur.", "bulur",
          ["aorist -(A/I)r", "possessive -(n)Un", "accusative -(y)I"],
          "Вода течёт и находит свой путь.", "Water flows and finds its way.",
          "proverb", "atasözü"),
    ],
    "başlamak": [
        S("to begin", "начинать", "Çocuklar parkta futbol oynamaya başladı.", "başladı",
          ["verbal noun -mA + dative -(y)A", "definite past -DI", "plural -lAr", "locative -DA"],
          "Дети начали играть в футбол в парке.", "The children started playing football in the park."),
    ],
    "istemek": [
        S("to want", "хотеть", "Kız kardeşim yeni bir bisiklet istiyor.", "istiyor",
          ["present continuous -(I)yor", "possessive -(I)m"],
          "Моя сестра хочет новый велосипед.", "My sister wants a new bicycle."),
        S("to request", "просить", "Müşteri garsondan hesap istedi.", "istedi",
          ["definite past -DI", "ablative -DAn"],
          "Клиент попросил у официанта счёт.", "The customer asked the waiter for the bill."),
    ],
    "sormak": [
        S("to ask", "спрашивать", "Sora sora Bağdat bulunur.", "sora",
          ["-(y)A -(y)A repetition", "passive -(I)n-", "aorist -(A/I)r"],
          "Расспрашивая, и до Багдада дойдёшь.", "By asking around, you can find even Baghdad.",
          "proverb", "atasözü"),
    ],
    "söylemek": [
        S("to say, to tell", "сказать", "Kız taksiciye adresi söylemeli.", "söylemeli",
          ["necessity -mAlI", "dative -(y)A", "accusative -(y)I"],
          "Девушка должна сказать таксисту адрес.", "The girl must tell the taxi driver the address."),
    ],
    "konuşmak": [
        S("to speak", "разговаривать", "Yaşlı adam parkta komşusuyla konuşuyor.", "konuşuyor",
          ["present continuous -(I)yor", "locative -DA", "instrumental -(y)lA", "possessive -(s)I"],
          "Пожилой мужчина разговаривает в парке с соседом.",
          "The old man is talking with his neighbour in the park."),
    ],
    "anlamak": [
        S("to understand", "понимать", "Turist menüyü anlayamıyor.", "anlayamıyor",
          ["inability -(y)AmA-", "present continuous -(I)yor", "accusative -(y)I"],
          "Турист не может понять меню.", "The tourist cannot understand the menu."),
    ],
    "anlatmak": [
        S("to tell", "рассказывать", "Dedem çocuklara eski bir hikâye anlatıyor.", "anlatıyor",
          ["present continuous -(I)yor", "dative -(y)A", "plural -lAr", "possessive -(I)m"],
          "Дедушка рассказывает детям старую историю.",
          "My grandfather is telling the children an old story."),
        S("to explain", "объяснять", "Öğretmen soruyu tahtada öğrencilere anlattı.", "anlattı",
          ["definite past -DI", "accusative -(y)I", "locative -DA", "dative -(y)A"],
          "Учитель объяснил ученикам задачу у доски.",
          "The teacher explained the problem to the students at the board."),
    ],
    "düşünmek": [
        S("to think", "думать", "Bin düşün, bir söyle.", "düşün",
          ["imperative", "numerals bin / bir"],
          "Тысячу раз подумай, один раз скажи.", "Think a thousand times, speak once.",
          "proverb", "atasözü"),
    ],
    "sevmek": [
        S("to love", "любить", "Gülü seven dikenine katlanır.", "seven",
          ["participle -An", "accusative -(y)I", "dative -(y)A", "possessive -(s)I"],
          "Кто любит розу, терпит её шипы.", "Whoever loves the rose puts up with its thorns.",
          "proverb", "atasözü"),
        S("to like", "любить (еду)", "Kardeşim çikolatalı pastayı çok seviyor.", "seviyor",
          ["present continuous -(I)yor", "accusative -(y)I", "possessive -(I)m", "-lI (with)"],
          "Мой брат очень любит шоколадный торт.", "My little brother likes chocolate cake very much."),
    ],
}


def main():
    entries = {e.verb: e for e in vs.load_verbs(vs.DEFAULT_INPUT)}
    order = list(entries)[:20]
    assert order == list(DATA), (order, list(DATA))
    records, bad = {}, 0
    for verb in order:
        entry = entries[verb]
        result = vs.VerbSentences(senses=DATA[verb])
        problems = vs.check_rules(result, entry)  # a quote is a bonus, not required
        if problems:
            bad += 1
            print("RULE PROBLEMS", verb, problems)
        records[verb] = {
            "ids": list(entry.ids), "verb": verb, "root": entry.root,
            "input_ru": entry.ru, "input_en": entry.en,
            "status": "ok" if not problems else "needs_review", "attempts": 1,
            "issues": [f"{k}: {m}" for k, ms in problems.items() for m in ms],
            "grammar_focus": [], "model": "manual", "reviewed": False,
            "senses": [
                {**s.model_dump(), "quote_check": vs.quote_check(s, QUOTES.get(verb, []))}
                for s in result.senses
            ],
        }
    out = vs.DEFAULT_OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "verb_sentences.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    )
    rows = vs.write_exports(out, list(entries.values()), records)
    print(f"{len(order)} verbs, {len(rows)} sentences, {bad} with rule problems")


if __name__ == "__main__":
    main()
