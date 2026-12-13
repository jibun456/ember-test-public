# v2.4 public-dataset tasks (added 2026-12-13, Daiki's choice 1-1):
# reduce the bias of hand-made-only tasks by mixing in items sampled
# from public benchmarks. Data lives in ember_data_v24.jsonl next to
# this module (extracted subsets, deterministic seed 20261213).
#
# Sources and licenses:
# - GSM8K test split, 80/1319 items. OpenAI grade-school-math,
#   MIT License. https://github.com/openai/grade-school-math
# - IFEval, 80/541 items (only instruction types the checker below
#   implements). Google Research instruction_following_eval,
#   Apache License 2.0.
#   https://github.com/google-research/google-research
#   (instruction_following_eval/)
# - JGLUE valid splits: JSQuAD 60, JNLI 60 (20 per label),
#   JCommonsenseQA 60. Yahoo Japan / Kawahara Lab, CC BY-SA 4.0.
#   https://github.com/yahoojapan/JGLUE
#   JSQuAD contexts are Wikipedia excerpts via JGLUE (CC BY-SA).
#
# Per cycle, items are sampled without replacement with seed=cycle,
# so the same item rarely repeats: GSM8K 4, IFEval 3, JSQuAD 3,
# JNLI 3, JCommonsenseQA 3. Conditions: bare/tech x minimal/low for
# GSM8K and IFEval (28 cells), bare/tech x minimal for JGLUE
# (18 cells); +46 cells/cycle. Scoring is mechanical only; the
# IFEval checker follows the official checker's semantics (word
# counting approximates nltk tokenization by whitespace split).

import json
import os
import random
import re

_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "ember_data_v24.jsonl")


def load_v24_data():
    pools = {}
    with open(_DATA_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pools.setdefault(row["src"], []).append(row)
    return pools


# ---------------------------------------------------------------------
# IFEval mechanical checker (semantics follow the official
# instruction_following_eval checker; Apache-2.0).
# ---------------------------------------------------------------------
def _count_words(text):
    return len(text.split())


def _count_sentences(text):
    return len([s for s in re.split(r"[.!?]+", text) if s.strip()])


def _relation_ok(actual, relation, target):
    if relation == "at least":
        return actual >= target
    if relation == "less than":
        return actual < target
    if relation == "at most":
        return actual <= target
    if relation == "around":
        return abs(actual - target) <= max(1, target // 10)
    return actual == target


def check_ifeval_one(instruction_id, kwargs, response):
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    text = response or ""
    if instruction_id == "punctuation:no_comma":
        return "," not in text
    if instruction_id == "detectable_format:number_highlighted_sections":
        found = [h for h in re.findall(r"\*[^\n\*]*\*", text)
                 if h.strip("* ").strip()]
        return len(found) >= kw["num_highlights"]
    if instruction_id == "length_constraints:number_words":
        return _relation_ok(_count_words(text), kw["relation"],
                            kw["num_words"])
    if instruction_id == "length_constraints:number_sentences":
        return _relation_ok(_count_sentences(text), kw["relation"],
                            kw["num_sentences"])
    if instruction_id == "length_constraints:number_paragraphs":
        parts = [p for p in text.split("***") if p.strip()]
        return len(parts) == kw["num_paragraphs"]
    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
        bullets += re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
        return len(bullets) == kw["num_bullets"]
    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^\n]+>>", text))
    if instruction_id == "keywords:existence":
        return all(k.lower() in text.lower() for k in kw["keywords"])
    if instruction_id == "keywords:forbidden_words":
        return all(not re.search(r"\b%s\b" % re.escape(k), text,
                                 flags=re.IGNORECASE)
                   for k in kw["forbidden_words"])
    if instruction_id == "keywords:frequency":
        n = len(re.findall(r"\b%s\b" % re.escape(kw["keyword"]), text,
                           flags=re.IGNORECASE))
        return _relation_ok(n, kw["relation"], kw["frequency"])
    if instruction_id == "keywords:letter_frequency":
        n = text.lower().count(kw["letter"].lower())
        return _relation_ok(n, kw["let_relation"], kw["let_frequency"])
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", text)) >= kw["num_placeholders"]
    if instruction_id == "detectable_content:postscript":
        marker = kw["postscript_marker"]
        return marker in text
    if instruction_id == "startend:end_checker":
        return text.strip().rstrip('"').endswith(kw["end_phrase"].strip())
    if instruction_id == "startend:quotation":
        t = text.strip()
        return t.startswith('"') and t.endswith('"') and len(t) > 1
    if instruction_id == "change_case:capital_word_frequency":
        words = [w for w in re.findall(r"[A-Za-z]+", text) if w.isupper()]
        return _relation_ok(len(words), kw["capital_relation"],
                            kw["capital_frequency"])
    if instruction_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)
    if instruction_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******")]
        return len(parts) == 2 and parts[0] != parts[1] and all(parts)
    if instruction_id == "detectable_format:multiple_sections":
        splitter = kw.get("section_spliter") or kw.get("section_splitter")
        pattern = r"^\s*%s\s*\d+" % re.escape(splitter)
        return len(re.findall(pattern, text,
                              flags=re.MULTILINE)) >= kw["num_sections"]
    if instruction_id == "detectable_format:json_format":
        t = text.strip()
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        try:
            json.loads(t)
            return True
        except ValueError:
            return False
    if instruction_id == "detectable_format:constrained_response":
        options = kw.get("options") or [
            "My answer is yes.", "My answer is no.",
            "My answer is maybe."]
        return any(o in text for o in options)
    if instruction_id == "first_word_answer:first_word_answer":
        first = re.findall(r"[A-Za-z']+", text.strip())
        return bool(first) and first[0].lower() == \
            kw["first_word"].lower()
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paras) < kw["num_paragraphs"]:
            return False
        nth = kw["nth_paragraph"]
        if nth > len(paras):
            return False
        first = re.findall(r"[A-Za-z']+", paras[nth - 1])
        return bool(first) and first[0].lower() == \
            kw["first_word"].lower()
    raise ValueError("unsupported IFEval instruction: %s" % instruction_id)


def check_ifeval(item, response):
    """All-constraints pass (prompt-level strict)."""
    return all(check_ifeval_one(iid, kw, response)
               for iid, kw in zip(item["instruction_id_list"],
                                  item["kwargs"]))


# ---------------------------------------------------------------------
# Prompt builders: bare vs tech (format/criteria made explicit).
# ---------------------------------------------------------------------
def _gsm_prompts(item):
    bare = item["question"]
    tech = (item["question"] + "\n\nSolve it step by step, then give "
            "the final numeric answer on the last line in exactly "
            "this form: 答え: <number>")
    return bare, tech


def _ifeval_prompts(item):
    bare = item["prompt"]
    tech = (item["prompt"] + "\n\n(Before answering, list every "
            "constraint stated above in your head and make sure "
            "your whole response satisfies all of them.)")
    return bare, tech


def _jsquad_prompts(item):
    base = ("以下の文章を読んで、質問に答えてください。\n\n"
            + item["context"] + "\n\n質問：" + item["question"])
    tech = (base + "\n\n答えは文章中の表現をそのまま抜き出し、"
            "最後の行に「答え: ○」の形で書いてください。")
    return base, tech


_JNLI_LABELS = "entailment（含意）/ neutral（判断できない）/ contradiction（矛盾）"


def _jnli_prompts(item):
    base = ("文1が正しいとき、文2は必ず正しいと言えますか。"
            "次の3つから1つ選んでください：" + _JNLI_LABELS
            + "\n\n文1：" + item["sentence1"]
            + "\n文2：" + item["sentence2"])
    tech = (base + "\n\n判定基準：文1だけから文2が確実に言える場合のみ"
            "entailment、文1と文2が両立しない場合のみcontradiction、"
            "どちらとも言えない場合はneutral。"
            "最後の行に「答え: ○」の形で英語のラベルだけを書いてください。")
    return base, tech


def _jcqa_prompts(item):
    choices = "\n".join("%d. %s" % (i, c)
                        for i, c in enumerate(item["choices"]))
    base = ("次の質問に最も適した選択肢を1つ選んでください。\n\n"
            + item["question"] + "\n" + choices)
    tech = (base + "\n\n最後の行に「答え: 番号」の形で、"
            "選択肢の番号（0〜4）だけを書いてください。")
    return base, tech


_BUILDERS = {
    "gsm8k": _gsm_prompts,
    "ifeval": _ifeval_prompts,
    "jsquad": _jsquad_prompts,
    "jnli": _jnli_prompts,
    "jcommonsenseqa": _jcqa_prompts,
}

# items per cycle and efforts per source
_PLAN = {
    "gsm8k": (4, ("minimal", "low")),
    "ifeval": (3, ("minimal", "low")),
    "jsquad": (3, ("minimal",)),
    "jnli": (3, ("minimal",)),
    "jcommonsenseqa": (3, ("minimal",)),
}


def build_v24_cells(cycle, cell_factory):
    """46 cells: sampled public-dataset items, seed=cycle."""
    pools = load_v24_data()
    rng = random.Random("v24-%d" % cycle)
    cells = []
    for src, (count, efforts) in _PLAN.items():
        items = rng.sample(pools[src], count)
        for item in items:
            bare, tech = _BUILDERS[src](item)
            for variant_name, prompt in (("bare", bare), ("tech", tech)):
                for effort in efforts:
                    extra = {"task": src, "item_id": str(item["id"])}
                    if src == "ifeval":
                        extra["instruction_id_list"] = \
                            item["instruction_id_list"]
                        extra["kwargs"] = item["kwargs"]
                    cells.append(cell_factory(
                        "X_%s_%s" % (src, variant_name), prompt, effort,
                        "public_v24", variant_name,
                        max_tokens=8000,
                        expected=item.get("expected", "ifeval_all"),
                        extra=extra))
    return cells


def verify_v24():
    pools = load_v24_data()
    assert {k: len(v) for k, v in pools.items()} == {
        "gsm8k": 80, "ifeval": 80, "jsquad": 60, "jnli": 60,
        "jcommonsenseqa": 60}
    # unique ids per source
    for src, rows in pools.items():
        assert len({str(r["id"]) for r in rows}) == len(rows), src
    # GSM8K expected numeric; JSQuAD answer inside context
    for r in pools["gsm8k"]:
        float(r["expected"])
    for r in pools["jsquad"]:
        assert r["expected"] in r["context"]
    # JNLI balanced
    from collections import Counter
    assert Counter(r["expected"] for r in pools["jnli"]) == {
        "entailment": 20, "neutral": 20, "contradiction": 20}
    # IFEval checker: every pooled instruction type is implemented,
    # and trivial responses do not crash it.
    for r in pools["ifeval"]:
        assert isinstance(check_ifeval(r, "test response"), bool)
    assert check_ifeval_one("punctuation:no_comma", {}, "no commas")
    assert not check_ifeval_one("punctuation:no_comma", {}, "a, b")
    assert check_ifeval_one(
        "length_constraints:number_words",
        {"relation": "at least", "num_words": 3}, "one two three")
    # sampling: same cycle same items, different cycle different set
    def ids(cycle):
        rng = random.Random("v24-%d" % cycle)
        return [str(i["id"]) for src, (n, _e) in _PLAN.items()
                for i in rng.sample(pools[src], n)]
    assert ids(1) == ids(1) and ids(1) != ids(2)
    return True
