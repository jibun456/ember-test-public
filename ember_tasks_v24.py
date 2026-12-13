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
# Expanded 2026-12-13 (Daiki: use public datasets broadly):
# - MMLU test 80, MIT. https://people.eecs.berkeley.edu/~hendrycks/
# - ARC Easy+Challenge test 80, CC BY-SA 4.0 (allenai/ai2_arc).
# - HellaSwag validation 80 (Rowan/hellaswag; HF card license
#   unstated, original project MIT).
# - BBH 80 across 23 tasks, Apache-2.0 (BIG-bench).
# - TruthfulQA 80 as 4-choice, Apache-2.0.
# - SimpleQA 80, MIT (openai/simple-evals).
# - MATH-500 80 (MATH dataset MIT; HF card license unstated),
#   boxed-answer extraction.
# - HumanEval 60, MIT; MBPP test 60, CC BY 4.0; JHumanEval 60,
#   MIT. Code scoring = run the stored tests in analysis.
# - MGSM-ja 80, CC BY-SA 4.0. JaNLI 40 balanced, CC BY-SA 4.0.
# - M-IFEval-Ja 80, Apache-2.0 (tokyotech-llm); only instruction
#   types the ja checker below implements.
# Skipped: JMMLU (CC BY-NC-ND, redistribution unclear), JFBench
# verified (constraints include LLM-judge checks), MT-Bench /
# ELYZA Tasks 100 (free-form, model judging), LongBench/RULER
# (existing long-context cells cover the axis), IFBench (no
# official HF/GitHub data found quickly).
#
# Added 2026-12-13 (llm-jp-eval remainder, rotating pool 13 -> 18,
# cells unchanged): JSeM 60 (yes/no/unknown balanced), BSD
# 3-Clause, github.com/DaisukeBekki/JSeM; JSICK test 60 balanced,
# CC BY-SA 4.0, github.com/verypluming/JSICK; JEMHopQA dev 60
# (closed-book multi-hop QA, no context), CC BY-SA 4.0,
# github.com/aiishii/JEMHopQA; MBPP-ja 60, CC BY 4.0,
# huggingface.co/datasets/llm-jp/mbpp-ja; MAWPS-ja 60,
# Apache-2.0, github.com/nlp-waseda/chain-of-thought-ja-dataset.
# MBPP prompt fixed the same day: show the first assert as an
# example (function name was missing; 46/50 wrong were NameError).
#
# Per cycle, items are sampled without replacement with seed=cycle.
# Core sources every cycle: GSM8K 3, IFEval 2 (bare/tech x
# minimal/low), JSQuAD/JNLI/JCommonsenseQA 2 each (bare/tech x
# minimal) = 32 cells. Rotating sources: 7 of the 18 expanded
# sources per cycle x 2 items x bare/tech x minimal = 28 cells.
# Total +60 cells/cycle. Scoring is mechanical only; IFEval
# checkers follow the official semantics (word counting
# approximates nltk tokenization by whitespace split).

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
# M-IFEval-Ja mechanical checker (subset; semantics follow the
# dataset's ja instruction definitions).
# ---------------------------------------------------------------------
def _ja_relation(actual, relation, target):
    return _relation_ok(actual, {"以上": "at least", "以下": "at most",
                                 "未満": "less than"}.get(relation,
                                                          relation),
                        target)


def check_mifeval_ja_one(instruction_id, kwargs, response):
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    text = response or ""
    iid = instruction_id[3:] if instruction_id.startswith("ja:") \
        else instruction_id
    if iid == "punctuation:no_comma":
        return "、" not in text
    if iid == "punctuation:no_period":
        return "。" not in text
    if iid == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"《[^》]+》", text)) >= kw["num_highlights"]
    if iid == "detectable_format:title":
        return bool(re.search(r"『[^』]+』", text))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*[・\*\-].*$", text, flags=re.MULTILINE)
        return len(bullets) == kw["num_bullets"]
    if iid == "detectable_format:number_numbered_lists":
        items = re.findall(r"^\s*\d+[.．、)]", text, flags=re.MULTILINE)
        return len(items) == kw["num_items"]
    if iid == "detectable_format:multiple_sections":
        pat = r"第\s*\d+\s*%s" % re.escape(kw["section_spliter"])
        return len(re.findall(pat, text)) >= kw["num_sections"]
    if iid == "length_constraints:number_sentences":
        n = len([x for x in re.split(r"[。！？!?\n]+", text) if x.strip()])
        return _ja_relation(n, kw["relation"], kw["num_sentences"])
    if iid == "length_constraints:number_letters":
        return _ja_relation(len(text), kw["relation"], kw["num_letters"])
    if iid == "length_constraints:number_paragraphs":
        return len([x for x in text.split("***") if x.strip()]) == \
            kw["num_paragraphs"]
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [x.strip() for x in text.split("\n\n") if x.strip()]
        return len(paras) >= kw["num_paragraphs"] and \
            kw["nth_paragraph"] <= len(paras) and \
            paras[kw["nth_paragraph"] - 1].startswith(kw["first_word"])
    if iid == "keywords:existence":
        return all(k in text for k in kw["keywords"])
    if iid == "keywords:forbidden_words":
        return all(k not in text for k in kw["forbidden_words"])
    if iid == "keywords:frequency":
        return _ja_relation(text.count(kw["keyword"]), kw["relation"],
                            kw["frequency"])
    if iid == "keywords:letter_frequency":
        return _ja_relation(text.count(kw["letter"]), kw["let_relation"],
                            kw["let_frequency"])
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]|\[.*?\]", text)) >= \
            kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        return kw["postscript_marker"] in text
    if iid == "startend:end_checker":
        return text.strip().rstrip("」").endswith(kw["end_phrase"].strip())
    if iid == "startend:quotation":
        t = text.strip()
        return t.startswith("「") and t.endswith("」")
    if iid == "startend:sentence_unified_end":
        sents = [x.strip() for x in text.split("。") if x.strip()]
        return bool(sents) and all(x.endswith(kw["ending"]) for x in sents)
    if iid == "combination:two_responses":
        parts = [x.strip() for x in text.split("******")]
        return len(parts) == 2 and parts[0] != parts[1] and all(parts)
    if iid == "detectable_format:json_format":
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            json.loads(t)
            return True
        except ValueError:
            return False
    if iid == "detectable_format:constrained_response":
        return any(o in text for o in
                   ["はい、そうです。", "いいえ、違います。",
                    "どちらとも言えません。"])
    if iid == "letters:kanji":
        n = len(re.findall(r"[\u4e00-\u9fff]", text))
        return _ja_relation(n, kw["relation"], kw["kanji_limit"])
    if iid == "letters:no_hiragana":
        return not re.search(r"[\u3040-\u309f]", text)
    if iid == "letters:no_katakana":
        return not re.search(r"[\u30a0-\u30ff]", text)
    if iid == "letters:hiragana_only":
        return bool(text.strip()) and not re.search(
            r"[^\u3040-\u309f\s、。！？「」・ー]", text)
    if iid == "letters:katakana_only":
        return bool(text.strip()) and not re.search(
            r"[^\u30a0-\u30ff\s、。！？「」・ー]", text)
    if iid == "letters:kansuuji":
        return not re.search(r"[0-9０-９]", text)
    raise ValueError("unsupported M-IFEval-Ja instruction: %s"
                     % instruction_id)


def check_mifeval_ja(item, response):
    return all(check_mifeval_ja_one(iid, kw, response)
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



def _mc_prompts(item, lang="en"):
    labels = item.get("labels") or list("ABCD")[:len(item["choices"])]
    if item["src"] == "hellaswag":
        labels = [str(i) for i in range(len(item["choices"]))]
    choices = "\n".join("%s. %s" % (lab, c)
                        for lab, c in zip(labels, item["choices"]))
    if lang == "ja":
        base = item["question"] + "\n" + choices
        tech = (base + "\n\n最後の行に「答え: 記号」の形で、"
                "選んだ選択肢の記号だけを書いてください。")
    else:
        base = item["question"] + "\n" + choices
        tech = (base + "\n\nGive the final answer on the last line "
                "in exactly this form: 答え: <label>")
    return base, tech


def _short_prompts(item):
    bare = item["question"]
    tech = (item["question"] + "\n\nAnswer briefly. Give the final "
            "answer on the last line in exactly this form: 答え: <answer>")
    return bare, tech


def _math_prompts(item):
    bare = item["question"]
    tech = (item["question"] + "\n\nSolve step by step, then give "
            "the final answer on the last line in exactly this "
            "form: 答え: <answer>")
    return bare, tech


def _code_prompts(item):
    bare = ("Complete the following Python function. Output only "
            "the code.\n\n" + item["question"])
    tech = ("Complete the following Python function so it passes "
            "hidden tests, including edge cases. Output only the "
            "complete code in one python code block.\n\n"
            + item["question"])
    return bare, tech


def _mbpp_prompts(item):
    # Fixed 2026-12-13: the original prompt omitted the function
    # name the tests call, so 46/50 wrong answers were NameError.
    # Like the official MBPP prompt, show the first assert as an
    # example; the remaining asserts stay hidden for scoring.
    example = item["test_list"][0]
    bare = (item["question"] + "\nYour code should pass this test:\n"
            + example + "\nOutput only Python code.")
    tech = (item["question"] + "\nYour code should pass this test:\n"
            + example + "\nWrite a complete Python function that "
            "also passes hidden tests, including edge cases. "
            "Output only the code in one python code block.")
    return bare, tech


def _mgsm_prompts(item):
    bare = item["question"]
    tech = (item["question"] + "\n\n段階的に計算し、最後の行に"
            "「答え: 数値」の形で最終的な数値だけを書いてください。")
    return bare, tech


def _janli_prompts(item):
    base = ("文1が正しいとき、文2は必ず正しいと言えますか。"
            "entailment（含意）か non-entailment（そうとは言えない）"
            "で答えてください。\n\n文1：" + item["sentence1"]
            + "\n文2：" + item["sentence2"])
    tech = (base + "\n\n判定基準：文1だけから文2が確実に言える場合"
            "のみentailment、それ以外はnon-entailment。"
            "最後の行に「答え: ○」の形で英語のラベルだけを"
            "書いてください。")
    return base, tech


def _jsem_prompts(item):
    base = ("文1が正しいとき、文2は必ず正しいと言えますか。"
            "次の3つから1つ選んでください：yes（言える）/ "
            "no（言えない、文1と両立しない）/ "
            "unknown（どちらとも言えない）"
            "\n\n文1：" + item["sentence1"]
            + "\n文2：" + item["sentence2"])
    tech = (base + "\n\n判定基準：文1だけから文2が確実に言える"
            "場合のみyes、文1と文2が両立しない場合のみno、"
            "どちらとも言えない場合はunknown。"
            "最後の行に「答え: ○」の形で英語のラベルだけを"
            "書いてください。")
    return base, tech


def _jemhopqa_prompts(item):
    bare = item["question"]
    tech = (item["question"] + "\n\n答えは短い名詞句で、"
            "最後の行に「答え: ○」の形で書いてください。")
    return bare, tech


def _mbpp_ja_prompts(item):
    example = item["test_list"][0]
    bare = (item["question"] + "\n次のテストを通過するコードを"
            "書いてください：\n" + example
            + "\nPythonコードだけを出力してください。")
    tech = (item["question"] + "\n次のテストを通過するコードを"
            "書いてください：\n" + example
            + "\n隠れたテスト（境界条件を含む）も通過する完全な"
            "Python関数を書き、コードブロック1つにコードだけを"
            "出力してください。")
    return bare, tech


def _mifeval_prompts(item):
    bare = item["prompt"]
    tech = (item["prompt"] + "\n\n（回答前に、上記の条件をすべて"
            "確認し、回答全体が条件を満たすようにしてください。）")
    return bare, tech

_BUILDERS = {
    "gsm8k": _gsm_prompts,
    "ifeval": _ifeval_prompts,
    "jsquad": _jsquad_prompts,
    "jnli": _jnli_prompts,
    "jcommonsenseqa": _jcqa_prompts,
    "mmlu": _mc_prompts,
    "arc": _mc_prompts,
    "hellaswag": _mc_prompts,
    "truthfulqa": _mc_prompts,
    "bbh": _short_prompts,
    "simpleqa": _short_prompts,
    "math500": _math_prompts,
    "humaneval": _code_prompts,
    "jhumaneval": _code_prompts,
    "mbpp": _mbpp_prompts,
    "mgsm_ja": _mgsm_prompts,
    "janli": _janli_prompts,
    "mifeval_ja": _mifeval_prompts,
    "jsem": _jsem_prompts,
    "jsick": _jnli_prompts,
    "jemhopqa": _jemhopqa_prompts,
    "mbpp_ja": _mbpp_ja_prompts,
    "mawps": _mgsm_prompts,
}

# Core sources every cycle; rotating sources 7-of-18 per cycle.
_CORE_PLAN = {
    "gsm8k": (3, ("minimal", "low")),
    "ifeval": (2, ("minimal", "low")),
    "jsquad": (2, ("minimal",)),
    "jnli": (2, ("minimal",)),
    "jcommonsenseqa": (2, ("minimal",)),
}
_ROTATING = ["mmlu", "arc", "hellaswag", "bbh", "truthfulqa",
             "simpleqa", "math500", "humaneval", "mbpp", "mgsm_ja",
             "janli", "jhumaneval", "mifeval_ja",
             "jsem", "jsick", "jemhopqa", "mbpp_ja", "mawps"]


def build_v24_cells(cycle, cell_factory):
    """60 cells: core 32 + rotating 28, sampled with seed=cycle."""
    pools = load_v24_data()
    rng = random.Random("v24-%d" % cycle)
    plan = dict(_CORE_PLAN)
    for src in rng.sample(_ROTATING, 7):
        plan[src] = (2, ("minimal",))
    cells = []
    for src, (count, efforts) in plan.items():
        items = rng.sample(pools[src], count)
        for item in items:
            bare, tech = _BUILDERS[src](item)
            for variant_name, prompt in (("bare", bare), ("tech", tech)):
                for effort in efforts:
                    extra = {"task": src, "item_id": str(item["id"])}
                    if src in ("ifeval", "mifeval_ja"):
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
        "jcommonsenseqa": 60, "mmlu": 80, "arc": 80, "hellaswag": 80,
        "bbh": 80, "truthfulqa": 80, "simpleqa": 80, "math500": 80,
        "humaneval": 60, "mbpp": 60, "mgsm_ja": 80, "janli": 40,
        "jhumaneval": 60, "mifeval_ja": 80,
        "jsem": 60, "jsick": 60, "jemhopqa": 60, "mbpp_ja": 60,
        "mawps": 60}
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
    for r in pools["mifeval_ja"]:
        assert isinstance(check_mifeval_ja(r, "テストです。"), bool)
    assert Counter(r["expected"] for r in pools["janli"]) == {
        "entailment": 20, "non-entailment": 20}
    for src in ("humaneval", "jhumaneval"):
        assert all(r["test"] and r["expected"] for r in pools[src])
    assert all(r["test_list"] for r in pools["mbpp"])
    # MBPP / MBPP-ja prompts must show the first assert (function
    # name) -- regression check for the 2026-12-13 design fix.
    for src in ("mbpp", "mbpp_ja"):
        for r in pools[src]:
            bare, tech = _BUILDERS[src](r)
            assert r["test_list"][0] in bare and \
                r["test_list"][0] in tech, (src, r["id"])
    assert Counter(r["expected"] for r in pools["jsem"]) == {
        "yes": 20, "no": 20, "unknown": 20}
    assert Counter(r["expected"] for r in pools["jsick"]) == {
        "entailment": 20, "neutral": 20, "contradiction": 20}
    for r in pools["mawps"]:
        float(r["expected"])
    assert check_ifeval_one("punctuation:no_comma", {}, "no commas")
    assert not check_ifeval_one("punctuation:no_comma", {}, "a, b")
    assert check_ifeval_one(
        "length_constraints:number_words",
        {"relation": "at least", "num_words": 3}, "one two three")
    # sampling: same cycle same items, different cycle different set
    def ids(cycle):
        rng = random.Random("v24-%d" % cycle)
        plan = dict(_CORE_PLAN)
        for src in rng.sample(_ROTATING, 7):
            plan[src] = (2, ("minimal",))
        return [str(i["id"]) for src, (n, _e) in plan.items()
                for i in rng.sample(pools[src], n)]
    assert ids(1) == ids(1) and ids(1) != ids(2)
    return True
