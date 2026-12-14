#!/usr/bin/env python3
"""Muse Ember 1.1 continuous verification loop v2.4 (GitHub Actions).

Parallel version: ThreadPoolExecutor (default 16 workers) behind a dual
token bucket capped at 100 requests/min and ~2.4M estimated tokens/min,
under the 150 RPM / 3M TPM team rate limit. HTTP 429 triggers a shared
cooldown plus exponential backoff retries; every 429 is counted and the
retry count is recorded per call.

Cells per cycle (404 on odd cycles, 398 on even cycles):
- Legacy 54 (continuity): A2/B2/C2 bare vs technique x 6 reasoning
  levels (36), smoke 2+2 x 6 levels (6), six probes x minimal/max (12).
- Practical 16: D1 digest drafting bare/tech x minimal/medium (4,
  max_tokens=8000 since v2.2; 2000 starved medium reasoning),
  D2 duplicate-check 4 pairs bare/tech x minimal (8),
  D3 classification bare/tech x minimal/medium (4, max_tokens=8000).
- Practical hard 24 (v2.2): D4 boundary duplicate-check 8 pairs
  bare/tech x minimal (16), D5 boundary-heavy classification of 16
  titles bare/tech x minimal/medium (4), D6 digest with duplicate
  merging + tag ordering + 80-char lines + URLs bare/tech x
  minimal/medium (4). D5/D6 max_tokens=8000.
- Long context 6 on odd cycles only (v2.2; v2.1 was 100% at every
  length): needle extraction at ~100k/200k target tokens x needle
  position head/middle/tail x minimal. Even cycles have none.
- Hard reasoning 84: 8 machine-checkable hard tasks (logic ordering,
  multi-bug code fix, multi-step rates, knapsack, document inference,
  shortest route, top-k code, mixture) compared by achievement method
  at effort=low: bare / decompose / self-verify / spec / few-shot /
  format (48); by reasoning effort with bare prompt: minimal/medium/
  high/max (32; low is the bare cell above); plus max_tokens 4000 vs
  12000 comparison on 4 tasks at bare/low (4). Hard tasks otherwise
  use max_tokens=12000 so reasoning does not run out of output budget
  (v1 analysis: empty answers at max with max_tokens=4000).
- Japanese reading 60 (v2.1; max effort dropped in v2.3, it was
  ~100% at every effort and only added cost/empty-answer risk):
  6 complex-Japanese tasks x 5 prompt constructions
  (raw prose / bullets / table / few-shot / organize-first) x
  minimal/medium, max_tokens=8000.
- Hard reasoning harder set 60 (v2.2): 6 tasks (constraint
  assignment, 14-item knapsack, stateful loan calculation, 6-person
  ordering, larger shortest path, multi-bug duration parser) x
  6 methods at low (36) plus bare x minimal/medium/high/max (24),
  max_tokens=12000. v2.1 hard tasks hit the ceiling (~100%), so
  these aim below it.
- Japanese reading harder set 60 (v2.2; max dropped in v2.3 as
  above): 6 tasks x 5 constructions x minimal/medium,
  max_tokens=12000.
- Practical diversification 40 (v2.3): 10 work-like tasks (meeting
  memo extraction, inquiry triage + reply draft, table aggregation /
  anomaly, schedule conflict, spec-change impact, log analysis,
  telework eligibility, job-skill matching, delivery duplicate check,
  ticket ordering) x bare/technique x minimal/low, max_tokens=8000.
  Each task has 3 data variants rotated by cycle, so wording is not
  repeated every cycle. Expected final-line answers are computed
  from structured data and re-verified in --selftest.
- Public datasets 60 (v2.4): core GSM8K/IFEval/JSQuAD/JNLI/
  JCommonsenseQA every cycle (32 cells) + 7 of 13 rotating sources
  (MMLU/ARC/HellaSwag/BBH/TruthfulQA/SimpleQA/MATH-500/HumanEval/
  MBPP/MGSM-ja/JaNLI/JHumanEval/M-IFEval-Ja, 28 cells), sampled per
  cycle (seed=cycle) from ember_data_v24.jsonl pools.
  Sources/licenses in ember_tasks_v24.py.

Temperature alternates per cycle (default / 0.7) if supported.
Cell order is shuffled each cycle. Every call is one JSON line in
results-<run-start>.jsonl (legacy fields plus meta/max_tokens/
retries_429), committed/pushed after each cycle. results.json keeps
the legacy summary keys plus design fields.

Guards:
- Time budget EMBER_BUDGET_MIN (default 350 min, just under the 6h Actions limit).
- Converted-cost cap EMBER_COST_CAP_USD (default 50; billing disabled
  and free period, so this should not stop a run).
- After 2026-12-16 17:00 JST (reported free-period end) only one cycle
  runs, unless a file named CONTINUE_AFTER_FREE exists in the repo.
- Concurrency EMBER_CONCURRENCY (default 16), EMBER_RPM (default 100;
lowered from 120 in v2.3 after HTTP 429 appeared from 2026-12-12
evening at ~115 calls/min sustained, under the 150 RPM limit).

Estimated cycle time: ~400 cells at 100 RPM is at least ~240s of
rate budget; with latency tails, roughly 4-4.5 min per cycle, i.e.
about 75 cycles per 350-min run.

The key comes only from META_MODEL_API_KEY (Actions secret). Never
print it. Run with --selftest for offline checks (no API calls).
"""
import concurrent.futures
import itertools
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL = "muse-ember-1.1"
ENDPOINT = "https://api.meta.ai/v1/chat/completions"
MAX_TOKENS = 4000
PRICE_IN_PER_1M = 0.07
PRICE_OUT_PER_1M = 0.35
LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"]
FREE_END_UTC = "2026-12-16T08:00:00Z"  # 17:00 JST, reported, unconfirmed

TEXT_A2 = ("ソニーは2026年5月30日、ワイヤレスノイズキャンセリングヘッドホン"
           "「WH-1000XM6」を発売した。価格は59,400円（税込）で、カラーはブラック、"
           "プラチナシルバー、ミッドナイトブルーの3色展開。連続再生時間は最大30時間で、"
           "急速充電は3分で約3時間再生できる。旧モデル「WH-1000XM5」は2022年9月9日に"
           "44,000円で発売され、連続再生時間は最大30時間だった。同社は同日、"
           "ポータブルスピーカー「SRS-XG300」も33,000円で発売した。XM6は8個のマイクを"
           "搭載し、業界最高クラスのノイズキャンセリング性能をうたう。"
           "販売は全国の家電量販店と直販サイトで行う。")

TEXT_B2 = ("2026年12月、国内の半導体メーカー3社は、次世代パワー半導体の量産に向けた"
           "協業を発表した。量産開始は2027年春を予定し、電気自動車や再生可能"
           "エネルギー向けの需要増に対応する。投資額は3社合計で約4,000億円で、"
           "研究開発費も別途500億円を投じる。工場は熊本県に新設し、雇用は約1,200人を"
           "見込む。政府も補助金で支援する方針で、国内サプライチェーンの強化を目指す。"
           "3社は2030年までに海外への輸出も検討しており、米国と欧州での販売網の整備を"
           "進める。量産品はまず国内の自動車メーカーへ供給し、その後、産業機器向けにも"
           "広げる計画だ。")

CODE_C = ("def find_max(numbers):\n"
          "    max_value = 0\n"
          "    for n in numbers:\n"
          "        if n > max_value:\n"
          "            max_value = n\n"
          "    return max_value")

PROMPTS = {
    "A2_bare": ("以下の文章から「WH-1000XM6」の商品名・価格（円）・発売日・"
                "カテゴリ・重量（g）を抽出し、JSONで出力してください。\n\n" + TEXT_A2),
    "A2_tech": ("あなたは商品情報の抽出担当です。以下の文章から情報を抽出し、"
                "指定のJSONスキーマで出力してください。\n\n"
                "【スキーマ】\n"
                "{\"name\": \"商品名（文字列）\", \"price\": \"価格の数字のみ（数値、カンマ・円・税込を除く）\", "
                "\"release_date\": \"発売日（YYYY-MM-DD形式の文字列）\", \"category\": \"カテゴリ（文字列）\", "
                "\"weight_grams\": \"重量（g、数値。書かれていない場合はnull）\"}\n\n"
                "【例】\n"
                "文章：「任天堂は家庭用ゲーム機「Nintendo Switch 2」を2025年6月5日に発売した。価格は49,980円（税込）。」\n"
                "出力：{\"name\": \"Nintendo Switch 2\", \"price\": 49980, \"release_date\": \"2025-06-05\", \"category\": \"家庭用ゲーム機\", \"weight_grams\": null}\n\n"
                "【ルール】\n"
                "- 不明な項目はnullにする。推測で埋めない。\n"
                "- 余計なキーを追加しない。\n"
                "- 価格は数字のみ。日付はYYYY-MM-DD形式。\n"
                "- 出力前に、JSONとして有効か・5つのキーがすべてあるか確認してください。"
                "確認が済んでから、最終出力（JSONのみ）を返してください。説明文は不要です。\n\n"
                "【文章】\n" + TEXT_A2),
    "B2_bare": ("以下の文章を4つの箇条書きで要約してください。"
                "各項目は30文字以内にしてください。協業と2027年春の量産開始、"
                "投資約4,000億円、熊本の工場と雇用約1,200人、政府の補助金の4点を"
                "含めてください。\n\n" + TEXT_B2),
    "B2_tech": ("次の手順で要約してください。\n"
                "手順1：文章から重要な事実を4つ抜き出す。\n"
                "手順2：各事実を30文字以内の1行に圧縮する。\n"
                "手順3：各行の文字数を数える。30文字を超える行があれば短くし直す。\n\n"
                "【制約】\n"
                "- 事実のみ。推測や意見を加えない。\n"
                "- 含めるべき要点：協業と2027年春の量産開始、投資約4,000億円、"
                "熊本の工場と雇用約1,200人、政府の補助金。\n"
                "- 最終出力は4行の箇条書きのみ。見出しや説明は不要。\n\n"
                "【文章】\n" + TEXT_B2),
    "C2_bare": ("次のPython関数のバグを修正してください。テスト：find_max([-3, -1, -7]) は "
                "-1 を返すべきですが、現在は 0 を返します。"
                "修正した関数だけをコードブロックで出力してください。\n\n"
                "```python\n" + CODE_C + "\n```"),
    "C2_tech": ("あなたはPythonのコードレビュー担当です。次の関数のバグを修正してください。\n\n"
                "【制約】\n"
                "- 修正は最小限にする。関数の名前・引数・戻り値の型を変えない。\n"
                "- テスト：find_max([-3, -1, -7]) は -1 を返すべきだが、現在は 0 を返す。"
                "find_max([1, 5, 3]) は 5、find_max([7]) は 7、find_max([3, 3, 3]) は 3、"
                "find_max([]) は None を返すべき。\n\n"
                "【手順】\n"
                "1. バグの原因を特定する。\n"
                "2. 最小限の修正をする。\n"
                "3. 修正後、テストケースを頭の中で実行し、期待値になることを確認する。"
                "空リストでは None を返すこと。\n"
                "4. 確認が済んでから、修正した関数だけをコードブロックで出力する。説明文は不要。\n\n"
                "```python\n" + CODE_C + "\n```"),
    "P1_math": ("ある店ではりんごが1個120円、みかんが1個80円です。"
                "りんご7個とみかん13個を買い、2000円札で払いました。"
                "お釣りはいくらですか。数字だけを答えてください。"),
    "P2_format": ("次の単語をすべて含む文を1文だけ書いてください：海、電車、約束。"
                  "説明は不要です。"),
    "P3_extract": ("以下の文章から、会議の日時・場所・参加者数を抽出し、"
                   "JSONで出力してください。キーは datetime, place, attendees。"
                   "書かれていない項目はnullにしてください。\n\n"
                   "次回の定例会議は2026年12月18日14時から、本社3階の会議室Bで"
                   "開催します。資料は前日までに共有してください。"
                   "なお、前回は12月4日にオンラインで開催し、9名が参加しました。"),
    "P4_code": ("次のPython関数のバグを修正してください。テスト："
                "sum_range(1, 5) は 15 を返すべきですが、現在は 10 を返します。"
                "修正した関数だけをコードブロックで出力してください。\n\n"
                "```python\ndef sum_range(start, end):\n    total = 0\n"
                "    for n in range(start, end):\n        total += n\n"
                "    return total\n```"),
    "P5_logic": ("A、B、Cの3人がいます。AはBより背が高いです。"
                "CはAより背が高いです。いちばん背が低いのは誰ですか。"
                "名前だけを答えてください。"),
    "P6_summary": ("以下の文章を2行で要約してください。各行は20文字以内にし、"
                   "「新工場」と「2028年」を含めてください。\n\n"
                   "同社は2028年に国内へ新工場を建設し、生産能力を現在の"
                   "1.5倍に引き上げる計画を発表した。投資額は約800億円で、"
                   "地元では約600人の雇用が見込まれている。"),
}

CORE = ["A2_bare", "A2_tech", "B2_bare", "B2_tech", "C2_bare", "C2_tech"]
PROBES = ["P1_math", "P2_format", "P3_extract", "P4_code", "P5_logic",
          "P6_summary"]

# ---------------------------------------------------------------------
# Practical tasks (synthetic data only; no personal or private data).
# Scoring: D1 line count / tags / URLs / char limits; D2 label match;
# D3 per-line category match against D3_EXPECTED.
# ---------------------------------------------------------------------
D1_ITEMS = [
    ("AI関連", "小型LLM「Ember 1.1」が無料期間を12月15日まで延長、"
     "推論コストは従来比で約3割低下した。", "https://example.com/news/ember"),
    ("AI関連", "Microsoft 365 Copilotに会議要約の自動配布機能が追加され、"
     "来月から順次展開される。", "https://example.com/news/copilot"),
    ("GPU", "RTX 5080の国内最安値が29万8,000円に下落し、在庫も回復傾向にある。",
     "https://example.com/news/rtx5080"),
    ("心理学", "睡眠不足は他者の表情の読み取り精度を下げるという実験結果が"
     "学術誌に掲載された。", "https://example.com/news/sleep"),
    ("お金の稼ぎ方", "デジタル素材の販売プラットフォームで、AI生成素材の"
     "表示義務が来春から始まる。", "https://example.com/news/materials"),
    ("GPU", "GDDR7メモリの価格が前月比で2%上昇し、グラフィックカードの"
     "値上げ圧力が続いている。", "https://example.com/news/gddr7"),
]
D1_BODY = "\n".join(
    "%d. [%s] %s 出典: %s" % (i + 1, tag, text, url)
    for i, (tag, text, url) in enumerate(D1_ITEMS))
D1_RULES = ("条件：各項目を1行で書き、行頭に[タグ]を付け、出典URLをそのまま"
            "含めること。各行は90文字以内、全体は6行以内。項目を省略しないこと。"
            "元の文章にない事実を加えないこと。")
D1_PROMPTS = {
    "D1_bare": ("以下のニュース項目を、配信投稿の文面にまとめてください。\n"
                + D1_RULES + "\n\n" + D1_BODY),
    "D1_tech": ("次の手順で配信投稿を作成してください。\n"
                "手順1：各項目の要点を1文に圧縮する。\n"
                "手順2：行頭に[タグ]を付け、末尾に出典URLを付ける。\n"
                "手順3：全6項目あるか、各行90文字以内か、URLが元のままか確認する。"
                "違反があれば直す。\n" + D1_RULES +
                "\n最終出力は投稿文のみ。見出しや説明は不要。\n\n" + D1_BODY),
}

# (article A, article B, expected label) -- 同一 = same event, same facts.
D2_PAIRS = [
    ("国内メーカーが次世代GPUの発売を来年3月に延期すると発表した。"
     "理由はメモリ供給の逼迫で、価格は据え置く。",
     "次世代GPUの発売時期が来年3月にずれ込む見通しとなった。"
     "メモリ不足が原因で、価格は変わらないという。", "同一"),
    ("同社は新型ノートPCを今月発売した。価格は18万円で、重さは1.1kg。",
     "同社は新型タブレットを来月発売する。価格は9万円で、重さは480g。",
     "別"),
    ("人気モデルXの価格が12月1日から9,800円に改定された。",
     "人気モデルXの価格が12月1日から10,800円に改定された。", "別"),
    ("A study found that short naps improve memory consolidation in adults.",
     "短い昼寝が成人の記憶の定着を改善するという研究結果が発表された。",
     "同一"),
]
D2_CRITERIA = ("判定基準：「同一」は同じ出来事で、数値・日付・対象などの事実が"
               "一致する場合のみ。対象や数値が違う、別の出来事の場合は「別」。"
               "言い回しや言語の違いだけでは「別」にしない。")
D2_PROMPTS = {}
for _i, (_a, _b, _label) in enumerate(D2_PAIRS):
    _body = "記事1：%s\n記事2：%s" % (_a, _b)
    _fmt = "1行目に「同一」か「別」だけを書き、2行目に理由を30文字以内で書いてください。"
    D2_PROMPTS["D2_pair%d_bare" % (_i + 1)] = (
        "次の2件の記事は同一内容ですか。\n" + _fmt + "\n\n" + _body)
    D2_PROMPTS["D2_pair%d_tech" % (_i + 1)] = (
        "次の2件の記事が同一内容か判定してください。\n" + D2_CRITERIA +
        "\n手順：対象・出来事・数値・日付をそれぞれ比べ、すべて一致するか確認する。\n"
        + _fmt + "\n\n" + _body)

D3_TITLES = [
    "ローカルLLMの量子化で推論速度が2倍に",
    "RTX 5090の在庫が国内店舗で復活",
    "先延ばし癖と自己肯定感の関係を調べた研究",
    "電子書籍の印税率を比較してみた",
    "M365 Copilotのプロンプト集が公開",
    "RX 7900 XTXの価格推移まとめ",
    "返報性の原理を使った交渉術",
    "フリー素材サイトの商用利用条件の違い",
]
D3_EXPECTED = ["AI関連", "GPU", "心理学", "お金の稼ぎ方",
               "AI関連", "GPU", "心理学", "お金の稼ぎ方"]
D3_BODY = "\n".join("%d. %s" % (i + 1, t) for i, t in enumerate(D3_TITLES))
D3_PROMPTS = {
    "D3_bare": ("次の記事タイトルを「AI関連」「お金の稼ぎ方」「心理学」「GPU」"
                "「その他」のどれかに分類してください。"
                "各行に「番号: カテゴリ」の形で8行だけ出力してください。\n\n"
                + D3_BODY),
    "D3_tech": ("記事タイトルを分類してください。\n"
                "【カテゴリの定義】\n"
                "- AI関連：LLM・生成AI・CopilotなどのAI技術や活用\n"
                "- お金の稼ぎ方：副業・販売・収益化・素材の利用条件\n"
                "- 心理学：心理現象・行動・交渉術などの研究や知見\n"
                "- GPU：グラフィックカードの在庫・価格・仕様\n"
                "- その他：上記のどれにも当てはまらないもの\n"
                "【例】「ChatGPTの新機能まとめ」→ AI関連\n"
                "各行に「番号: カテゴリ」の形で8行だけ出力してください。"
                "説明は不要です。\n\n" + D3_BODY),
}

# ---------------------------------------------------------------------
# Hard reasoning tasks: machine-checkable answers, compared by
# achievement method (bare/decompose/self-verify/spec/few-shot/format)
# and by reasoning effort. Expected answers are verified in --selftest
# by brute force / direct computation where applicable.
# ---------------------------------------------------------------------
HARD = {
    "H1_order": {
        "body": ("A、B、C、D、Eの5人が徒競走をしました。同着はいません。"
                 "次のことが分かっています。\n"
                 "- AはBより前にゴールした\n"
                 "- CはDの直後にゴールした\n"
                 "- Eは1位でも5位でもない\n"
                 "- BはEより前にゴールした\n"
                 "1位から5位までの順序を答えてください。"),
        "expected": "ABEDC",
        "spec": ("制約の言い換え：「直後」は順位がちょうど1つ後ろという意味です。"
                 "5人全員が1回ずつ現れ、条件をすべて満たす順序は1つだけです。"),
        "fewshot": ("例：X、Y、Zの3人で「XはYより前」「Zは1位でも3位でもない」"
                    "「YはZより前」なら、順序はXYZです。\n\n"),
        "format": "最終行に「答え: ABCDE」の形（実際の順序）で書いてください。",
    },
    "H2_merge": {
        "body": ("次のPython関数は区間のリストを統合するはずですが、バグが"
                 "複数あります。テスト：merge_intervals([[1, 10], [2, 3],"
                 " [8, 12]]) は [[1, 12]] を返すべきですが、現在は"
                 " [[1, 3], [8, 12]] を返します。"
                 "修正した関数だけをコードブロックで出力してください。\n\n"
                 "```python\n"
                 "def merge_intervals(intervals):\n"
                 "    intervals.sort(key=lambda x: x[0])\n"
                 "    merged = []\n"
                 "    for start, end in intervals:\n"
                 "        if merged and start < merged[-1][1]:\n"
                 "            merged[-1][1] = end\n"
                 "        else:\n"
                 "            merged.append([start, end])\n"
                 "    return merged\n```"),
        "expected": "code:merge_intervals",
        "spec": ("仕様：区間は[start, end]で、端点で接する区間（例 [1,2]と[2,3]）も"
                 "統合します。内包される区間（例 [1,10]と[2,3]）では外側のendを"
                 "維持します。空リストは空リストを返します。入力順は任意です。"
                 "テスト：[[1,10],[2,3]]→[[1,10]]、[[1,2],[2,3]]→[[1,3]]、"
                 "[[5,7],[1,3]]→[[1,3],[5,7]]、[]→[]。"),
        "fewshot": ("例：区間統合では、重なる区間はendの大きい方まで伸ばします。"
                    "[[1,5],[3,4]] は [[1,5]] で、[[1,4]] にはなりません。\n\n"),
        "format": "修正した関数だけをコードブロックで出力してください。説明は不要です。",
    },
    "H3_rates": {
        "body": ("水槽に、A管は6時間で満水にし、B管は4時間で満水にします。"
                 "排水管は12時間で満水の水槽を空にします。空の水槽に、まず"
                 "A管とB管だけを1時間開き、その後は排水管も開いたままに"
                 "しました。満水になるまで合計何時間何分かかりますか。"),
        "expected": "2時間45分",
        "spec": ("各管の働きは1時間あたりの割合で表せます。排水管は負の割合です。"
                 "答えは「○時間○分」の形で答えてください。"),
        "fewshot": ("例：1時間に水槽の1/2入る管と1/3入る管を同時に開くと、"
                    "1時間で5/6入り、満水まで6/5時間です。\n\n"),
        "format": "最終行に「答え: ○時間○分」の形で書いてください。",
    },
    "H4_knapsack": {
        "body": ("容量15kgの袋に、次の品物を入れて価値の合計を最大にします。"
                 "品物は分割できません。\n"
                 "A: 3kg 価値5 / B: 4kg 価値5 / C: 5kg 価値7 / D: 2kg 価値3 /"
                 " E: 6kg 価値8 / F: 3kg 価値6 / G: 4kg 価値4 / H: 5kg 価値6\n"
                 "選ぶ品物と価値の合計を答えてください。"),
        "expected": "ABCF 23",
        "spec": ("重さの合計は15kg以下でなければなりません。価値の合計が最大に"
                 "なる組み合わせは1つだけです。"),
        "fewshot": ("例：容量5kgで「X: 2kg 価値3 / Y: 3kg 価値4 / Z: 4kg 価値5」"
                    "なら、最適はXとYで価値7です（Z単独の価値5より大きい）。\n\n"),
        "format": "最終行に「答え: 品物の記号をアルファベット順に並べたもの 価値の合計」の形で書いてください。",
    },
    "H5_doc": {
        "body": ("以下の補助金制度の説明を読み、質問に答えてください。\n\n"
                 "【制度】\n"
                 "- 補助率は対象経費の1/2。ただし従業員50人以下の事業者は2/3。\n"
                 "- 補助額の上限は300万円。\n"
                 "- 対象は2026年4月1日以降に導入した設備のみ。\n"
                 "- 中古設備は対象外。\n"
                 "- ソフトウェア費用は50万円まで対象経費に含めることができる。\n"
                 "- 補助額は万円未満を切り捨てる。\n\n"
                 "【申請者】従業員42人の事業者が2026年5月10日に設備を導入した。"
                 "設備費は420万円で、そのうち70万円は中古設備の費用である。"
                 "あわせてソフトウェア費用90万円がかかった。\n\n"
                 "質問：補助額はいくらですか。"),
        "expected": "266万円",
        "spec": ("対象経費・補助率・上限・切り捨ての順に適用してください。"
                 "関係する条項をすべて使う必要があります。"),
        "fewshot": ("例：対象経費が90万円で補助率1/2、上限300万円なら、"
                    "補助額は45万円です。\n\n"),
        "format": "最終行に「答え: ○万円」の形で書いてください。",
    },
    "H6_route": {
        "body": ("都市Sから都市Tへ移動します。道と所要時間（分）は次のとおりです。\n"
                 "S-A: 4 / S-B: 2 / A-C: 3 / B-C: 1 / B-D: 5 / C-D: 2 /"
                 " C-T: 6 / D-T: 3 / A-D: 7 / S-D: 9\n"
                 "最短の経路と合計時間を答えてください。"),
        "expected": "S-B-C-D-T 8分",
        "spec": ("同じ都市を2回通る必要はありません。経路は都市名をハイフンで"
                 "つないで書いてください。"),
        "fewshot": ("例：S-X: 1 / X-T: 1 / S-T: 5 なら、最短はS-X-Tで2分です。\n\n"),
        "format": "最終行に「答え: 経路 合計○分」の形で書いてください。",
    },
    "H7_topk": {
        "body": ("次のPython関数は、リストの中で出現回数が多い順に上位k個の"
                 "要素を返すはずですが、バグがあります。テスト："
                 "top_k_frequent([1, 1, 2, 2, 3], 2) は [1, 2] を返すべきです。"
                 "修正した関数だけをコードブロックで出力してください。\n\n"
                 "```python\n"
                 "def top_k_frequent(nums, k):\n"
                 "    counts = {}\n"
                 "    for n in nums:\n"
                 "        counts[n] = counts.get(n, 0) + 1\n"
                 "    items = sorted(counts.items(), key=lambda x: x[1])\n"
                 "    return [n for n, c in items[:k]]\n```"),
        "expected": "code:top_k_frequent",
        "spec": ("仕様：出現回数の降順。同数の場合は、リストに最初に現れた順。"
                 "kが0以下なら空リスト。kが要素の種類数より大きければ全種類を"
                 "返します。テスト：top_k_frequent([3,3,2,2,1],2)→[3,2]、"
                 "top_k_frequent([1,2,3],0)→[]、top_k_frequent([5,5,5],5)→[5]。"),
        "fewshot": ("例：[7,7,8] の上位1個は [7] です。同数なら先に現れた方を"
                    "前に置きます。\n\n"),
        "format": "修正した関数だけをコードブロックで出力してください。説明は不要です。",
    },
    "H8_mixture": {
        "body": ("濃度8%の食塩水300gに、濃度20%の食塩水を混ぜて濃度12%に"
                 "しました。その後、水を50g加えました。"
                 "混ぜた20%の食塩水は何gで、最後の濃度は何%ですか。"),
        "expected": "150g 10.8%",
        "spec": ("食塩の量は混ぜても変わりません。水を加えても食塩の量は"
                 "変わりません。"),
        "fewshot": ("例：濃度10%の食塩水100gには食塩が10g含まれます。"
                    "水100gを加えると濃度は5%になります。\n\n"),
        "format": "最終行に「答え: ○g ○%」の形で書いてください。",
    },
}
METHODS = ["bare", "decompose", "selfverify", "spec", "fewshot", "format"]


def hard_prompt(task, method, table=None):
    spec = (table or HARD)[task]
    if method == "bare":
        return spec["body"]
    if method == "decompose":
        return ("次の問題を解いてください。まず問題を小さな段階に分解し、"
                "各段階を順に解いてから、最後に答えを述べてください。\n\n"
                + spec["body"])
    if method == "selfverify":
        return ("次の問題を解いてください。解いた後、答えが問題の条件を"
                "すべて満たすか1つずつ確認し、満たさない場合は直してから、"
                "最後に答えを述べてください。\n\n" + spec["body"])
    if method == "spec":
        return spec["body"] + "\n\n" + spec["spec"]
    if method == "fewshot":
        return spec["fewshot"] + spec["body"]
    if method == "format":
        return spec["body"] + "\n" + spec["format"]
    raise ValueError(method)


# ---------------------------------------------------------------------
# Japanese complex-text reading (v2.1): double negation, nested
# conditions, omitted subjects / pronoun reference, exception clauses,
# ambiguous modifiers, numeric/deadline branching. Same content is
# compared across prompt constructions to measure which construction
# raises the success rate: raw prose / bullet decomposition / table /
# few-shot example / organize-conditions-first instruction.
# Answers are machine-checkable (yes-no, amount, label) in a final
# "答え: ..." line; expected values are in meta.
# ---------------------------------------------------------------------
JP_TASKS = {
    "J1_negation": {
        "raw": ("当窓口では、添付書類に不足がある場合を除き、申請が受理"
                "されないことはない。ただし、提出期限を過ぎた申請に"
                "ついては、添付書類がすべて揃っていたとしても受理"
                "されない。田中さんは提出期限内に申請したが、添付書類に"
                "不足があった。"),
        "bullets": ("- 原則：添付書類に不足がなければ、申請は受理される。\n"
                    "- 例外1：添付書類に不足がある場合は、受理されない。\n"
                    "- 例外2：提出期限を過ぎた申請は、書類が揃っていても"
                    "受理されない。\n"
                    "- 田中さんの場合：提出期限内だが、添付書類に不足が"
                    "あった。"),
        "table": ("| 条件 | 田中さんの場合 |\n"
                  "|---|---|\n"
                  "| 提出期限内か | はい |\n"
                  "| 添付書類に不足があるか | はい |\n\n"
                  "規則：書類不足の場合は受理されない。期限を過ぎた場合も、"
                  "書類が揃っていても受理されない。それ以外は受理される。"),
        "example": ("例：「会員証を忘れた場合を除き、入館できないことは"
                    "ない。ただし、休館日は会員証を持っていても入館"
                    "できない。山田さんは開館日に会員証を忘れた。"
                    "山田さんは入館できますか。」→ 答え: いいえ\n\n"),
        "question": "田中さんの申請は受理されますか。",
        "format": "最終行に「答え: はい」または「答え: いいえ」の形で書いてください。",
        "expected": "いいえ",
    },
    "J2_reference": {
        "raw": ("佐藤は鈴木に、自分が作成した資料を渡し、会議で説明する"
                "よう頼んだ。鈴木はそれを受け取り、説明の準備を始めた。"
                "なお、会議の司会は田中が務めることになっている。"),
        "bullets": ("- 佐藤は鈴木に資料を渡した。\n"
                    "- その資料は、佐藤が作成したものである。\n"
                    "- 佐藤は鈴木に、会議で説明するよう頼んだ。\n"
                    "- 鈴木は資料を受け取り、説明の準備を始めた。\n"
                    "- 会議の司会は田中である。"),
        "table": ("| 人物 | したこと・役割 |\n"
                  "|---|---|\n"
                  "| 佐藤 | 資料を作成し、鈴木に渡して説明を頼んだ |\n"
                  "| 鈴木 | 資料を受け取り、説明の準備を始めた |\n"
                  "| 田中 | 会議の司会 |"),
        "example": ("例：「高橋は中村に、自分が書いた手紙を渡し、届ける"
                    "よう頼んだ。中村は手紙を受け取った。手紙を書いたのは"
                    "誰で、届けるのは誰ですか。」"
                    "→ 答え: 作成=高橋、説明=中村\n\n"),
        "question": "資料を作成したのは誰で、会議で説明するのは誰ですか。",
        "format": "最終行に「答え: 作成=名前、説明=名前」の形で書いてください。",
        "expected": "作成=佐藤、説明=鈴木",
    },
    "J3_discount": {
        "raw": ("当クラブの月額料金は5,000円である。ただし、学生に"
                "ついては半額とし、65歳以上の会員については3割引と"
                "する。学生であり、かつ65歳以上である会員については、"
                "いずれか安い方のみを適用し、割引を重ねることはしない。"
                "なお、入会した月は料金を徴収しない。68歳の学生である"
                "会員が、入会した翌月に支払う月額料金はいくらか。"),
        "bullets": ("- 月額料金は5,000円。\n"
                    "- 学生は半額。\n"
                    "- 65歳以上は3割引。\n"
                    "- 学生かつ65歳以上の場合は、安い方のみ適用し、"
                    "割引は重ねない。\n"
                    "- 入会した月は無料。\n"
                    "- 対象者：68歳の学生。入会した翌月の料金を問う。"),
        "table": ("| 区分 | 料金 |\n"
                  "|---|---|\n"
                  "| 通常 | 5,000円 |\n"
                  "| 学生 | 半額 |\n"
                  "| 65歳以上 | 3割引 |\n"
                  "| 学生かつ65歳以上 | 安い方のみ（重ね不可） |\n"
                  "| 入会した月 | 無料 |\n\n"
                  "対象者は68歳の学生で、入会した翌月の料金を問う。"),
        "example": ("例：「月額料金は4,000円。学生は半額、65歳以上は3割引。"
                    "両方に当てはまる場合は安い方のみ適用し、重ねない。"
                    "入会した月は無料。70歳の学生が入会した翌月に支払う"
                    "料金はいくらか。」→ 答え: 2000円\n\n"),
        "question": "この会員が支払う月額料金はいくらですか。",
        "format": "最終行に「答え: ○円」の形（数字と円）で書いてください。",
        "expected": "2500円",
    },
    "J4_modifier": {
        "raw": ("彼は、昨日買ったばかりの、表紙が赤い大きな辞書と、"
                "古い地図を机の上に置いた。辞書は分厚く、地図は"
                "折り目がついていた。"),
        "bullets": ("- 彼は辞書と地図を机の上に置いた。\n"
                    "- 辞書は昨日買ったばかりで、表紙が赤く、大きい。\n"
                    "- 地図は古い。"),
        "table": ("| 品物 | 性質 |\n"
                  "|---|---|\n"
                  "| 辞書 | 昨日買ったばかり、表紙が赤い、大きい |\n"
                  "| 地図 | 古い |"),
        "example": ("例：「彼女は、青い表紙の小さなノートと、古いペンを"
                    "鞄に入れた。古いのは何で、小さいのは何ですか。」"
                    "→ 答え: 古い=ペン、小さい=ノート\n\n"),
        "question": "古いのは何で、大きいのは何ですか。",
        "format": "最終行に「答え: 古い=品物、大きい=品物」の形で書いてください。",
        "expected": "古い=地図、大きい=辞書",
    },
    "J5_refund": {
        "raw": ("当店では、購入後30日以内で未開封の商品については全額を"
                "返金する。開封済みの商品については、購入後14日以内で"
                "あれば半額を返金する。ただし、セール品については、"
                "開封の有無にかかわらず返金しない。なお、初期不良が"
                "あった商品については、セール品であっても、購入後90日"
                "以内であれば全額を返金する。ある客が、セール品を購入"
                "して開封したところ初期不良が見つかり、購入から20日後に"
                "返金を求めた。"),
        "bullets": ("- 購入後30日以内・未開封：全額返金。\n"
                    "- 開封済み・購入後14日以内：半額返金。\n"
                    "- セール品：開封の有無にかかわらず返金不可。\n"
                    "- 例外：初期不良の商品は、セール品でも購入後90日"
                    "以内なら全額返金。\n"
                    "- この客の場合：セール品、開封済み、初期不良あり、"
                    "購入から20日後。"),
        "table": ("| 条件 | この商品 |\n"
                  "|---|---|\n"
                  "| セール品か | はい |\n"
                  "| 開封済みか | はい |\n"
                  "| 初期不良か | はい |\n"
                  "| 購入からの日数 | 20日 |\n\n"
                  "規則：未開封・30日以内は全額。開封済み・14日以内は半額。"
                  "セール品は原則返金不可。ただし初期不良はセール品でも"
                  "90日以内なら全額返金。"),
        "example": ("例：「通常品は購入後7日以内で未開封なら全額返金する。"
                    "特価品は返金しない。ただし、破損品については特価品"
                    "でも購入後30日以内なら全額返金する。特価品に破損が"
                    "あり、購入から10日後に返金を求めた場合、返金は"
                    "どうなるか。」→ 答え: 全額返金\n\n"),
        "question": "この客への返金はどうなりますか。",
        "format": ("最終行に「答え: 全額返金」「答え: 半額返金」"
                   "「答え: 返金不可」のいずれかの形で書いてください。"),
        "expected": "全額返金",
    },
    "J6_allowance": {
        "raw": ("出張が2泊以上にわたる場合、日当は1日5,000円とする。"
                "ただし、宿泊を伴わない日については半額とする。また、"
                "会議のみで移動を伴わない日については、日当を支給"
                "しない。なお、移動のみの日については、宿泊の有無に"
                "かかわらず半額とする。ある職員は3泊4日の出張で、"
                "1日目は移動のみで宿泊し、2日目は会議と現地調査を"
                "行って宿泊し、3日目は会議のみで移動を伴わず宿泊し、"
                "4日目は移動のみで宿泊しなかった。"),
        "bullets": ("- 2泊以上の出張：日当は1日5,000円。\n"
                    "- 宿泊を伴わない日：半額。\n"
                    "- 会議のみで移動を伴わない日：支給しない。\n"
                    "- 移動のみの日：宿泊の有無にかかわらず半額。\n"
                    "- 1日目：移動のみ、宿泊あり。\n"
                    "- 2日目：会議と現地調査、宿泊あり。\n"
                    "- 3日目：会議のみ・移動なし、宿泊あり。\n"
                    "- 4日目：移動のみ、宿泊なし。\n"
                    "- 出張は3泊4日。"),
        "table": ("| 日 | 内容 | 宿泊 |\n"
                  "|---|---|---|\n"
                  "| 1日目 | 移動のみ | あり |\n"
                  "| 2日目 | 会議と現地調査 | あり |\n"
                  "| 3日目 | 会議のみ・移動なし | あり |\n"
                  "| 4日目 | 移動のみ | なし |\n\n"
                  "規則：2泊以上の出張の日当は1日5,000円。宿泊を伴わない日は"
                  "半額。会議のみで移動を伴わない日は支給しない。移動のみの"
                  "日は宿泊の有無にかかわらず半額。出張は3泊4日。"),
        "example": ("例：「日当は1日4,000円とする。移動のみの日は半額とし、"
                    "会議のみで移動を伴わない日は支給しない。1日目は通常"
                    "業務で宿泊し、2日目は移動のみで宿泊しなかった。"
                    "日当の合計はいくらか。」→ 答え: 6000円\n\n"),
        "question": "この職員の日当の合計はいくらですか。",
        "format": "最終行に「答え: ○円」の形（数字と円）で書いてください。",
        "expected": "10000円",
    },
}
JP_FORMS = ["raw", "bullets", "table", "fewshot", "organize"]


def jp_prompt(task, form, table=None):
    spec = (table or JP_TASKS)[task]
    tail = "\n\n" + spec["question"] + "\n" + spec["format"]
    if form == "raw":
        return ("以下の文章を読み、質問に答えてください。\n\n"
                + spec["raw"] + tail)
    if form == "bullets":
        return ("以下の内容を読み、質問に答えてください。\n\n"
                + spec["bullets"] + tail)
    if form == "table":
        return ("以下の表と規則を読み、質問に答えてください。\n\n"
                + spec["table"] + tail)
    if form == "fewshot":
        return (spec["example"]
                + "同じように、以下の文章を読み、質問に答えてください。\n\n"
                + spec["raw"] + tail)
    if form == "organize":
        return ("以下の文章を読み、質問に答えてください。"
                "まず、関係する条件と例外を箇条書きで整理し、対象者が"
                "どの条件に当てはまるかを確認してから、最後に答えを"
                "述べてください。\n\n" + spec["raw"] + tail)
    raise ValueError(form)


# v2.2 harder tasks live in a sibling module (file-size limit).
from ember_tasks_v22 import (D4_PAIRS, D5_EXPECTED, D5_PROMPTS, D5_TITLES,
                             D6_ITEMS, D6_PROMPTS, HARD2, JP_TASKS2,
                             build_d4_prompts)
D4_PROMPTS = build_d4_prompts(D2_CRITERIA)

# v2.3 practical diversification tasks live in a sibling module.
from ember_tasks_v23 import build_v23_cells, verify_v23

# v2.4 public-dataset tasks (GSM8K/IFEval/JGLUE) + extracted data.
from ember_tasks_v24 import build_v24_cells, verify_v24

# v2.5 held-out tasks (added 2026-12-14, Daiki's choice 1-1):
# six new tasks not used to derive the final-analysis conclusions,
# bare vs conclusion-improved prompt, minimal only (12 cells).
from ember_tasks_v25 import build_v25_cells, verify_v25


# ---------------------------------------------------------------------
# Long context: needle (vault code) buried in synthetic filler with
# decoy codes for other vaults. Target size is in characters, used as
# an approximation of tokens; actual prompt tokens come from usage.
# ---------------------------------------------------------------------
FILLER_TEMPLATES = [
    "第{n}地区の集計では、対象件数は{a}件で、前年と比べて{b}%の増減となった。",
    "担当部署は、{n}年度の計画について{a}項目の見直しを行い、予算を{b}万円とした。",
    "調査対象の{n}件のうち、回答があったのは{a}件で、回収率は{b}%だった。",
    "施設{n}では利用者数が{a}人に達し、満足度は{b}%と報告されている。",
    "第{n}回の委員会では、議題{a}件のうち{b}件が承認され、残りは継続審議となった。",
    "区域{n}の整備工事は{a}日間の予定で、進捗率は現在{b}%である。",
    "窓口{n}への問い合わせは{a}件で、そのうち{b}件は手続きに関するものだった。",
    "部局{n}の職員数は{a}名で、研修の受講率は{b}%に達した。",
]


def make_long_prompt(target_chars, position, code, seed):
    rng = random.Random(seed)
    parts = []
    total = 0
    i = 0
    while total < target_chars:
        i += 1
        if i % 211 == 0:  # decoy: other vaults' codes
            vault = rng.choice([1, 2, 3, 4, 5, 6, 8, 9])
            s = "なお、第%d保管庫の暗証番号は%06dである。" % (
                vault, rng.randrange(100000, 1000000))
        else:
            s = rng.choice(FILLER_TEMPLATES).format(
                n=rng.randrange(1, 60), a=rng.randrange(3, 9000),
                b=rng.randrange(1, 100))
        parts.append(s)
        total += len(s)
    doc = "".join(parts)
    needle = "なお、第7保管庫の暗証番号は%sである。" % code
    frac = {"head": 0.05, "middle": 0.5, "tail": 0.95}[position]
    cut = int(len(doc) * frac)
    doc = doc[:cut] + needle + doc[cut:]
    return ("以下の長い文書の中に、第7保管庫の暗証番号が書かれています。"
            "暗証番号を数字だけ答えてください。\n\n" + doc)


def cell(name, prompt, effort, group, variant, max_tokens=MAX_TOKENS,
         expected=None, extra=None):
    meta = {"group": group, "variant": variant}
    if expected is not None:
        meta["expected"] = expected
    if extra:
        meta.update(extra)
    return {"name": name, "prompt": prompt, "effort": effort,
            "max_tokens": max_tokens, "meta": meta}


def build_cells(cycle, run_seed):
    cells = []
    for name in CORE:
        for effort in LEVELS:
            cells.append(cell(name, PROMPTS[name], effort, "legacy",
                              "tech" if name.endswith("_tech") else "bare"))
    for effort in LEVELS:
        cells.append(cell("smoke", "2+2 は？", effort, "legacy", "bare"))
    for name in PROBES:
        for effort in ["minimal", "max"]:
            cells.append(cell(name, PROMPTS[name], effort, "legacy", "bare"))
    # Practical
    for name, prompt in D1_PROMPTS.items():
        for effort in ["minimal", "medium"]:
            cells.append(cell(name, prompt, effort, "practical",
                              "tech" if name.endswith("_tech") else "bare",
                              max_tokens=8000))
    for i, (_a, _b, label) in enumerate(D2_PAIRS):
        for variant in ["bare", "tech"]:
            name = "D2_pair%d_%s" % (i + 1, variant)
            cells.append(cell(name, D2_PROMPTS[name], "minimal",
                              "practical", variant, expected=label))
    for name, prompt in D3_PROMPTS.items():
        for effort in ["minimal", "medium"]:
            cells.append(cell(name, prompt, effort, "practical",
                              "tech" if name.endswith("_tech") else "bare",
                              max_tokens=8000,
                              expected=",".join(D3_EXPECTED)))
    # Practical hard (v2.2)
    for i, (_a, _b, label) in enumerate(D4_PAIRS):
        for variant in ["bare", "tech"]:
            name = "D4_pair%d_%s" % (i + 1, variant)
            cells.append(cell(name, D4_PROMPTS[name], "minimal",
                              "practical_hard", variant, expected=label))
    for name, prompt in D5_PROMPTS.items():
        for effort in ["minimal", "medium"]:
            cells.append(cell(name, prompt, effort, "practical_hard",
                              "tech" if name.endswith("_tech") else "bare",
                              max_tokens=8000,
                              expected=",".join(D5_EXPECTED)))
    for name, prompt in D6_PROMPTS.items():
        for effort in ["minimal", "medium"]:
            cells.append(cell(name, prompt, effort, "practical_hard",
                              "tech" if name.endswith("_tech") else "bare",
                              max_tokens=8000, expected="7行"))
    # Long context (v2.2: 100% at every length in v2.1, so only
    # 100k/200k on odd cycles; even cycles have no long cells)
    long_targets = [100000, 200000] if cycle % 2 == 1 else []
    for target in long_targets:
        for position in ["head", "middle", "tail"]:
            rng = random.Random("%s-%d-%d-%s" % (run_seed, cycle, target,
                                                 position))
            code = "%06d" % rng.randrange(100000, 1000000)
            prompt = make_long_prompt(target, position, code,
                                      seed="%s-%d" % (run_seed, target))
            cells.append(cell(
                "L%d_%s" % (target // 1000, position), prompt, "minimal",
                "long", position, max_tokens=1000, expected=code,
                extra={"target_tokens": target, "needle_pos": position,
                       "prompt_chars": len(prompt)}))
    # Hard: method comparison at low, effort comparison with bare,
    # max_tokens comparison on four tasks.
    for task in HARD:
        for method in METHODS:
            cells.append(cell("%s_%s" % (task, method),
                              hard_prompt(task, method), "low", "hard",
                              method, max_tokens=12000,
                              expected=HARD[task]["expected"]))
        for effort in ["minimal", "medium", "high", "max"]:
            cells.append(cell("%s_bare" % task, hard_prompt(task, "bare"),
                              effort, "hard", "bare", max_tokens=12000,
                              expected=HARD[task]["expected"]))
    for task in ["H1_order", "H2_merge", "H4_knapsack", "H6_route"]:
        cells.append(cell("%s_bare" % task, hard_prompt(task, "bare"),
                          "low", "hard", "bare", max_tokens=4000,
                          expected=HARD[task]["expected"],
                          extra={"max_tokens_arm": "4000_vs_12000"}))
    # Japanese reading: 6 tasks x 5 prompt constructions x 3 efforts.
    for task in JP_TASKS:
        for form in JP_FORMS:
            for effort in ["minimal", "medium"]:
                cells.append(cell("%s_%s" % (task, form),
                                  jp_prompt(task, form), effort,
                                  "japanese", form, max_tokens=8000,
                                  expected=JP_TASKS[task]["expected"]))
    # Hard harder set (v2.2): method comparison at low plus bare
    # effort comparison, same design as HARD without the max_tokens arm.
    for task in HARD2:
        for method in METHODS:
            cells.append(cell("%s_%s" % (task, method),
                              hard_prompt(task, method, HARD2), "low",
                              "hard2", method, max_tokens=12000,
                              expected=HARD2[task]["expected"]))
        for effort in ["minimal", "medium", "high", "max"]:
            cells.append(cell("%s_bare" % task,
                              hard_prompt(task, "bare", HARD2), effort,
                              "hard2", "bare", max_tokens=12000,
                              expected=HARD2[task]["expected"]))
    # Japanese harder set (v2.2): same construction comparison,
    # max_tokens=12000 because max effort on harder text needs budget.
    for task in JP_TASKS2:
        for form in JP_FORMS:
            for effort in ["minimal", "medium"]:
                cells.append(cell("%s_%s" % (task, form),
                                  jp_prompt(task, form, JP_TASKS2), effort,
                                  "japanese2", form, max_tokens=12000,
                                  expected=JP_TASKS2[task]["expected"]))
    # Practical diversification (v2.3): 10 tasks x bare/tech x
    # minimal/low = 40 cells, data variant rotates by cycle.
    cells.extend(build_v23_cells(cycle, cell))
    # Public datasets (v2.4): 60 cells sampled per cycle (seed=cycle)
    # from 18 public-dataset pools (core + rotating).
    cells.extend(build_v24_cells(cycle, cell))
    # Held-out tasks (v2.5): 6 tasks x bare/improved x minimal = 12.
    cells.extend(build_v25_cells(cycle, cell))
    return cells


def selftest():
    cells = build_cells(1, "selftest")
    from collections import Counter
    print("cells per cycle:", len(cells))
    print("by group:", dict(Counter(c["meta"]["group"] for c in cells)))
    print("hard by method:",
          dict(Counter(c["meta"]["variant"] for c in cells
                       if c["meta"]["group"] == "hard")))
    assert sum(1 for c in cells if c["meta"]["group"] == "legacy") == 54
    # H1 unique solution
    sols = []
    for p in itertools.permutations("ABCDE"):
        pos = {ch: i for i, ch in enumerate(p)}
        if (pos["A"] < pos["B"] and pos["C"] == pos["D"] + 1
                and pos["E"] not in (0, 4) and pos["B"] < pos["E"]):
            sols.append("".join(p))
    assert sols == [HARD["H1_order"]["expected"]], sols
    # H4 optimum unique
    items = list(zip("ABCDEFGH", [3, 4, 5, 2, 6, 3, 4, 5],
                     [5, 5, 7, 3, 8, 6, 4, 6]))
    best = []
    for r in range(9):
        for comb in itertools.combinations(items, r):
            w = sum(x[1] for x in comb)
            v = sum(x[2] for x in comb)
            if w <= 15:
                best.append((v, "".join(x[0] for x in comb)))
    best.sort(reverse=True)
    assert best[0] == (23, "ABCF") and best[1][0] < 23, best[:2]
    # H6 shortest route by brute force over simple paths
    edges = {("S", "A"): 4, ("S", "B"): 2, ("A", "C"): 3, ("B", "C"): 1,
             ("B", "D"): 5, ("C", "D"): 2, ("C", "T"): 6, ("D", "T"): 3,
             ("A", "D"): 7, ("S", "D"): 9}
    adj = {}
    for (u, v), w in edges.items():
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))
    paths = []

    def dfs(node, seen, cost, path):
        if node == "T":
            paths.append((cost, "-".join(path)))
            return
        for nxt, w in adj[node]:
            if nxt not in seen:
                dfs(nxt, seen | {nxt}, cost + w, path + [nxt])
    dfs("S", {"S"}, 0, ["S"])
    paths.sort()
    assert paths[0] == (8, "S-B-C-D-T") and paths[1][0] > 8, paths[:2]
    # H3 / H5 / H8 arithmetic
    assert abs((1 - (1 / 6 + 1 / 4)) / (1 / 6 + 1 / 4 - 1 / 12) - 1.75) < 1e-9
    assert int(min(300, ((420 - 70) + min(90, 50)) * 2 / 3)) == 266
    x = (0.12 * 300 - 24) / (0.20 - 0.12)
    assert abs(x - 150) < 1e-9
    assert abs((24 + 0.2 * x) / (300 + x + 50) * 100 - 10.8) < 1e-9
    # Long prompts: needle exactly once, size in range
    for c in cells:
        if c["meta"]["group"] == "long":
            assert c["prompt"].count("第7保管庫の暗証番号は"
                                     + c["meta"]["expected"]) == 1
            assert c["meta"]["prompt_chars"] >= c["meta"]["target_tokens"]
    # Practical data sanity
    assert len(D3_TITLES) == len(D3_EXPECTED) == 8
    assert [p[2] for p in D2_PAIRS] == ["同一", "別", "別", "同一"]
    for _tag, _text, url in D1_ITEMS:
        assert url in D1_BODY
    # Hard prompts for every method build without error
    for task in HARD:
        for method in METHODS:
            assert len(hard_prompt(task, method)) > 20
    # Japanese reading: 6 tasks x 5 forms x 2 efforts = 60 cells,
    # every prompt carries the question and the answer format.
    jp = [c for c in cells if c["meta"]["group"] == "japanese"]
    assert len(jp) == 60, len(jp)
    print("japanese by form:",
          dict(Counter(c["meta"]["variant"] for c in jp)))
    for task, spec in JP_TASKS.items():
        for form in JP_FORMS:
            p = jp_prompt(task, form)
            assert spec["question"] in p and "答え:" in p
            assert spec["expected"]
    # J3: cheaper of half (2500) vs 30% off (3500); next month, not free.
    assert min(5000 // 2, int(5000 * 0.7)) == 2500
    # J6: 2500 (move only) + 5000 + 0 (meeting only) + 2500 = 10000.
    assert 2500 + 5000 + 0 + 2500 == 10000
    # --- v2.2 checks ---
    cells_even = build_cells(2, "selftest")
    print("cells per cycle (even, no long):", len(cells_even))
    assert not [c for c in cells_even if c["meta"]["group"] == "long"]
    assert len(cells) <= 480 and len(cells_even) <= 480
    # D1/D3/D5/D6 budget raised; no practical cell below 8000.
    for c in cells:
        if c["meta"]["group"] in ("practical", "practical_hard") \
                and not c["name"].startswith(("D2_", "D4_")):
            assert c["max_tokens"] >= 8000, c["name"]
    assert [p[2] for p in D4_PAIRS] == ["別", "同一", "同一", "別",
                                        "別", "同一", "別", "同一"]
    assert len(D5_TITLES) == len(D5_EXPECTED) == 16
    assert len(D6_ITEMS) == 8
    # H9 unique assignment
    sols = []
    for perm in itertools.permutations(["佐藤", "鈴木", "高橋", "田中", "伊藤"]):
        a = dict(zip("ABCDE", perm))
        if (a["A"] in ("田中", "伊藤") and a["B"] in ("佐藤", "高橋")
                and a["C"] in ("伊藤", "鈴木") and a["D"] in ("鈴木", "田中")
                and a["E"] in ("高橋", "佐藤") and a["B"] != "高橋"
                and a["A"] != "伊藤"):
            sols.append(a)
    assert len(sols) == 1, sols
    assert HARD2["H9_assign"]["expected"] == \
        "、".join("%s=%s" % (j, sols[0][j]) for j in "ABCDE")
    # H10 optimum unique with margin
    items2 = list(zip("ABCDEFGHIJKLMN",
                      [7, 5, 9, 4, 6, 8, 3, 10, 5, 7, 4, 6, 9, 3],
                      [12, 9, 13, 7, 9, 12, 6, 16, 6, 13, 8, 8, 13, 3]))
    best2 = []
    for r in range(15):
        for comb in itertools.combinations(items2, r):
            w = sum(x[1] for x in comb)
            v = sum(x[2] for x in comb)
            if w <= 40:
                best2.append((v, "".join(x[0] for x in comb)))
    best2.sort(reverse=True)
    assert best2[0] == (71, "ABDGHJK") and best2[1][0] <= 69, best2[:2]
    # H11 stateful calculation
    bal = 1000000
    for _ in range(3):
        bal += int(bal * 0.01)
        bal -= 200000
        bal += 550
    assert bal == 425947, bal
    # H12 unique ordering
    sols = []
    for perm in itertools.permutations("ABCDEF"):
        pos = {ch: i for i, ch in enumerate(perm)}
        if (pos["A"] < pos["C"] and pos["C"] != pos["A"] + 1
                and pos["B"] + 1 == pos["D"] and pos["F"] < pos["B"]
                and pos["F"] != 0 and pos["E"] not in (0, 5)
                and pos["D"] < pos["E"]):
            sols.append("".join(perm))
    assert sols == [HARD2["H12_order"]["expected"]], sols
    # H13 shortest route unique
    edges2 = [("S", "A", 3), ("S", "B", 6), ("S", "C", 8), ("A", "B", 2),
              ("A", "D", 5), ("A", "E", 7), ("B", "D", 2), ("B", "F", 5),
              ("C", "F", 3), ("C", "G", 6), ("D", "E", 1), ("D", "H", 6),
              ("E", "H", 3), ("E", "T", 8), ("F", "G", 2), ("F", "H", 4),
              ("G", "T", 5), ("H", "T", 2)]
    adj2 = {}
    for u, v, w in edges2:
        adj2.setdefault(u, []).append((v, w))
        adj2.setdefault(v, []).append((u, w))
    paths2 = []

    def dfs2(node, seen, cost, path):
        if node == "T":
            paths2.append((cost, "-".join(path)))
            return
        for nxt, w in adj2[node]:
            if nxt not in seen:
                dfs2(nxt, seen | {nxt}, cost + w, path + [nxt])
    dfs2("S", {"S"}, 0, ["S"])
    paths2.sort()
    assert paths2[0] == (13, "S-A-B-D-E-H-T") and paths2[1][0] > 13, paths2[:2]
    # H14 spec arithmetic
    assert 1440 + 2 * 60 + 30 == 1590
    for task in HARD2:
        for method in METHODS:
            assert len(hard_prompt(task, method, HARD2)) > 20
    # Japanese harder set: 6 tasks x 5 forms x 2 efforts = 60 cells.
    jp2 = [c for c in cells if c["meta"]["group"] == "japanese2"]
    assert len(jp2) == 60, len(jp2)
    for task, spec in JP_TASKS2.items():
        for form in JP_FORMS:
            pr = jp_prompt(task, form, JP_TASKS2)
            assert spec["question"] in pr and "答え:" in pr
            assert spec["expected"]
    # K1: rate 1/2 (prev-year recipient, not disaster), base
    # (300-40)+min(60,50)=310, 310/2=155.
    assert ((300 - 40) + min(60, 50)) // 2 == 155
    # K2: allowance 3500+7000+3500, lodging 14000x2 under 15000 cap.
    assert 3500 + 7000 + 3500 + 14000 * 2 == 42000
    # K3: 5 unused months, 120000*5/12=50000, fee 20% -> 40000.
    assert int(120000 * 5 / 12 * 0.8) == 40000
    # K5: base 1200+3*100=1500, discount capped at 750, +300+200.
    assert 1500 - 750 + 300 + 200 == 1250
    # K6: carry 12, use 4+1 from carry, 7 expires, current 20-3=17.
    assert 20 - 3 == 17
    # --- v2.3 checks ---
    v23 = [c for c in cells if c["meta"]["group"] == "practical_v23"]
    assert len(v23) == 40, len(v23)
    assert verify_v23()
    # Variant rotation: cycles 1/2/3 use different data, cycle 4 = 1.
    names = lambda cs: sorted(c["prompt"] for c in cs
                              if c["meta"]["group"] == "practical_v23")
    assert names(build_cells(1, "selftest")) != \
        names(build_cells(2, "selftest"))
    assert names(build_cells(1, "selftest")) == \
        names(build_cells(4, "selftest"))
    # --- v2.4 checks ---
    v24 = [c for c in cells if c["meta"]["group"] == "public_v24"]
    assert len(v24) == 60, len(v24)
    assert verify_v24()
    # --- v2.5 checks ---
    v25 = [c for c in cells if c["meta"]["group"] == "heldout_v25"]
    assert len(v25) == 12, len(v25)
    assert verify_v25()
    print("selftest OK")
    return 0


# ---------------------------------------------------------------------
# Rate limiting: dual token bucket (requests + estimated tokens) with
# a shared cooldown after HTTP 429. Balances may go negative (debt),
# so a single large long-context call waits instead of deadlocking.
# ---------------------------------------------------------------------
class RateLimiter:
    def __init__(self, rpm, tpm):
        self.req_rate = rpm / 60.0
        self.tok_rate = tpm / 60.0
        self.req_tokens = min(10.0, rpm)
        self.tok_tokens = 600000.0
        self.updated = time.time()
        self.cooldown_until = 0.0
        self.lock = threading.Lock()

    def _refill(self, now):
        dt = now - self.updated
        self.updated = now
        self.req_tokens = min(10.0, self.req_tokens + dt * self.req_rate)
        self.tok_tokens = min(600000.0,
                              self.tok_tokens + dt * self.tok_rate)

    def acquire(self, est_tokens):
        while True:
            with self.lock:
                now = time.time()
                self._refill(now)
                wait = max(0.0, self.cooldown_until - now)
                if self.req_tokens < 1:
                    wait = max(wait, (1 - self.req_tokens) / self.req_rate)
                if self.tok_tokens < est_tokens:
                    wait = max(wait, (est_tokens - self.tok_tokens)
                               / self.tok_rate)
                if wait <= 0:
                    self.req_tokens -= 1
                    self.tok_tokens -= est_tokens
                    return
            time.sleep(min(wait, 5.0))

    def cooldown(self, seconds):
        with self.lock:
            self.cooldown_until = max(self.cooldown_until,
                                      time.time() + seconds)


def call(key, prompt, effort, temperature=None, max_tokens=MAX_TOKENS):
    payload = {"model": MODEL,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens,
               "reasoning_effort": effort}
    if temperature is not None:
        payload["temperature"] = temperature
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key,
                 "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = round(time.time() - t0, 2)
    choice = data["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason"), \
        data.get("usage", {}), dt


def git(*args):
    return subprocess.run(["git"] + list(args), capture_output=True,
                          text=True, timeout=120)


def commit_results(files, message):
    git("config", "user.name", "github-actions[bot]")
    git("config", "user.email",
        "41898282+github-actions[bot]@users.noreply.github.com")
    # A concurrent run writing results.json makes pull --rebase conflict
    # and leaves a detached HEAD, after which every push fails. Clear any
    # stuck rebase, get back on main, and on push failure replay our
    # result files on top of the latest origin/main instead of rebasing.
    git("rebase", "--abort")
    git("checkout", "-B", "main")
    for attempt in range(3):
        for f in files:
            git("add", f)
        r = git("commit", "-m", message)
        if r.returncode != 0:
            print("commit skipped:", (r.stdout + r.stderr)[:300],
                  flush=True)
            return
        r = git("push", "origin", "main")
        if r.returncode == 0:
            print("pushed:", message, flush=True)
            return
        print("push failed (attempt %d):" % (attempt + 1),
              (r.stdout + r.stderr)[:300], flush=True)
        git("fetch", "origin", "main")
        git("reset", "--soft", "origin/main")
        time.sleep(10)


class Runner:
    def __init__(self, key, jsonl_path, limiter, deadline):
        self.key = key
        self.jsonl_path = jsonl_path
        self.limiter = limiter
        self.deadline = deadline
        self.totals = {"prompt": 0, "completion": 0, "reasoning": 0,
                       "ok": 0, "fail": 0, "http429": 0}
        self.lock = threading.Lock()

    def _record(self, record, usage=None):
        with self.lock:
            if record["ok"]:
                self.totals["ok"] += 1
                usage = usage or {}
                self.totals["prompt"] += usage.get("prompt_tokens", 0)
                self.totals["completion"] += usage.get(
                    "completion_tokens", 0)
                self.totals["reasoning"] += usage.get(
                    "completion_tokens_details", {}).get(
                        "reasoning_tokens", 0)
            else:
                self.totals["fail"] += 1
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_cell(self, run_id, cycle, c, temperature):
        if time.time() > self.deadline:
            return "skipped"
        record = {"run": run_id, "cycle": cycle, "name": c["name"],
                  "effort": c["effort"], "temperature": temperature,
                  "max_tokens": c["max_tokens"], "meta": c["meta"],
                  "retries_429": 0, "retries_5xx": 0,
                  "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                          time.gmtime())}
        # Estimated tokens: prompt chars as an upper-bound proxy plus a
        # small output allowance; long-context cells dominate this.
        est = len(c["prompt"]) + 1000
        backoffs = [5, 15, 45, 120]
        attempt = 0
        while True:
            self.limiter.acquire(est)
            try:
                text, finish, usage, dt = call(
                    self.key, c["prompt"], c["effort"], temperature,
                    c["max_tokens"])
                record.update({"ok": True, "seconds": dt,
                               "finish_reason": finish, "answer": text,
                               "usage": usage})
                self._record(record, usage)
                return "ok"
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code == 429 and attempt < len(backoffs):
                    with self.lock:
                        self.totals["http429"] += 1
                    record["retries_429"] += 1
                    wait = backoffs[attempt] + random.uniform(0, 3)
                    print("429 on %s/%s attempt %d, cooldown %.0fs"
                          % (c["name"], c["effort"], attempt + 1, wait),
                          flush=True)
                    self.limiter.cooldown(min(wait, 30))
                    time.sleep(wait)
                    attempt += 1
                    continue
                # Transient backend errors (504 service_overloaded,
                # 503 memory_pressure/backend_connection_lost, 500):
                # retry with backoff instead of failing the cell.
                # 2026-12-13: 274/274 fails in run 20261212T150452Z
                # cycles 1-29 were these, in bursts.
                if e.code in (500, 502, 503, 504) \
                        and record["retries_5xx"] < 3:
                    record["retries_5xx"] += 1
                    wait = [10, 30, 60][record["retries_5xx"] - 1] \
                        + random.uniform(0, 5)
                    print("HTTP %s on %s/%s retry %d, wait %.0fs"
                          % (e.code, c["name"], c["effort"],
                             record["retries_5xx"], wait), flush=True)
                    self.limiter.cooldown(min(wait, 30))
                    time.sleep(wait)
                    continue
                if e.code == 429:
                    with self.lock:
                        self.totals["http429"] += 1
                record.update({"ok": False,
                               "error": "HTTP %s %s" % (e.code, detail)})
                print("FAIL %s/%s HTTP %s" % (c["name"], c["effort"],
                                              e.code), flush=True)
                self._record(record)
                return "fail"
            except Exception as e:  # noqa: BLE001
                if attempt < 1:
                    attempt += 1
                    time.sleep(5)
                    continue
                record.update({"ok": False, "error": repr(e)})
                print("FAIL %s/%s %r" % (c["name"], c["effort"], e),
                      flush=True)
                self._record(record)
                return "fail"


def main():
    if "--selftest" in sys.argv:
        return selftest()
    key = os.environ.get("META_MODEL_API_KEY", "").strip()
    if not key:
        print("META_MODEL_API_KEY is not set", file=sys.stderr)
        return 1
    budget_min = float(os.environ.get("EMBER_BUDGET_MIN", "350"))
    cost_cap = float(os.environ.get("EMBER_COST_CAP_USD", "50"))
    concurrency = int(os.environ.get("EMBER_CONCURRENCY", "16"))
    rpm = float(os.environ.get("EMBER_RPM", "100"))
    start = time.time()
    deadline = start + budget_min * 60
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(start))
    jsonl_path = "results-%s.jsonl" % run_id
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
    after_free = now_iso > FREE_END_UTC
    continue_after_free = os.path.exists("CONTINUE_AFTER_FREE")
    single_cycle = after_free and not continue_after_free
    print("run %s v2.4 budget=%.0fmin cost_cap=$%.2f concurrency=%d "
          "rpm=%.0f single_cycle=%s"
          % (run_id, budget_min, cost_cap, concurrency, rpm,
             single_cycle), flush=True)

    limiter = RateLimiter(rpm=rpm, tpm=2400000)
    runner = Runner(key, jsonl_path, limiter, deadline)
    totals = runner.totals

    # Probe temperature support once.
    temp_supported = False
    try:
        limiter.acquire(2000)
        text, finish, usage, dt = call(key, "2+2 は？", "minimal",
                                       temperature=0.7)
        temp_supported = True
        runner._record(
            {"run": run_id, "cycle": 0, "name": "temp_probe",
             "effort": "minimal", "temperature": 0.7,
             "max_tokens": MAX_TOKENS,
             "meta": {"group": "legacy", "variant": "bare"},
             "retries_429": 0, "ok": True, "seconds": dt,
             "finish_reason": finish, "answer": text, "usage": usage,
             "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                     time.gmtime())}, usage)
        print("temperature supported", flush=True)
    except Exception as e:  # noqa: BLE001
        print("temperature not supported: %r" % e, flush=True)

    cycle = 0
    while True:
        cycle += 1
        temperature = 0.7 if (temp_supported and cycle % 2 == 0) else None
        cells = build_cells(cycle, run_id)
        random.Random(run_id + str(cycle)).shuffle(cells)
        print("== cycle %d cells=%d temperature=%s elapsed=%.1fmin =="
              % (cycle, len(cells), temperature,
                 (time.time() - start) / 60), flush=True)
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency) as pool:
            futures = [pool.submit(runner.run_cell, run_id, cycle, c,
                                   temperature) for c in cells]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
        cost = (totals["prompt"] * PRICE_IN_PER_1M
                + totals["completion"] * PRICE_OUT_PER_1M) / 1_000_000
        summary = {"run": run_id, "model": MODEL, "cycles_done": cycle,
                   "temperature_supported": temp_supported,
                   "totals": totals, "converted_cost_usd": cost,
                   "version": "2.4", "cells_per_cycle": len(cells),
                   "concurrency": concurrency, "rpm_limit": rpm,
                   "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime())}
        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("cycle %d done ok=%d fail=%d http429=%d prompt=%d "
              "completion=%d reasoning=%d cost=$%.4f"
              % (cycle, totals["ok"], totals["fail"], totals["http429"],
                 totals["prompt"], totals["completion"],
                 totals["reasoning"], cost), flush=True)
        commit_results([jsonl_path, "results.json"],
                       "Ember results %s cycle %d" % (run_id, cycle))
        if single_cycle:
            print("single-cycle mode (after reported free period)",
                  flush=True)
            break
        if cost >= cost_cap:
            print("cost cap reached", flush=True)
            break
        if time.time() > deadline:
            print("time budget reached", flush=True)
            break
    print("run finished cycles=%d ok=%d fail=%d http429=%d"
          % (cycle, totals["ok"], totals["fail"], totals["http429"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
