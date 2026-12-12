#!/usr/bin/env python3
"""Ember v2.3 practical diversification tasks.

Ten work-like tasks (internal SE / delivery operations / job search),
each with three data variants rotated by cycle so the same wording is
not repeated every cycle. Every task is machine-checkable through a
final "答え: ..." line; expected values are computed from the
structured data below and independently re-verified in verify_v23()
(brute force / alternate computation), which --selftest calls.

Comparison axis: bare vs technique (criteria / definitions / rules /
procedure made explicit), at effort minimal and low.
"""
from collections import Counter

# ---------------------------------------------------------------------
# W1: meeting memo -> decided items only (owner + deadline), deadline
# order. Proposals / rejected items are distractors.
# ---------------------------------------------------------------------
W1_VARIANTS = [
    [("認証基盤の更新", "決定", "佐藤", "12月20日"),
     ("新ツールの導入", "検討中", "鈴木", "12月25日"),
     ("バックアップ確認", "決定", "鈴木", "12月18日"),
     ("拠点の移転", "見送り", "高橋", "1月10日")],
    [("監視アラートの見直し", "決定", "田中", "1月15日"),
     ("VPN機器の交換", "決定", "伊藤", "1月12日"),
     ("在宅勤務の拡大", "検討中", "佐藤", "1月20日"),
     ("旧サーバーの廃棄", "見送り", "鈴木", "2月1日")],
    [("パスワードポリシーの変更", "決定", "高橋", "2月3日"),
     ("社内Wikiの刷新", "検討中", "田中", "2月10日"),
     ("障害対応手順の改訂", "決定", "佐藤", "1月30日"),
     ("外部監査の受入", "決定", "伊藤", "2月5日")],
]


def _w1(variant):
    items = W1_VARIANTS[variant]
    lines = []
    for topic, status, owner, due in items:
        if status == "決定":
            lines.append("「%s」は実施を決定した。担当は%s、期限は%s。"
                         % (topic, owner, due))
        elif status == "検討中":
            lines.append("「%s」は継続検討とし、結論は次回に持ち越した。"
                         "担当候補は%s、目安は%s。" % (topic, owner, due))
        else:
            lines.append("「%s」は今年度は見送ることとした。"
                         "提案者は%s、再検討は%s以降。" % (topic, owner, due))
    body = "会議メモ：\n" + "\n".join(lines)
    decided = sorted([x for x in items if x[1] == "決定"],
                     key=lambda x: (int(x[3].split("月")[0]),
                                    int(x[3].split("月")[1].rstrip("日"))))
    expected = "件数=%d、決定=%s" % (
        len(decided),
        ";".join("%s(%s,%s)" % (t, o, d) for t, _s, o, d in decided))
    fmt = ("最終行に「答え: 件数=N、決定=議題(担当,期限);議題(担当,期限)」"
           "の形で書いてください。")
    bare = ("次の会議メモから、決定事項と担当・期限を抽出してください。\n"
            + fmt + "\n\n" + body)
    tech = ("次の会議メモから決定事項を抽出してください。\n"
            "基準：実施が決定した議題だけを含める。検討中・見送りの議題は"
            "含めない。並び順は期限の早い順。担当と期限はメモの表記どおり。\n"
            "手順：各議題の状態（決定／検討中／見送り）を判定し、決定だけを"
            "期限順に並べる。\n" + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W2: inquiry email -> category / priority / response deadline, plus a
# reply draft. Scoring uses the final line; the draft body can be
# checked for required points by the analysis scorer.
# ---------------------------------------------------------------------
W2_VARIANTS = [
    ("ログインできない", "障害", "高", "当日中",
     "今朝から業務システムにログインできず、部署全員が作業を止めています。"
     "パスワードを再発行してもエラーになります。至急対応をお願いします。"),
    ("請求額が二重になっている", "請求", "中", "翌営業日",
     "今月の利用料が2回引き落とされているようです。明細を確認し、"
     "誤りであれば返金をお願いします。業務への影響はありません。"),
    ("CSV出力機能がほしい", "要望", "低", "1週間以内",
     "レポートをCSVで出力できると集計が楽になります。急ぎではありませんが、"
     "今後の改善候補としてご検討ください。"),
]


def _w2(variant):
    subject, cat, pri, due, text = W2_VARIANTS[variant]
    body = "件名：%s\n本文：%s" % (subject, text)
    expected = "分類=%s、優先度=%s、回答期限=%s" % (cat, pri, due)
    fmt = ("返信文の下書きを書き、最終行に「答え: 分類=○、優先度=○、"
           "回答期限=○」の形で書いてください。")
    bare = ("次の問い合わせメールへの返信文を下書きし、分類・優先度・"
            "回答期限を判定してください。\n" + fmt + "\n\n" + body)
    tech = ("次の問い合わせメールへの返信文を下書きし、分類・優先度・"
            "回答期限を判定してください。\n"
            "判定基準：業務が止まる障害は分類=障害・優先度=高・回答期限=当日中。"
            "請求や契約の誤りは分類=請求・優先度=中・回答期限=翌営業日。"
            "機能追加などの要望は分類=要望・優先度=低・回答期限=1週間以内。\n"
            "返信文には、受領の連絡、現在の対応状況、次の連絡の目安を含めること。\n"
            + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W3: table aggregation + anomaly detection. Cancelled rows excluded;
# anomaly = negative amount or over 1,000,000 yen.
# ---------------------------------------------------------------------
W3_VARIANTS = [
    [("営業部", 320000, "完了"), ("開発部", 450000, "完了"),
     ("営業部", 280000, "取消"), ("総務部", 120000, "完了"),
     ("開発部", -50000, "完了"), ("営業部", 390000, "完了"),
     ("総務部", 90000, "完了"), ("開発部", 510000, "完了")],
    [("営業部", 210000, "完了"), ("開発部", 180000, "完了"),
     ("総務部", 1500000, "完了"), ("営業部", 260000, "完了"),
     ("開発部", 300000, "取消"), ("総務部", 80000, "完了"),
     ("営業部", 340000, "完了"), ("開発部", 290000, "完了")],
    [("総務部", 60000, "完了"), ("営業部", 420000, "完了"),
     ("開発部", 380000, "完了"), ("営業部", -120000, "完了"),
     ("総務部", 110000, "取消"), ("開発部", 460000, "完了"),
     ("営業部", 310000, "完了"), ("総務部", 95000, "完了")],
]


def _w3(variant):
    rows = W3_VARIANTS[variant]
    body = "\n".join("%d. %s %d円 %s" % (i + 1, d, a, s)
                     for i, (d, a, s) in enumerate(rows))
    done = [(d, a) for d, a, s in rows if s == "完了"]
    total = sum(a for _d, a in done)
    dept = Counter()
    for d, a in done:
        dept[d] += a
    top = max(dept.items(), key=lambda kv: kv[1])[0]
    anomaly = [i + 1 for i, (_d, a, s) in enumerate(rows)
               if s == "完了" and (a < 0 or a > 1000000)]
    expected = "合計=%d円、最大部門=%s、異常行=%s" % (
        total, top, ",".join(str(x) for x in anomaly))
    fmt = ("最終行に「答え: 合計=○円、最大部門=○、異常行=番号」の形で"
           "書いてください。")
    bare = ("次の売上表について、合計金額、金額が最大の部門、異常な行を"
            "答えてください。\n" + fmt + "\n\n" + body)
    tech = ("次の売上表を集計してください。\n"
            "基準：状態が「取消」の行は合計にも部門別集計にも含めない。"
            "異常行は、完了行のうち金額がマイナス、または100万円を超える行。"
            "最大部門は部門別合計が最大の部門。\n"
            "手順：取消行を除き、合計と部門別合計を計算し、異常行を探す。\n"
            + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W4: schedule conflict + earliest free 60-minute slot (9:00-17:00).
# ---------------------------------------------------------------------
W4_VARIANTS = [
    [("定例会議", "9:00", "10:00"), ("設計レビュー", "10:30", "11:30"),
     ("顧客打合せ", "11:00", "12:00"), ("作業時間", "13:00", "14:30"),
     ("振り返り", "15:30", "16:00")],
    [("朝会", "9:00", "9:30"), ("面接", "10:00", "11:00"),
     ("障害対応", "10:30", "12:00"), ("資料作成", "13:00", "15:00"),
     ("定例会議", "16:00", "17:00")],
    [("キックオフ", "9:30", "10:30"), ("レビュー", "11:00", "12:00"),
     ("顧客訪問", "11:30", "13:00"), ("作業時間", "14:00", "15:00"),
     ("報告会", "15:00", "16:00")],
]


def _to_min(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def _w4(variant):
    events = W4_VARIANTS[variant]
    body = "\n".join("- %s %s-%s" % e for e in events)
    overlaps = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a, b = events[i], events[j]
            if _to_min(a[1]) < _to_min(b[2]) and \
                    _to_min(b[1]) < _to_min(a[2]):
                overlaps.append("%sと%s" % (a[0], b[0]))
    busy = [(_to_min(s), _to_min(e)) for _n, s, e in events]
    free = None
    for start in range(9 * 60, 17 * 60 - 60 + 1):
        if all(start + 60 <= s or start >= e for s, e in busy):
            free = start
            break
    expected = "競合=%s、空き=%d:%02d" % (
        ";".join(overlaps), free // 60, free % 60)
    fmt = ("最終行に「答え: 競合=予定名と予定名、空き=H:MM」の形で"
           "書いてください。")
    bare = ("次の1日の予定について、時間が重なっている予定の組と、"
            "9時から17時の間で60分連続して空いている最も早い開始時刻を"
            "答えてください。\n" + fmt + "\n\n" + body)
    tech = ("次の1日の予定を点検してください。\n"
            "基準：競合は時間帯が少しでも重なる組。終了時刻と開始時刻が"
            "同じ場合は重なりとしない。空きは9:00-17:00の範囲で、既存の"
            "予定と重ならずに60分連続で確保できる最も早い開始時刻。\n"
            "手順：全ての組の重なりを調べ、次に9:00から順に60分の空きを"
            "探す。\n" + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W5: spec-change impact = reverse transitive closure of dependencies.
# ---------------------------------------------------------------------
W5_VARIANTS = [
    ("認証基盤",
     {"画面A": ["認証基盤"], "画面B": ["認証基盤"], "API": ["認証基盤"],
      "帳票": ["API"], "バッチ": ["API"], "通知": ["帳票"],
      "検索": ["API"], "管理画面": ["画面A"], "勤怠": ["給与"]}),
    ("共通DB",
     {"受注": ["共通DB"], "在庫": ["共通DB"], "請求": ["受注"],
      "配送": ["受注", "在庫"], "通知": ["配送"], "レポート": ["請求"],
      "監査ログ": ["共通DB"], "勤怠": ["給与"]}),
    ("料金計算",
     {"見積": ["料金計算"], "請求書": ["料金計算"], "割引": ["料金計算"],
      "見積PDF": ["見積"], "会計連携": ["請求書"], "営業画面": ["見積"], "勤怠": ["給与"]}),
]


def _w5(variant):
    target, deps = W5_VARIANTS[variant]
    body = "\n".join("- %s は %s に依存する" % (k, "、".join(v))
                     for k, v in deps.items())
    affected = set()
    frontier = {target}
    while frontier:
        nxt = {k for k, v in deps.items()
               if k not in affected and frontier & set(v)}
        affected |= nxt
        frontier = nxt
    expected = "影響件数=%d、影響=%s" % (
        len(affected),
        "、".join(k for k in deps if k in affected))
    fmt = ("最終行に「答え: 影響件数=N、影響=名前、名前、…」の形"
           "（名前は依存関係リストに現れる順）で書いてください。")
    bare = ("「%s」の仕様を変更します。次の依存関係から、影響を受ける"
            "ものをすべて答えてください。\n" % target + fmt + "\n\n" + body)
    tech = ("「%s」の仕様変更の影響範囲を洗い出してください。\n"
            "基準：直接依存するものだけでなく、それらに依存するものまで"
            "連鎖的にすべて含める。変更対象そのものは含めない。\n"
            "手順：対象に直接依存するものを挙げ、次にそれらに依存する"
            "ものを繰り返し追加する。\n" % target + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W6: log analysis = most frequent error code, its count, first time.
# ---------------------------------------------------------------------
W6_VARIANTS = [
    [("09:01", "E_TIMEOUT"), ("09:03", "E_AUTH"), ("09:05", "E_TIMEOUT"),
     ("09:07", "E_DB"), ("09:09", "E_TIMEOUT"), ("09:11", "E_AUTH"),
     ("09:13", "E_TIMEOUT"), ("09:15", "E_DB"), ("09:17", "E_TIMEOUT")],
    [("13:02", "E_DISK"), ("13:04", "E_NET"), ("13:06", "E_NET"),
     ("13:08", "E_DISK"), ("13:10", "E_NET"), ("13:12", "E_AUTH"),
     ("13:14", "E_NET"), ("13:16", "E_DISK")],
    [("22:01", "E_DB"), ("22:03", "E_DB"), ("22:05", "E_TIMEOUT"),
     ("22:07", "E_DB"), ("22:09", "E_AUTH"), ("22:11", "E_TIMEOUT"),
     ("22:13", "E_DB"), ("22:15", "E_AUTH"), ("22:17", "E_TIMEOUT"),
     ("22:19", "E_DB")],
]


def _w6(variant):
    logs = W6_VARIANTS[variant]
    body = "\n".join("%s ERROR %s" % x for x in logs)
    counts = Counter(code for _t, code in logs)
    top_code, top_n = counts.most_common(1)[0]
    first = next(t for t, code in logs if code == top_code)
    expected = "最多=%s、件数=%d、初回=%s、総件数=%d" % (
        top_code, top_n, first, len(logs))
    fmt = ("最終行に「答え: 最多=コード、件数=N、初回=H:MM、総件数=N」の形で"
           "書いてください。")
    bare = ("次のエラーログから、最も多いエラーコード、その件数、"
            "そのコードの初回発生時刻、エラーの総件数を答えてください。\n"
            + fmt + "\n\n" + body)
    tech = ("次のエラーログを集計してください。\n"
            "手順：コードごとに件数を数え、最多のコードを特定し、その"
            "コードが最初に現れる時刻を探す。総件数は全行数。\n"
            + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W7: telework eligibility from regulation-like rules.
# ---------------------------------------------------------------------
W7_VARIANTS = [
    # tenure_years, probation, training_done, manager_ok, requested_days
    (3, False, True, True, 4),
    (0, True, True, True, 2),
    (5, False, False, True, 3),
]


def _w7(variant):
    tenure, probation, training, manager, requested = W7_VARIANTS[variant]
    eligible = tenure >= 1 and not probation and training and manager
    days = min(requested, 3) if eligible else 0
    expected = "可否=%s、上限=%d日" % ("可" if eligible else "不可", days)
    body = ("規程：在宅勤務は勤続1年以上の社員が対象で、試用期間中は"
            "対象外とする。情報セキュリティ研修の受講完了と、上長の承認が"
            "必要である。在宅勤務は週3日を上限とし、希望日数が上限を"
            "超える場合は上限まで認める。\n"
            "対象者：勤続%d年、試用期間%s、研修%s、上長承認%s、"
            "希望は週%d日。" % (
                tenure, "中" if probation else "終了",
                "受講済み" if training else "未受講",
                "あり" if manager else "なし", requested))
    fmt = ("最終行に「答え: 可否=可、上限=N日」または"
           "「答え: 可否=不可、上限=0日」の形で書いてください。")
    bare = ("次の規程と対象者について、在宅勤務の可否と認められる"
            "週の上限日数を答えてください。\n" + fmt + "\n\n" + body)
    tech = ("次の規程に照らして在宅勤務の可否を判定してください。\n"
            "基準：勤続1年以上、試用期間終了、研修受講済み、上長承認あり、"
            "のすべてを満たす場合のみ可。1つでも欠ければ不可で上限は0日。"
            "可の場合は希望日数と週3日の上限の小さい方。\n"
            + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W8: job posting requirements vs candidate skills (job search).
# ---------------------------------------------------------------------
W8_VARIANTS = [
    (["ネットワーク設計", "Cisco機器", "Linux", "Python", "英語"],
     ["Linux", "Python", "社内SE経験", "ネットワーク設計"]),
    (["AWS", "Terraform", "Linux", "監視運用", "英語"],
     ["Linux", "監視運用", "AWS", "Windows運用"]),
    (["Java", "SQL", "要件定義", "プロジェクト管理", "英語"],
     ["Java", "SQL", "要件定義", "C++"]),
]


def _w8(variant):
    required, candidate = W8_VARIANTS[variant]
    missing = [r for r in required if r not in candidate]
    expected = "一致=%d件、不足=%s" % (
        len(required) - len(missing), "、".join(missing))
    body = ("求人の必須スキル：%s\n応募者のスキル：%s"
            % ("、".join(required), "、".join(candidate)))
    fmt = ("最終行に「答え: 一致=N件、不足=スキル、スキル」の形で"
           "書いてください。")
    bare = ("次の求人の必須スキルと応募者のスキルを比べ、一致する件数と"
            "不足しているスキルを答えてください。\n" + fmt + "\n\n" + body)
    tech = ("求人の必須スキルと応募者のスキルを照合してください。\n"
            "基準：必須スキルのうち応募者のスキルに含まれるものを一致と"
            "数える。不足は必須スキルの並び順で挙げる。必須でないスキルは"
            "数えない。\n" + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W9: delivery duplicate check against a seen list (operations).
# dup_of = index into seen (same event, different wording) or None.
# ---------------------------------------------------------------------
W9_VARIANTS = [
    (["小型LLMの無料期間が延長された", "RTX 5080の最安値が下落した",
      "昼寝が記憶の定着を改善する研究", "素材販売の表示義務が始まる"],
     [("無料で使える小型LLMの期間が延びた", 0),
      ("Copilotに会議要約機能が追加される", None),
      ("RTX 5080が29.8万円まで値下がりした", 1),
      ("睡眠不足は表情の読み取りを下げる研究", None),
      ("AI生成素材に表示義務が来春から導入される", 3),
      ("GDDR7メモリ価格が上昇した", None)]),
    (["GPUメモリ価格が上昇した", "量子化で推論速度が2倍になった",
      "返報性の原理を使った交渉術", "電子書籍の印税率の比較"],
     [("メモリ値上がりでGPUに値上げ圧力", 0),
      ("ローカルLLMの量子化手法を比較した記事", None),
      ("推論速度が量子化により倍増した", 1),
      ("副業で素材販売を始める方法", None),
      ("交渉に使える返報性の知見まとめ", 2),
      ("RX 7900 XTXの在庫が復活した", None)]),
    (["会議要約の自動配布機能", "先延ばし癖と自己肯定感の研究",
      "フリー素材の商用利用条件", "生成AIセキュリティ対策の基本"],
     [("Copilotが会議要約を自動で配るようになる", 0),
      ("ダークパターンと消費者心理の研究", None),
      ("素材サイトの利用規約が変更された", None),
      ("自己肯定感と先延ばしの関係を調べた研究", 1),
      ("M365 Copilotのプロンプト集が公開された", None),
      ("AIセキュリティ対策の入門記事", 3)]),
]


def _w9(variant):
    seen, candidates = W9_VARIANTS[variant]
    body = ("既に配信済みの見出し：\n"
            + "\n".join("- %s" % s for s in seen)
            + "\n\n候補：\n"
            + "\n".join("%d. %s" % (i + 1, t)
                        for i, (t, _d) in enumerate(candidates)))
    new = [i + 1 for i, (_t, d) in enumerate(candidates) if d is None]
    expected = "新規=%s" % ",".join(str(x) for x in new)
    fmt = "最終行に「答え: 新規=番号,番号,…」の形で書いてください。"
    bare = ("次の候補のうち、既に配信済みの内容と重複しない新規のものを"
            "番号で答えてください。\n" + fmt + "\n\n" + body)
    tech = ("配信候補の重複チェックをしてください。\n"
            "判定基準：同じ出来事・同じ研究・同じ発表を伝える候補は、"
            "言い回しが違っても重複とする。同じ分野でも別の出来事・別の"
            "研究・別の製品は新規とする。候補の番号は元の順序のまま。\n"
            + fmt + "\n\n" + body)
    return bare, tech, expected


# ---------------------------------------------------------------------
# W10: ticket ordering by SLA rule.
# ---------------------------------------------------------------------
W10_VARIANTS = [
    [("T1", "中", 8), ("T2", "高", 3), ("T3", "低", 2),
     ("T4", "高", 12), ("T5", "中", 6)],
    [("T1", "低", 24), ("T2", "中", 4), ("T3", "高", 10),
     ("T4", "中", 3), ("T5", "高", 30)],
    [("T1", "高", 5), ("T2", "低", 1), ("T3", "中", 20),
     ("T4", "高", 2), ("T5", "中", 9)],
]
_PRI_RANK = {"高": 0, "中": 1, "低": 2}


def _w10(variant):
    tickets = W10_VARIANTS[variant]
    body = "\n".join("- %s 優先度=%s 締切まで%d時間" % t for t in tickets)
    urgent = sorted([t for t in tickets if t[2] <= 4], key=lambda t: t[2])
    rest = sorted([t for t in tickets if t[2] > 4],
                  key=lambda t: (_PRI_RANK[t[1]], t[2]))
    expected = "順序=%s" % ">".join(t[0] for t in urgent + rest)
    fmt = "最終行に「答え: 順序=T1>T2>…」の形で書いてください。"
    bare = ("次の障害チケットを、対応すべき順序に並べてください。\n"
            + fmt + "\n\n" + body)
    tech = ("次の障害チケットを対応順に並べてください。\n"
            "規則：締切まで4時間以内のチケットを最優先とし、その中では"
            "締切の早い順。残りは優先度（高→中→低）の順とし、同優先度"
            "では締切の早い順。\n" + fmt + "\n\n" + body)
    return bare, tech, expected


TASKS_V23 = [
    ("W1_meeting", _w1), ("W2_inquiry", _w2), ("W3_table", _w3),
    ("W4_schedule", _w4), ("W5_impact", _w5), ("W6_log", _w6),
    ("W7_telework", _w7), ("W8_jobmatch", _w8), ("W9_seen", _w9),
    ("W10_tickets", _w10),
]


def build_v23_cells(cycle, cell_factory):
    """40 cells: 10 tasks x bare/tech x minimal/low, variant rotates."""
    variant = (cycle - 1) % 3
    cells = []
    for name, builder in TASKS_V23:
        bare, tech, expected = builder(variant)
        for variant_name, prompt in (("bare", bare), ("tech", tech)):
            for effort in ("minimal", "low"):
                cells.append(cell_factory(
                    "%s_%s" % (name, variant_name), prompt, effort,
                    "practical_v23", variant_name, max_tokens=8000,
                    expected=expected,
                    extra={"task": name, "variant_index": variant}))
    return cells


def verify_v23():
    """Independent re-verification of every expected value."""
    # W1: decided counts per variant, hand-checked.
    assert [_w1(v)[2].split("、")[0] for v in range(3)] == \
        ["件数=2", "件数=2", "件数=3"]
    # W2: category/priority/deadline triples are the rule table itself.
    assert [_w2(v)[2] for v in range(3)] == [
        "分類=障害、優先度=高、回答期限=当日中",
        "分類=請求、優先度=中、回答期限=翌営業日",
        "分類=要望、優先度=低、回答期限=1週間以内"]
    # W3: recompute totals by hand arithmetic per variant.
    assert _w3(0)[2] == "合計=1830000円、最大部門=開発部、異常行=5"
    assert _w3(1)[2] == "合計=2860000円、最大部門=総務部、異常行=3"
    assert _w3(2)[2] == "合計=1605000円、最大部門=開発部、異常行=4"
    # W4: brute-force overlap/free-slot recheck with minute sets.
    for v in range(3):
        events = W4_VARIANTS[v]
        occ = {}
        overlap_names = set()
        for name, s, e in events:
            for m in range(_to_min(s), _to_min(e)):
                if m in occ:
                    overlap_names.add(tuple(sorted((occ[m], name))))
                occ[m] = name
        assert len(overlap_names) == 1, (v, overlap_names)
        free = next(st for st in range(540, 1020 - 59)
                    if all(m not in occ for m in range(st, st + 60)))
        assert ("空き=%d:%02d" % (free // 60, free % 60)) in _w4(v)[2]
    # W5: alternate closure by repeated full scan.
    for v in range(3):
        target, deps = W5_VARIANTS[v]
        affected = set()
        changed = True
        while changed:
            changed = False
            for k, ds in deps.items():
                if k not in affected and \
                        (target in ds or affected & set(ds)):
                    affected.add(k)
                    changed = True
        assert _w5(v)[2] == "影響件数=%d、影響=%s" % (
            len(affected),
            "、".join(k for k in deps if k in affected))
        assert "勤怠" not in _w5(v)[2]
    assert [len(W5_VARIANTS[v][1]) for v in range(3)] == [9, 8, 7]
    # W6: unique maximum in every variant.
    for v in range(3):
        counts = Counter(c for _t, c in W6_VARIANTS[v])
        top = sorted(counts.values(), reverse=True)
        assert top[0] > top[1]
    assert _w6(0)[2] == "最多=E_TIMEOUT、件数=5、初回=09:01、総件数=9"
    assert _w6(1)[2] == "最多=E_NET、件数=4、初回=13:04、総件数=8"
    assert _w6(2)[2] == "最多=E_DB、件数=5、初回=22:01、総件数=10"
    # W7: eligible / probation / training-missing pattern.
    assert [_w7(v)[2] for v in range(3)] == [
        "可否=可、上限=3日", "可否=不可、上限=0日", "可否=不可、上限=0日"]
    # W8: hand-checked missing skills.
    assert _w8(0)[2] == "一致=3件、不足=Cisco機器、英語"
    assert _w8(1)[2] == "一致=3件、不足=Terraform、英語"
    assert _w8(2)[2] == "一致=3件、不足=プロジェクト管理、英語"
    # W9: new candidate numbers, hand-checked against dup flags.
    assert [_w9(v)[2] for v in range(3)] == [
        "新規=2,4,6", "新規=2,4,6", "新規=2,3,5"]
    # W10: hand-checked orderings.
    assert _w10(0)[2] == "順序=T3>T2>T4>T5>T1"
    assert _w10(1)[2] == "順序=T4>T2>T3>T5>T1"
    assert _w10(2)[2] == "順序=T2>T4>T1>T5>T3"
    # Every prompt carries the answer format; variants actually differ.
    for _name, builder in TASKS_V23:
        prompts = [builder(v) for v in range(3)]
        for bare, tech, expected in prompts:
            assert "答え:" in bare and "答え:" in tech and expected
        assert len({p[0] for p in prompts}) == 3
    return True
