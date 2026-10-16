"""make_sample_data.py — 重建一份与报告统计特征一致的样例数据集。

报告未附原始 xlsx；本脚本按报告 §5 的数据侧证据生成可复现样例：
  - 有效样本 n=67（正例 36 / 负例 31），另含 1 条残缺行、1 条非两类结果被剔除
  - Company 分布：Experian 25、TransUnion 21、Equifax 21
  - 各局救济率：TransUnion≈0.95、Equifax≈0.71、Experian≈0.04
输出：data/complaints_sample.xlsx（A 列每单元格一条 CSV 记录）
"""
import csv
import io
import os

import openpyxl

try:
    from . import config
except ImportError:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    import config

OUT = config.RAW_XLSX
HEADER = config.EXPECTED_COLUMNS

POS = config.POSITIVE_LABEL
NEG = config.NEGATIVE_LABEL

# 规则命中类 Issue（"违规使用报告" 直觉），救济率实际偏低
RULE_ISSUES = [
    "Improper use of your report",
    "Credit inquiries on your report that you don't recognize",
]
NON_RULE_ISSUES = [
    "Incorrect information on your report",
    "Outdated information on your report",
]

# (company, n, n_relief, 主要 issue 类型, sub-product)
SPEC = [
    ("TRANSUNION INTERMEDIATE HOLDINGS, INC.", 21, 20, "nonrule", "Credit reporting"),
    ("EQUIFAX, INC.",                            21, 15, "mixed",   "Credit reporting"),
    ("EXPERIAN INFORMATION SERVICES, INC.",      25,  1, "rule",    "Credit reporting"),
]


def _row(i, company, state, zipc, relief, issue, has_pub):
    month = (i % 9) + 1
    resp = POS if relief else NEG
    return [
        f"2024-{month:02d}-15",
        "Credit reporting, credit repair services, or other personal consumer reports",
        "Credit reporting",
        issue,
        "",
        "",                                   # 投诉叙述正文（几乎全缺失）
        "Company has responded to the consumer" if has_pub else "",
        company,
        state, zipc, "", "",
        "Web",
        f"2024-{month:02d}-16",
        resp,
        "Yes",
    ]


def to_csv_line(values):
    s = io.StringIO()
    csv.writer(s).writerow(values)
    return s.getvalue().rstrip("\r\n")


def build_lines():
    lines = [to_csv_line(HEADER)]
    i = 0
    for company, n, n_relief, kind, _sp in SPEC:
        state = {"TRANSUNION INTERMEDIATE HOLDINGS, INC.": "IL",
                 "EQUIFAX, INC.": "GA",
                 "EXPERIAN INFORMATION SERVICES, INC.": "CA"}[company]
        zipc = {"IL": "60601", "GA": "30301", "CA": "90001"}[state]
        for j in range(n):
            relief = j < n_relief
            if kind == "rule":
                issue = RULE_ISSUES[j % len(RULE_ISSUES)]
            elif kind == "nonrule":
                issue = NON_RULE_ISSUES[j % len(NON_RULE_ISSUES)]
            else:  # mixed
                issue = (RULE_ISSUES + NON_RULE_ISSUES)[j % 4]
            lines.append(to_csv_line(_row(i, company, state, zipc, relief, issue,
                                          has_pub=(i % 3 == 0))))
            i += 1
    # 无效样本（应被 data_loader 剔除，使有效 n=67）
    lines.append(",".join(["2024-01-01"] + ["x"] * 5))          # 残缺行（仅 6 字段）
    lines.append(to_csv_line([
        "2024-02-02", "Student loan", "", "", "", "", "",
        "SOME STUDENT LENDER, INC.", "TX", "75001", "", "",
        "Web", "2024-02-03", "Closed", "Yes"]))                  # 非两类结果
    return lines


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    for r, line in enumerate(build_lines(), start=1):
        ws.cell(row=r, column=1, value=line)
    wb.save(OUT)
    print(f"样例数据已生成: {OUT}")


if __name__ == "__main__":
    main()
