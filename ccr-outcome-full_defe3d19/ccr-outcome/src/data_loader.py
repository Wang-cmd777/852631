"""data_loader.py — 解析「A 列每单元格一条 CSV 记录」的 xlsx；校验、丢弃残缺行、派生 target。"""
import csv
import io
import re

import pandas as pd

try:
    from . import config
except ImportError:  # 允许脚本式运行
    import config

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _read_cell_lines(path):
    """取 A 列所有非空单元格文本（每个单元格是一条完整 CSV 记录）。"""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    lines = []
    for row in ws.iter_rows(min_col=1, max_col=1, values_only=True):
        cell = row[0]
        if cell is None:
            continue
        text = str(cell)
        # 单元格可能本身就含换行；按原样加入，交由 csv.reader 统一解析
        if text.strip() == "":
            continue
        lines.append(text.rstrip("\n"))
    wb.close()
    return lines


def _is_iso_date(value):
    """边界处理：仅接受严格的 ISO 日期 YYYY-MM-DD。"""
    if value is None:
        return False
    s = str(value).strip()
    if not _ISO_DATE_RE.match(s):
        return False
    try:
        y, m, d = (int(x) for x in s.split("-"))
        pd.to_datetime(s, format="%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def load_raw(path):
    """用标准 CSV 解析器处理引号内逗号（如公司名含逗号），并标记残缺行。"""
    lines = _read_cell_lines(path)                      # 取 A 列所有非空单元格
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if not rows:
        raise ValueError("xlsx A 列为空，无法解析")

    header, body = rows[0], rows[1:]
    n = len(header)
    norm = [r + [""] * (n - len(r)) if len(r) < n else r[:n] for r in body]  # 规整残缺行
    df = pd.DataFrame(norm, columns=header)
    df["_ragged"] = [len(r) != n for r in body]         # 标记而非崩溃
    return df


def load_clean(path=None):
    """丢弃残缺/非法日期/非两类结果行；派生 target 与 has_public_response。"""
    path = path or config.RAW_XLSX
    df = load_raw(path)
    df = df[~df["_ragged"]].copy()                      # 残缺行 → 丢弃

    df = df[df[config.DATE_COLUMN].apply(_is_iso_date)].copy()           # 边界: 非法日期
    df = df[df[config.RESPONSE_COLUMN].isin(config.TARGETS)].copy()      # 仅保留两类结果

    df["target"] = (df[config.RESPONSE_COLUMN] == config.POSITIVE_LABEL).astype(int)
    df["has_public_response"] = (df[config.PUBLIC_RESPONSE_COLUMN].fillna("") != "").astype(int)

    return df.drop(columns=["_ragged"]).reset_index(drop=True)


if __name__ == "__main__":
    d = load_clean()
    print("n =", len(d))
    print("positives =", int(d["target"].sum()))
    print(d[config.CATEGORICAL_FEATURES].head())
