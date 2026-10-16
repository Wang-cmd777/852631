"""tests/test_project.py — 11 个单元/集成测试（对应报告 §4.3 的测试口径）。"""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import config
import data_loader
from features import FeatureEncoder
from models import make_model, RuleBaseline, MajorityBaseline


# --- 构造一个小型「A 列每单元格一条 CSV」的合成 xlsx -------------------------
HEADER = ",".join(config.EXPECTED_COLUMNS)
ROWS = [
    HEADER,
    # 36 条正例 + 31 条负例由 make_synthetic 生成
]

def _make_synthetic(n_pos=36, n_neg=31):
    import csv
    rows = [HEADER]
    companies = ["EXPERIAN INFORMATION SERVICES, INC.", "TRANSUNION INTERMEDIATE HOLDINGS, INC.", "EQUIFAX, INC."]
    issues = ["Incorrect information on your report", "Improper use of your report", "Credit inquiries on your report that you don't recognize"]
    for i in range(n_pos + n_neg):
        pos = i < n_pos
        rec = [
            f"2024-0{(i % 9) + 1}-15",
            "Credit reporting, credit repair services, or other personal consumer reports",
            "Credit reporting",
            issues[i % len(issues)],
            "",
            "",
            "" if i % 3 else "Company has responded to the consumer",
            companies[i % len(companies)],
            "CA", "90001", "", "",
            "Web",
            f"2024-0{(i % 9) + 1}-16",
            config.POSITIVE_LABEL if pos else config.NEGATIVE_LABEL,
            "Yes",
        ]
        s = io.StringIO()
        csv.writer(s).writerow(rec)
        rows.append(s.getvalue().rstrip("\r\n"))
    # 追加 1 条残缺行（仅 6 字段）→ 应被剔除
    rows.append(",".join(["2024-01-01"] + ["x"] * 5))
    # 追加 1 条非两类结果（学生贷款样本）→ 应被剔除
    rows.append(",".join('"{}"'.format(c.replace(",", " ")) if "," in c else c for c in [
        "2024-02-02", "Student loan", "", "", "", "", "", "SOME LENDER, INC.", "TX", "75001",
        "", "", "Web", "2024-02-03", "Closed", "Yes"]))
    return rows


@pytest.fixture(scope="module")
def synthetic_xlsx(tmp_path_factory):
    import openpyxl
    rows = _make_synthetic()
    wb = openpyxl.Workbook()
    ws = wb.active
    for i, r in enumerate(rows, start=1):
        ws.cell(row=i, column=1, value=r)
    p = tmp_path_factory.mktemp("data") / "synthetic.xlsx"
    wb.save(p)
    return str(p)


def test_parser_column_count(synthetic_xlsx):
    """1) 解析正确性：16 个 CFPB 列（+ 内部 _ragged 标记列 = 17）。"""
    df = data_loader.load_raw(synthetic_xlsx)
    assert df.shape[1] == len(config.EXPECTED_COLUMNS) + 1  # 含 _ragged
    assert list(df.columns[:16]) == config.EXPECTED_COLUMNS


def test_parser_drops_ragged(synthetic_xlsx):
    """2) 残缺行被标记并丢弃 → 有效计数减少。"""
    raw = data_loader.load_raw(synthetic_xlsx)
    assert raw["_ragged"].sum() >= 1
    clean = data_loader.load_clean(synthetic_xlsx)
    assert len(clean) == 67


def test_target_semantics(synthetic_xlsx):
    """3) target 语义：Positive→1，36 个正例。"""
    df = data_loader.load_clean(synthetic_xlsx)
    assert int(df["target"].sum()) == 36
    pos = df[df["target"] == 1]["Company response to consumer"].unique()
    assert set(pos) == {config.POSITIVE_LABEL}


def test_non_binary_response_dropped(synthetic_xlsx):
    """4) 非两类结果（学生贷款）被剔除。"""
    df = data_loader.load_clean(synthetic_xlsx)
    assert set(df["Company response to consumer"].unique()) <= set(config.TARGETS)


def test_has_public_response_flag(synthetic_xlsx):
    """5) has_public_response 派生正确（0/1）。"""
    df = data_loader.load_clean(synthetic_xlsx)
    assert set(df["has_public_response"].unique()) <= {0, 1}


def test_encoder_determinism(synthetic_xlsx):
    """6) 编码器确定性：同输入两次 fit 词表一致。"""
    df = data_loader.load_clean(synthetic_xlsx)
    e1 = FeatureEncoder().fit(df)
    e2 = FeatureEncoder().fit(df)
    assert e1.vocab == e2.vocab
    assert np.array_equal(e1.transform(df), e2.transform(df))


def test_encoder_unseen_category(synthetic_xlsx):
    """7) 未见类别 → 独热行全为 0（安全退化）。"""
    df = data_loader.load_clean(synthetic_xlsx)
    enc = FeatureEncoder().fit(df)
    unseen = df.iloc[[0]].copy()
    for c in config.CATEGORICAL_FEATURES:
        unseen[c] = "___UNSEEN___"
    X = enc.transform(unseen)
    assert X.sum() == 0


def test_majority_baseline_frequency(synthetic_xlsx):
    """8) 多数类基线频率一致性。"""
    enc = FeatureEncoder().fit(data_loader.load_clean(synthetic_xlsx))
    df = data_loader.load_clean(synthetic_xlsx)
    X = enc.transform(df); y = df["target"].to_numpy()
    mb = MajorityBaseline().fit(X, y)
    assert mb.predict(X)[:5].tolist() == [mb.majority_] * 5
    assert abs(mb.rate_ - y.mean()) < 1e-9


def test_rule_baseline_interface(synthetic_xlsx):
    """9) 规则基线可运行且输出 0/1。"""
    df = data_loader.load_clean(synthetic_xlsx)
    enc = FeatureEncoder().fit(df); X = enc.transform(df)
    rb = make_model("rule", encoder=enc).fit(X, df["target"].to_numpy())
    pred = rb.predict(X)
    assert set(np.unique(pred)) <= {0, 1}


def test_predict_service_missing_field():
    """10) 预测服务对缺失字段稳健（弃权而非崩溃）。"""
    from predict import Predictor
    class _M:
        def predict_proba(self, X): return np.array([[0.5, 0.5]])
    bundle = {"model": _M(), "encoder": FeatureEncoder(), "conformal_threshold": 0.2}
    p = Predictor(bundle)
    out = p.predict({"Issue": "x"})   # 缺字段
    assert out["abstain"] is True


def test_predict_service_injection():
    """11) 预测服务对注入字符串稳健（异常长值 → 弃权）。"""
    from predict import Predictor, validate_record, InputValidationError
    class _M:
        def predict_proba(self, X): return np.array([[0.5, 0.5]])
    bundle = {"model": _M(), "encoder": FeatureEncoder().fit(
        pd.DataFrame([{"Issue": "a", "Product": "p", "Company": "c"}])), "conformal_threshold": 0.2}
    p = Predictor(bundle)
    rec = {"Issue": "x" * 500, "Product": "p", "Company": "c",
           "Date received": "2024-01-01", "Company response to consumer": config.POSITIVE_LABEL}
    out = p.predict(rec)
    assert out["abstain"] is True
