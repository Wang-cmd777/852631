"""predict.py — 输入校验 + 预测 / 弃权服务（低置信或无效输入 → 转人工）。"""
import numpy as np

try:
    from . import config
    from .features import FeatureEncoder
except ImportError:
    import config
    from features import FeatureEncoder

REQUIRED_FIELDS = ["Issue", "Product", "Company", "Date received", "Company response to consumer"]


class InputValidationError(ValueError):
    """非法/缺失输入。"""


def validate_record(record: dict):
    """边界处理：缺失关键字段或注入型非法值 → 抛错触发弃权，而非崩溃式预测。"""
    if not isinstance(record, dict):
        raise InputValidationError("record 必须是 dict")
    for f in REQUIRED_FIELDS:
        if f not in record:
            raise InputValidationError(f"缺失字段: {f}")
    # 拒绝明显的注入/异常长值
    for f in config.CATEGORICAL_FEATURES:
        v = record.get(f, "")
        if isinstance(v, str) and len(v) > 200:
            raise InputValidationError(f"字段 {f} 值异常过长，疑似注入")
    return True


class Predictor:
    """封装 bundle：编码器 + 模型 + 弃权阈值。"""

    def __init__(self, bundle):
        self.model = bundle["model"]
        self.encoder = bundle["encoder"]
        self.threshold = bundle.get("conformal_threshold", 0.5)

    def predict(self, record: dict):
        """返回 {label, proba, abstain}。非法输入或低置信 → abstain=True（转人工）。"""
        try:
            validate_record(record)
        except InputValidationError as e:
            return {"label": None, "proba": None, "abstain": True, "reason": str(e)}

        import pandas as pd
        row = pd.DataFrame([{k: record.get(k, "") for k in self.encoder.columns}])
        X = self.encoder.transform(row)

        # 未见类别 → 独热行全为 0（安全退化）→ 触发弃权
        if X.sum() == 0:
            return {"label": None, "proba": None, "abstain": True,
                    "reason": "全部类别取值未见，无法可靠预测"}

        proba = float(self.model.predict_proba(X)[0, 1])
        label = int(proba >= 0.5)
        # 置信度不足（远离决策边界）→ 弃权
        margin = abs(proba - 0.5) / 0.5
        abstain = margin < self.threshold
        return {"label": label, "proba": proba, "abstain": bool(abstain),
                "reason": "low-confidence" if abstain else None}


def save_bundle(path, model, encoder, threshold=None):
    import joblib, os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({
        "model": model,
        "encoder": encoder,
        "conformal_threshold": threshold if threshold is not None else config.CONFORMAL_ALPHA,
        "feature_version": config.FEATURE_VERSION,
    }, path)
    return path


def load_bundle(path=None):
    import joblib
    return joblib.load(path or config.BUNDLE_PATH)
