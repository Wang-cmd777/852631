"""features.py — 固定词表的独热编码器；在训练集内 fit，防止词表泄漏。"""
import numpy as np
import pandas as pd

try:
    from . import config
except ImportError:
    import config


class FeatureEncoder:
    """确定性的独热编码。

    - fit 时按 (字段, 取值) 排序固定词表，保证跨运行一致。
    - transform 时未见过的类别取值 → 该行对应位全为 0（安全退化，触发后续弃权）。
    - 每折 LOOCV 单独 refit，绝不使用测试信息。
    """

    def __init__(self, columns=None):
        self.columns = list(columns or config.CATEGORICAL_FEATURES)
        self.vocab = []            # [(col, value), ...] 固定顺序
        self.fitted = False

    def fit(self, df):
        vocab = []
        for col in self.columns:
            if col not in df.columns:
                continue
            values = sorted({str(v) for v in df[col].dropna().unique()})
            for v in values:
                vocab.append((col, v))
        self.vocab = vocab
        self.fitted = True
        return self

    def transform(self, df):
        if not self.fitted:
            raise RuntimeError("FeatureEncoder 未 fit")
        X = np.zeros((len(df), len(self.vocab)), dtype=float)
        index = {key: i for i, key in enumerate(self.vocab)}
        for r in range(len(df)):
            for col in self.columns:
                if col not in df.columns:
                    continue
                key = (col, str(df[col].iloc[r]))
                j = index.get(key)
                if j is not None:
                    X[r, j] = 1.0
        return X

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

    # 便捷元数据
    def feature_names(self):
        return [f"{c}={v}" for c, v in self.vocab]

    @property
    def n_features(self):
        return len(self.vocab)
