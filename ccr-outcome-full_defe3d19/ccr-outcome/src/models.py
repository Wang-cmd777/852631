"""models.py — 基线与四种模型族的工厂函数（统一 sklearn 接口）。"""
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

try:
    from . import config
except ImportError:
    import config


class MajorityBaseline(BaseEstimator, ClassifierMixin):
    """多数类基线：恒预测训练集中出现频率最高的类别。"""

    def __init__(self):
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        y = np.asarray(y)
        self.majority_ = int(np.argmax(np.bincount(y, minlength=2)))
        self.rate_ = float(np.mean(y == self.majority_))
        self.p_ = self.rate_ if self.majority_ == 1 else 1.0 - self.rate_
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_, dtype=int)

    def predict_proba(self, X):
        p1 = np.full(len(X), self.p_)
        return np.vstack([1 - p1, p1]).T


class RuleBaseline(BaseEstimator, ClassifierMixin):
    """朴素领域规则基线：以 Issue 独热位查表。

    领域直觉假设：「违规使用报告」（不认识的信用查询等）更可能获得实质纠正。
    命中该类 Issue → predict relief(1)，否则 explanation(0)。
    注：阶段 1 证据表明该直觉方向相反，准确率仅 0.358（负面结果）。
    """

    RULE_ISSUES = {
        "Improper use of your report",
        "Credit inquiries on your report that you don't recognize",
    }

    def __init__(self, encoder=None):
        self.encoder = encoder

    def _rule_positions(self):
        """定位对应 Issue 的独热列下标。"""
        if self.encoder is None:
            return []
        pos = []
        for i, (col, val) in enumerate(self.encoder.vocab):
            if col == "Issue" and any(kw.lower() in val.lower() for kw in self.RULE_ISSUES):
                pos.append(i)
        return pos

    def fit(self, X, y):
        self.rule_pos_ = self._rule_positions()
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        X = np.asarray(X)
        pred = np.zeros(len(X), dtype=int)
        if self.rule_pos_:
            hit = X[:, self.rule_pos_].max(axis=1) > 0
            pred[hit] = 1
        return pred

    def predict_proba(self, X):
        p1 = self.predict(X).astype(float)
        return np.vstack([1 - p1, p1]).T


def make_model(name, encoder=None, seed=config.RANDOM_SEED):
    """模型工厂：返回统一 sklearn 接口的分类器。"""
    name = name.lower()
    if name == "majority":
        return MajorityBaseline()
    if name == "rule":
        return RuleBaseline(encoder=encoder)
    if name in ("logreg", "logistic"):
        return LogisticRegression(C=config.LOGREG_C, max_iter=2000, random_state=seed)
    if name == "tree":
        return DecisionTreeClassifier(max_depth=3, random_state=seed)
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=config.FOREST_N_ESTIMATORS,
            max_depth=None,
            random_state=seed,
            n_jobs=1,
        )
    if name in ("svm", "svc"):
        return SVC(C=1.0, kernel="linear", probability=True, random_state=seed)
    raise ValueError(f"未知模型: {name}")


MODEL_FAMILIES = ["majority", "rule", "logreg", "tree", "forest", "svm"]
