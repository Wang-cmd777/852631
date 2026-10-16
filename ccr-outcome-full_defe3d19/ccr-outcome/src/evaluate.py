"""evaluate.py — LOOCV、重复 K 折、自助置信区间（防泄漏）。"""
import numpy as np

from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

try:
    from . import config
    from .features import FeatureEncoder
    from .models import make_model
except ImportError:
    import config
    from features import FeatureEncoder
    from models import make_model


def _metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def loocv(df, model_name, seed=config.RANDOM_SEED):
    """留一交叉验证；每折在训练折内 refit 编码器，杜绝词表泄漏。"""
    encoder_full = FeatureEncoder().fit(df)
    X = encoder_full.transform(df)
    y = df["target"].to_numpy(dtype=int)

    loo = LeaveOneOut()
    oof = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in loo.split(X):
        enc = FeatureEncoder().fit(df.iloc[train_idx])
        Xtr = enc.transform(df.iloc[train_idx])
        Xte = enc.transform(df.iloc[test_idx])
        model = make_model(model_name, encoder=enc, seed=seed).fit(Xtr, y[train_idx])
        oof[test_idx] = model.predict(Xte)
    return _metrics(y, oof), oof


def repeated_kfold(df, model_name, n_splits=5, n_repeats=10, seed=config.RANDOM_SEED):
    """重复分层 K 折（二次校验，降低单次划分方差）。"""
    X_full = FeatureEncoder().fit_transform(df)
    y = df["target"].to_numpy(dtype=int)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    accs = []
    for train_idx, test_idx in rskf.split(X_full, y):
        enc = FeatureEncoder().fit(df.iloc[train_idx])
        Xtr = enc.transform(df.iloc[train_idx])
        Xte = enc.transform(df.iloc[test_idx])
        model = make_model(model_name, encoder=enc, seed=seed).fit(Xtr, y[train_idx])
        accs.append(accuracy_score(y[test_idx], model.predict(Xte)))
    return np.asarray(accs)


def bootstrap_ci(scores, n_boot=2000, alpha=0.05, seed=config.RANDOM_SEED):
    """自助法 95% 置信区间。scores 为逐样本 0/1 正确标记或每折准确率。"""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    boots = np.array([
        rng.choice(scores, size=n, replace=True).mean() for _ in range(n_boot)
    ])
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return {"mean": float(scores.mean()), "ci_low": lo, "ci_high": hi}


if __name__ == "__main__":  # pragma: no cover
    import time
    from data_loader import load_clean

    df = load_clean()
    print(f"n={len(df)}, positives={int(df['target'].sum())}")
    for name in ["majority", "rule"]:
        t0 = time.time()
        m, _ = loocv(df, name)
        print(f"{name:>9}: acc={m['accuracy']:.3f} bal={m['balanced_accuracy']:.3f} "
              f"f1={m['f1']:.3f} mcc={m['mcc']:.3f}  ({time.time()-t0:.1f}s)")
