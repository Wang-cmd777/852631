"""run_phase1.py — 一键重生成阶段 1 的全部结果表（对应报告 §4.3 / §5 表 4）。

用法：将交付的 xlsx 放到 data/complaints_sample.xlsx 后运行：
    python run_phase1.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import config
from data_loader import load_clean
from evaluate import loocv, bootstrap_ci
from models import make_model
from features import FeatureEncoder
from predict import save_bundle


def main():
    df = load_clean()
    print(f"数据加载：n={len(df)}, 正例={int(df['target'].sum())}, "
          f"正例率={df['target'].mean():.3f}")

    # 各局样本与救济率（对应报告 §5 数据侧证据）
    print("\n按 Company 分布：")
    g = df.groupby("Company").agg(n=("target", "size"), relief=("target", "mean"))
    print(g.sort_values("n", ascending=False).to_string())

    # LOOCV 评估表（对应报告表 4）
    print("\nLOOCV 评估（n=%d）：" % len(df))
    print(f"{'方法':>10} {'准确率':>8} {'平衡准确率':>10} {'F1':>7} {'MCC':>8} {'用时(s)':>8}")
    for name in ["majority", "rule"]:
        t0 = time.time()
        m, oof = loocv(df, name)
        dt = time.time() - t0
        print(f"{name:>10} {m['accuracy']:>8.3f} {m['balanced_accuracy']:>10.3f} "
              f"{m['f1']:>7.3f} {m['mcc']:>8.3f} {dt:>8.1f}")
        if name == "majority":
            ci = bootstrap_ci((oof == df["target"].to_numpy()).astype(float))
            print(f"           自助 95% CI: [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")

    # 训练并保存一个学习型 bundle 供 predict.py 使用
    enc = FeatureEncoder().fit(df)
    X = enc.transform(df); y = df["target"].to_numpy()
    model = make_model("logreg").fit(X, y)
    save_bundle(config.BUNDLE_PATH, model, enc, threshold=0.2)
    print(f"\nbundle 已保存: {config.BUNDLE_PATH}")


if __name__ == "__main__":
    main()
