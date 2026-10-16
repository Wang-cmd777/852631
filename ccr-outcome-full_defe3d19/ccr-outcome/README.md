# CCR-Insight · 阶段 1 计算原型（从报告重建）

> **来源说明**：本目录下的全部代码，是根据
> `ccr-insight_phase1_report_2e1d72e9.pdf`（信用报告消费者投诉处理结果的预测建模 · 阶段 1 报告）
> 正文中给出的模块职责表、伪代码与关键代码片段 **重建整理**而成，用于展示该项目所用的相关代码结构。
> 报告未附带完整源码文件，故此处按报告描述补齐为可运行、可测试的工程；
> 报告中的定量结果（n=67、36 正例、多数类 0.537、规则基线 0.358 等）需由团队真实数据复现。

## 项目结构

```
ccr-outcome/
├── config.py            # 随机种子/路径/字段/目标定义/超参数（单一事实来源）
├── src/
│   ├── config.py
│   ├── data_loader.py   # 解析内嵌 CSV 的 xlsx；校验、丢弃残缺行；派生 target
│   ├── features.py      # FeatureEncoder：固定词表独热编码，训练集内 fit（防泄漏）
│   ├── models.py        # MajorityBaseline / RuleBaseline + 四种 sklearn 模型工厂
│   ├── evaluate.py      # LOOCV、重复 K 折、自助置信区间
│   └── predict.py       # 输入校验 + 预测/弃权服务；bundle 存取
├── tests/test_project.py  # 报告所述 11 个单元/集成测试
├── run_phase1.py        # 一键重生成阶段 1 结果表
├── requirements.txt     # 固定版本依赖
├── data/                # 放置交付的 complaints_sample.xlsx
└── artifacts/           # 运行后生成 bundle
```

## 快速开始

```bash
pip install -r requirements.txt
# 将交付 xlsx 放入 data/complaints_sample.xlsx
python run_phase1.py                 # 生成表 4 结果 + 保存 bundle
python -m pytest tests/test_project.py -q   # 11 个测试
```

## 关键设计点（对应报告）

- **解析器**：xlsx 把整张 CSV 表按行塞进 A 列每个单元格，且含引号内逗号，
  必须用标准 `csv.reader` 而非 `split(',')`（`data_loader.load_raw`）。
- **边界/无效输入**：残缺行标记 `_ragged` 并丢弃；非法日期 `_is_iso_date` 过滤；
  非两类结果 `isin([POS,NEG])` 过滤；未见类别 → 独热行全 0（安全退化）。
- **防泄漏**：LOOCV 每折在训练折内重新 `fit` 编码器。
- **负面结果**：`RuleBaseline` 编码「违规使用报告更可能获救济」的领域直觉，
  阶段 1 证据显示方向相反（准确率 0.358），据此转向数据驱动学习。
