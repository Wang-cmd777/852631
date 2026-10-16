"""单一事实来源：随机种子、路径、字段/目标定义、超参数。"""
import os

# ---------------------------------------------------------------------------
# 复现性
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "..", "data")
RAW_XLSX = os.path.join(DATA_DIR, "complaints_sample.xlsx")
BUNDLE_PATH = os.path.join(_HERE, "..", "artifacts", "phase1_bundle.joblib")

# ---------------------------------------------------------------------------
# 字段定义（交付 xlsx 每行内嵌 CSV，共 16 个 CFPB 列）
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS = [
    "Date received",
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Consumer complaint narrative",
    "Company public response",
    "Company",
    "State",
    "ZIP code",
    "Tags",
    "Consumer consent provided?",
    "Submitted via",
    "Date sent to company",
    "Company response to consumer",
    "Timely response?",
]

DATE_COLUMN = "Date received"
RESPONSE_COLUMN = "Company response to consumer"
PUBLIC_RESPONSE_COLUMN = "Company public response"

# ---------------------------------------------------------------------------
# 目标语义
# ---------------------------------------------------------------------------
# y = 1 「非金钱救济结案」：消费者获得实质性纠正
POSITIVE_LABEL = "Closed with non-monetary relief"
# y = 0 「解释性结案」：未获纠正
NEGATIVE_LABEL = "Closed with explanation"

TARGETS = [POSITIVE_LABEL, NEGATIVE_LABEL]

# 独热编码使用的分类字段（本阶段的结构化特征）
CATEGORICAL_FEATURES = ["Issue", "Product", "Sub-product", "Company", "Submitted via"]

# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------
FEATURE_VERSION = "phase1-onehot-v1"
CONFORMAL_ALPHA = 0.10           # 弃权阈值显著性水平（后续阶段使用）
FOREST_N_ESTIMATORS = 300
LOGREG_C = 1.0
