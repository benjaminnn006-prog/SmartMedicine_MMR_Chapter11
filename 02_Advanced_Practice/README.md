# 智慧医学进阶实践：基于共表达网络的乳腺癌分子亚型分类

## 1. 实验目标

本实验构建一个完整、低算力的机器学习流程，用于区分 PAM50 Basal 亚型
和其他乳腺癌分子亚型。学生需要完成数据准备、特征选择、模型训练、验证
调参、模型保存、重新加载和测试推理。

该任务用于本科教学，不构成临床诊断工具。

## 2. 与基础实践的难度递进

| 实践层次 | 主要任务 | 是否训练模型 |
|---|---|---:|
| 基础实践 | 加载固定 Cox 系数，计算风险分数，验证生存分组 | 否 |
| 进阶实践 | 构建网络特征，训练模型，调参并完成测试推理 | 是 |

## 3. 数据与任务

数据来自提供的 `MMR.zip`。本实验从 9 个模块富集表中提取候选基因，
并与 TCGA 乳腺癌表达矩阵和 PAM50 标签匹配。

预处理后数据包含：

| 项目 | 数量 |
|---|---:|
| 模块候选基因 | 893 |
| 匹配表达基因 | 810 |
| 原发肿瘤样本 | 510 |
| 唯一患者 | 510 |
| Basal 样本 | 92 |
| 训练 / 验证 / 测试 | 306 / 102 / 102 |

只保留 TCGA 样本类型代码为 `01` 的原发肿瘤。每位患者只保留一个样本，
所以患者不会跨训练、验证和测试子集。

## 4. 方法流程

特征选择只在训练集上执行：

1. 按表达方差保留 150 个候选基因。
2. 根据训练样本计算基因 Pearson 相关系数。
3. 当绝对相关系数不低于 0.60 时建立共表达边。
4. 根据网络连接度和训练集类别效应选择 20 个基因。
5. 使用验证集选择逻辑回归正则化参数 `C`。
6. 合并训练集和验证集，重新拟合最终模型。
7. 保存模型，并由独立推理脚本重新加载后评估测试集。

实验同时训练方差基线。该基线只按训练集表达方差选择 20 个基因。

## 5. 环境与运行

推荐 Python 3.10 或更高版本。实验不需要 GPU。

```powershell
cd 02_Advanced_Practice
python -m pip install -r requirements.txt
python scripts\run_all.py
```

如果压缩包不在默认位置：

```powershell
python scripts\run_all.py --zip "..\source_archive\MMR.zip"
```

执行顺序：

```text
prepare_advanced_data.py
  -> train_advanced_model.py
  -> run_advanced_inference.py
  -> audit_overfitting.py
  -> verify_advanced_experiment.py
```

## 6. 主要输出

数据：

- `data/processed/advanced_subtype_dataset.csv`
- `data/processed/module_candidate_genes.csv`
- `data/processed/data_summary.json`

模型：

- `models/network_logistic_model.joblib`
- `models/variance_baseline_model.joblib`
- `models/model_metadata.json`

结果表：

- `outputs/tables/advanced_classification_metrics.csv`
- `outputs/tables/test_predictions.csv`
- `outputs/tables/feature_selection.csv`
- `outputs/tables/paired_model_comparison.csv`
- `outputs/tables/overfitting_audit_summary.json`

结果图：

- `outputs/figures/test_performance.png`
- `outputs/figures/model_comparison.png`
- `outputs/figures/coexpression_network.png`
- `outputs/figures/model_coefficients.png`
- `outputs/figures/overfitting_audit.png`

## 7. 固定划分结果

| 模型 | ROC AUC | 平均精确率 | 平衡准确率 | F1 | 假阳性 | 假阴性 |
|---|---:|---:|---:|---:|---:|---:|
| 方差基线 | 1.000 | 1.000 | 0.952 | 0.818 | 8 | 0 |
| 网络特征模型 | 1.000 | 1.000 | 0.964 | 0.857 | 6 | 0 |

两个模型在固定测试集上的排序指标相同。网络模型在阈值 0.5 下少产生两个
假阳性。固定划分 McNemar 精确检验为 `p = 0.6875`，所以该差异不能解释为
统计学显著优势。

## 8. 稳定性与负对照

20 个相同随机划分的配对比较结果为：

| 指标 | 网络模型均值 | 方差基线均值 | 平均差值 | 配对 Wilcoxon p |
|---|---:|---:|---:|---:|
| ROC AUC | 0.9924 | 0.9900 | 0.0024 | 0.0067 |
| 平衡准确率 | 0.9534 | 0.9420 | 0.0114 | 0.0599 |
| F1 | 0.8404 | 0.7998 | 0.0405 | 0.0483 |

这些划分共享部分样本，因此 p 值用于描述重采样稳定性，不能替代独立外部
队列检验。

30 次随机标签负对照的平均测试 ROC AUC 为 0.5056。排除候选池中可匹配的
9 个 PAM50 基因后，20 个随机划分的平均测试 ROC AUC 为 0.9918。

## 9. 结果解释边界

PAM50 亚型由基因表达模式定义，本实验的模型输入也是基因表达。因此接近
1.0 的 AUC 主要表示模型成功恢复了亚型相关表达模式，而不是预测了独立
临床结局。

排除 9 个直接 PAM50 基因不能消除这一同源性，因为其他基因仍可携带与
PAM50 亚型相关的表达信号。

候选基因池来自原 MMR 研究提供的模块富集表。上游模块没有在每个训练划分
内重新构建，因此本实验不是完全嵌套的从头发现流程。结果适合教学演示和
方法验证，不应表述为严格外部泛化或临床效用证据。

完整审计见 `RESULT_AUDIT_REPORT.md` 和 `OVERFITTING_AUDIT.md`。

## 10. 教学建议

学生应同时报告固定划分、多随机划分和随机标签负对照。可进一步修改
相关阈值、候选特征数或最终特征数，观察网络稀疏度和分类性能的变化。
不得根据测试集结果反复调整特征或超参数。
