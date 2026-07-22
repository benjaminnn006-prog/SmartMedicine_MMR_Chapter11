# 第11章智慧医学项目：基础实践

## 项目名称

基于乳腺癌基因表达数据的预后风险推理与生存分析

## 实验定位

本项目是面向跨专业本科生的基础实践，侧重“使用预设模型完成推理并验证结果”。学生不需要训练神经网络，也不需要处理原始芯片文件。实验直接使用 `MMR.zip` 中的乳腺癌表达数据、总体生存信息以及 `LMcox.csv` 提供的固定 Cox 系数。

程序首先计算每位患者的风险分数，再按照参考 R 流程将患者分为高风险组和低风险组。最后使用 Kaplan–Meier 曲线、log-rank 检验、风险比和 C-index 评价风险分层结果。

## 学习目标

完成本实验后，学生应能够：

1. 说明基因表达数据、随访时间、事件状态和删失的基本含义。
2. 使用固定 Cox 系数计算患者的预后风险分数。
3. 理解风险分组与“预测是否死亡”不是同一任务。
4. 阅读 Kaplan–Meier 曲线、log-rank 检验、风险比和 C-index。
5. 认识教学复现、模型训练和独立临床验证之间的区别。

## 实验数据

数据由 `scripts/prepare_basic_data.py` 从指定的 `MMR.zip` 中提取。基础实践只保留运行实验所需的小型数据表。

| 数据文件 | 内容 |
|---|---|
| `basic_inference_input.csv` | 580个匹配样本的基因表达值与生存结局 |
| `cox_coefficients.csv` | `MMR/LMcox.csv` 中的10个固定 Cox 系数 |
| `selected_gene_expression.csv` | 所选基因的表达矩阵 |
| `data_summary.json` | 数据来源、样本数、事件数和模型来源 |

`OS=1` 表示观察到死亡事件，`OS=0` 表示随访结束时未观察到死亡事件，即删失。`OS.time` 表示随访时间，单位为天。

## 实验原理

### 1. 固定模型推理

对样本 \(i\)，风险分数按下式计算：

```text
risk score_i = Σ(expression_ij × coefficient_j)
```

其中，`expression_ij` 是样本 \(i\) 的第 \(j\) 个基因表达值，`coefficient_j` 是 `LMcox.csv` 提供的 Cox 系数。本实验不重新估计这些系数。

### 2. 风险分组

参考原始 R 流程，程序以全部样本风险分数的均值为阈值：

```text
risk score > mean risk score  -> High risk
risk score <= mean risk score -> Low risk
```

原始流程先对风险分数进行标准化，再以0为界分组。该做法与使用原始风险分数均值作为阈值等价。

### 3. 生存分析

本实验使用以下方法验证风险分层：

| 方法 | 回答的问题 |
|---|---|
| Kaplan–Meier 曲线 | 两组的生存概率是否随时间出现分离 |
| log-rank 检验 | 两组完整生存曲线的差异是否具有统计学证据 |
| Cox 风险比 | 高风险组的瞬时事件风险约为低风险组的多少倍 |
| Harrell C-index | 连续风险分数对患者风险先后顺序的区分能力 |

普通准确率、混淆矩阵和二分类 ROC 不作为本实验的主要结果，因为它们不能正确处理删失和不同随访时间。

## 环境要求

- Python 3.10 或更高版本
- 普通个人电脑即可运行
- 不需要 GPU

安装依赖：

```bash
pip install -r requirements.txt
```

## 运行方法

### 方法一：一条命令完成全部步骤

```bash
python scripts/run_all.py --zip ..\source_archive\MMR.zip
```

脚本将依次完成数据提取、固定模型推理、生存分析和结果校验。

### 方法二：分步骤运行

第一步，从压缩包提取教学数据：

```bash
python scripts/prepare_basic_data.py --zip ..\source_archive\MMR.zip
```

第二步，运行固定模型推理和生存分析：

```bash
python scripts/run_basic_inference.py
```

第三步，检查文件和数值是否一致：

```bash
python scripts/verify_basic_experiment.py
```

当终端显示 `All basic-practice verification checks passed.` 时，说明基础实践已完整运行。

## 输出文件

### 表格

| 输出文件 | 作用 |
|---|---|
| `basic_survival_predictions.csv` | 每个样本的风险分数、标准化风险分数和风险组 |
| `basic_survival_metrics.csv` | 生存分析主要指标 |
| `basic_survival_metrics.json` | 便于程序读取的主要指标 |
| `risk_group_summary.csv` | 两组的样本数、事件数和 Kaplan–Meier 生存率 |
| `kaplan_meier_curve_data.csv` | 绘制生存曲线所用的逐时间点数据 |
| `experiment_provenance.json` | 模型来源、分组规则和解释边界 |

### 图像

| 输出文件 | 作用 |
|---|---|
| `kaplan_meier_curve.png` | 高低风险组 Kaplan–Meier 生存曲线 |
| `risk_score_distribution.png` | 风险分数分布与均值阈值 |
| `fixed_model_coefficients.png` | 固定模型中10个基因的 Cox 系数 |

## 已复现结果

使用当前 `MMR.zip` 可以得到以下结果：

| 指标 | 结果 |
|---|---:|
| 匹配样本数 | 580 |
| 总体生存事件数 | 101 |
| 高风险组样本数 | 275 |
| 低风险组样本数 | 305 |
| log-rank p 值 | 0.0040 |
| 高风险组风险比 | 1.80 |
| 风险比95%置信区间 | 1.20–2.71 |
| Harrell C-index | 0.565 |

Kaplan–Meier 曲线和 log-rank 检验表明，高风险组总体生存较差。风险比说明高风险组的瞬时死亡风险约为低风险组的1.80倍。C-index 为0.565，说明连续风险分数的个体排序能力有限。因此，本实验可支持“存在群体风险分层信号”的结论，但不能说明模型已经达到临床应用水平。

## 文件结构

```text
SmartMedicine_MMR_Chapter11/01_Basic_Practice/
├─ README.md
├─ VALIDATION_REPORT.md
├─ requirements.txt
├─ scripts/
│  ├─ prepare_basic_data.py
│  ├─ run_basic_inference.py
│  ├─ verify_basic_experiment.py
│  └─ run_all.py
├─ data/
│  └─ processed/
│     ├─ basic_inference_input.csv
│     ├─ cox_coefficients.csv
│     ├─ data_summary.json
│     └─ selected_gene_expression.csv
└─ outputs/
   ├─ figures/
   │  ├─ fixed_model_coefficients.png
   │  ├─ kaplan_meier_curve.png
   │  └─ risk_score_distribution.png
   └─ tables/
      ├─ basic_survival_metrics.csv
      ├─ basic_survival_metrics.json
      ├─ basic_survival_predictions.csv
      ├─ experiment_provenance.json
      ├─ kaplan_meier_curve_data.csv
      └─ risk_group_summary.csv
```

## 教学任务

1. 找出正系数和负系数的基因，并说明系数符号对风险分数的影响。
2. 比较高风险组和低风险组的5年 Kaplan–Meier 生存率。
3. 根据 log-rank p 值判断两组生存曲线是否存在统计学差异。
4. 解释风险比为1.80的含义。
5. 讨论为什么 C-index 为0.565时不能宣称模型具有很高的个体预测能力。

## 结果边界

本实验是对给定代码包的教学性复现，不是独立临床验证。固定系数与验证数据来自同一提供资源，实验也没有重新执行原始 CEL 文件标准化、WGCNA 网络构建或模型训练。`LMcox.csv` 中的基因系数仅作为压缩包提供的固定模型使用，不应被单独解释为已经获得统计学显著性的生物标志物。

进阶实践将单独完成数据划分、轻量模型训练、验证集选择和测试集推理，从而形成“训练与推理”的完整流程。
