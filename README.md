# 第11章智慧医学分层实践

本仓库是《人工智能实验教程》第11章“智慧医学项目”的配套代码，面向跨专业本科生，提供两项由浅入深、普通 CPU 即可复现的实践。

代码仓库：https://github.com/benjaminnn006-prog/SmartMedicine_MMR_Chapter11

## 实践内容

| 层次 | 实践任务 | 模型训练 | 主要评价 |
|---|---|---:|---|
| 基础实践 | 加载给定 Cox 系数，完成乳腺癌生存风险推理与分层验证 | 否 | Kaplan-Meier、log-rank、风险比、C-index |
| 进阶实践 | 构建共表达特征，完成 PAM50 Basal 亚型模型训练、验证、保存与测试推理 | 是 | ROC/PR、混淆矩阵、重复划分、随机标签负对照 |

## 仓库结构

```text
SmartMedicine_MMR_Chapter11/
|-- 01_Basic_Practice/       基础实践代码与说明
|-- 02_Advanced_Practice/    进阶实践代码、审计与说明
|-- docs/figures/            教材使用的代表性结果图
|-- source_archive/          MMR.zip 放置与校验说明
|-- run_all.py               两项实践统一入口
|-- requirements.txt         合并依赖
|-- CITATION.cff             引用信息
`-- NOTICE.md                数据、用途与第三方权利说明
```

## 环境要求

- Python 3.10 或更高版本
- 普通 CPU，建议 8 GB 内存
- 不需要 GPU

安装依赖：

```bash
git clone https://github.com/benjaminnn006-prog/SmartMedicine_MMR_Chapter11.git
cd SmartMedicine_MMR_Chapter11
python -m pip install -r requirements.txt
```

## 数据准备

课程数据包 `MMR.zip` 不随仓库分发。请在获得合法授权后，将文件放在：

```text
source_archive/MMR.zip
```

用于本教材复现的文件校验信息：

```text
size:   354004532 bytes
SHA256: 4AA14BBFB639EE24DD4A196085165FB3E71D441ADB0569E93A662B0A34E9BE64
```

详见 [`source_archive/README.md`](source_archive/README.md)。

## 一键运行

在仓库根目录执行：

```bash
python run_all.py
```

也可显式指定数据包：

```bash
python run_all.py --zip /path/to/MMR.zip
```

只运行单项实践：

```bash
cd 01_Basic_Practice
python scripts/run_all.py --zip ../source_archive/MMR.zip

cd ../02_Advanced_Practice
python scripts/run_all.py --zip ../source_archive/MMR.zip
```

## 已验证结果

### 基础实践

| 指标 | 结果 |
|---|---:|
| 匹配样本数 / 事件数 | 580 / 101 |
| log-rank p 值 | 0.0040 |
| 高风险组风险比 | 1.803（95% CI 1.199-2.711） |
| Harrell C-index | 0.565 |

### 进阶实践

| 指标 | 网络模型结果 |
|---|---:|
| 固定测试集样本数 | 102 |
| ROC AUC / AP | 1.000 / 1.000 |
| 平衡准确率 / F1 | 0.964 / 0.857 |
| 20 次重复划分平均 AUC | 0.9924 |
| 30 次随机标签平均 AUC | 0.5056 |

## 科学解释边界

基础实践使用课程包提供的固定系数和数据，属于教学性复现，不是独立临床验证。进阶实践的 PAM50 标签与模型输入均来自基因表达，接近 1.0 的 AUC 主要表示亚型表达模式重建，不代表预后、疗效或临床诊断预测。网络模型相对方差基线的平均 AUC 改进为 0.0024，应描述为小幅稳定改进，不应表述为决定性优势。

本项目仅用于教学与方法演示，不得替代临床诊断或治疗决策。

## 引用

数据与方法背景参考：

> Guo L, Zhang K, Bing Z. Application of a co-expression network for the analysis of aggressive and non-aggressive breast cancer cell lines. *Molecular Medicine Reports*. 2017;16:7967-7978. doi:10.3892/mmr.2017.7608.

引用本仓库时请同时使用根目录的 `CITATION.cff`。
