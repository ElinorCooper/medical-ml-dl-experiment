# 糖尿病与肝病风险预测实验

本项目比较传统机器学习与 PyTorch 深度 MLP 在两个医学表格数据集上的表现，并包含分层交叉验证、医学工作阈值、概率校准、Bootstrap 统计分析和 SHAP 解释。

## 当前版本

`v3_1_methodology_fix` 是当前方法学修正版。糖尿病主任务定义为确诊糖尿病（标签 2）对非确诊（标签 0 和 1）；ILPD 以肝病患者为阳性类。

| 版本 | 定位 | 糖尿病标签 | 深度学习 |
|---|---|---|---|
| `v1_baseline` | 历史基线 | `0 vs 1+2` | sklearn MLP |
| `v2_final` | 第一版正式实验 | `2 vs 0+1` | PyTorch Deep MLP |
| `v3_methodology` | 方法学增强版 | `2 vs 0+1`，含 OOF、校准和统计推断 | PyTorch OOF 与多随机种子 |
| `v3_1_methodology_fix` | 严格阈值迁移修正版 | `2 vs 0+1`，含等效性模型选择规则 | PyTorch OOF 与多随机种子 |

## 工程结构

```text
ml&dl/
├── experiment/                 # 预处理、模型、评估和解释模块
├── docs/design/                # 实验流程及特征工程说明
├── runs/                       # 分版本说明和本地运行结果
├── run_v1_baseline.py
├── run_v2_final.py
├── run_v3_methodology.py
├── run_v3_1_methodology_fix.py
├── requirements.txt
└── README.md
```

原始数据、训练模型和大体积运行产物不会提交到 GitHub。仓库只保留代码、设计说明及紧凑的可复现性汇总。

## 环境与运行

```powershell
cd "D:\ml&dl"
pip install -r requirements.txt
python run_v3_1_methodology_fix.py
```

运行入口应从项目根目录启动，以保证可以导入共享的 `experiment` 包。每个版本默认写入独立的 `runs/<version>/` 目录，不会互相覆盖。

## 方法学注意事项

v3.1 将 ILPD 的调参、校准和工作阈值选择全部限制在每个外层训练集内部，再把锁定阈值迁移到未见的外层验证折。糖尿病模型选择使用预先定义的等效容差，避免由无实际意义的微小数值差异决定主模型。
