# final_v2 实验说明

## 1. 版本关系

- `results/diabetes` 与 `results/ilpd`：初版 baseline，保留用于复核。
- `results/final_v2`：根据专家审查后重新训练的正式版本，不覆盖 baseline。

正式运行命令：

```powershell
python run_final_v2.py --output-dir results/final_v2 --ilpd-repeats 5 --bootstrap 1000
```

## 2. final_v2 的主要修正

1. 糖尿病主任务改为确诊糖尿病：`Diabetes_012 == 2` 为阳性，0 和 1 为阴性。
2. `0 vs 1+2` 作为糖代谢异常敏感性分析单独保存。
3. 保留默认 0.5 阈值，同时由验证集或 OOF 预测选择 Recall≥0.90 和 Recall≥0.85 阈值。
4. 新增 Specificity、NPV、Balanced Accuracy、MCC、Brier Score 和预测阳性率。
5. 糖尿病参数和阈值确定后，经典模型使用完整官方训练集重拟合。
6. 深度学习改为 PyTorch 三隐藏层 MLP：`21-128-64-32-1`。
7. PyTorch MLP 使用 CUDA、加权 BCE、AdamW、Dropout 和基于验证 AP 的 Early Stopping。
8. MLP 确定最佳 epoch 后，使用完整官方训练集按该 epoch 重新训练最终模型。
9. ILPD 使用 5×5 RepeatedStratifiedKFold，以平均 AP 选参。
10. ILPD 比较是否把 TB、DB 加入 log1p 变换。
11. ILPD 测试指标增加 1000 次分层 Bootstrap 95% CI。
12. 两个任务都保存原始测试集和“训练时未见特征画像”敏感性结果。
13. XGBoost 保存全局 SHAP，并保存真阳性和假阴性局部 waterfall 图。
14. 修复模块化重构后旧 ILPD joblib 无法加载的问题。

## 3. PyTorch MLP 收敛

| 项目 | 正式结果 |
|---|---:|
| 设备 | CUDA |
| 网络 | 21-128-64-32-1 |
| 最大 epoch | 150 |
| Early Stopping patience | 15 |
| 实际停止 epoch | 48 |
| 最佳 epoch | 33 |
| 最佳验证 AP | 0.4303 |

训练 Loss 从约 0.922 持续降至 0.852；验证 Loss 早期下降后缓慢回升。验证 AP 在第 33 轮达到最佳，此后没有稳定改善。因此不建议继续增加实际训练轮数。

## 4. 糖尿病确诊主任务

默认 0.5 阈值：

| 模型 | Recall | Specificity | ROC-AUC | AP |
|---|---:|---:|---:|---:|
| LR | 0.762 | 0.728 | 0.820 | 0.397 |
| RF | 0.757 | 0.736 | 0.826 | 0.424 |
| XGBoost | 0.795 | 0.711 | 0.829 | 0.431 |
| PyTorch Deep MLP | 0.812 | 0.692 | 0.828 | 0.431 |

验证集 Recall≥0.90 阈值应用到测试集后：

| 模型 | Recall | Precision | Specificity |
|---|---:|---:|---:|
| LR | 0.898 | 0.250 | 0.563 |
| RF | 0.902 | 0.252 | 0.568 |
| XGBoost | 0.901 | 0.254 | 0.571 |
| PyTorch Deep MLP | 0.906 | 0.250 | 0.561 |

按预先定义的“Recall≥0.90 后优先 AP/Precision”规则，XGBoost 是当前更合适的主模型；PyTorch MLP 作为深度学习对照，性能非常接近。

## 5. ILPD

5×5 重复 CV 的 OOF 结果显示 LR 最稳定；RF/XGBoost 已通过更浅深度和更大叶节点限制降低复杂度。

测试集默认 0.5 阈值下：

| 模型 | Recall | Specificity | ROC-AUC | AP |
|---|---:|---:|---:|---:|
| LR | 0.578 | 0.824 | 0.724 | 0.877 |
| SVM-RBF | 0.904 | 0.147 | 0.729 | 0.877 |
| RF | 0.566 | 0.794 | 0.720 | 0.877 |
| XGBoost | 0.867 | 0.324 | 0.681 | 0.847 |

OOF Recall≥0.90 阈值在独立测试集上的 Recall 为 0.855～0.880，没有全部达到 0.90。这属于小样本泛化波动，不能根据测试集重新修改阈值。以识别肝病患者为主要目标时，SVM-RBF 是较合理的候选，但其 Specificity 较低。

SVM-RBF 在 OOF 阈值下的分层 Bootstrap 结果：

- Recall：0.867，95% CI 0.795～0.940
- Specificity：0.265，95% CI 0.118～0.412
- ROC-AUC：0.729，95% CI 0.641～0.821
- AP：0.877，95% CI 0.822～0.931

## 6. 注意事项

- “验证/OOF Recall≥0.90”不保证独立测试集必然达到 0.90，尤其是 ILPD 小样本任务。
- 当前输出概率仍应称为模型风险分数；校准曲线和 Brier Score 已提供，但尚未把概率表述为临床绝对风险。
- `average_precision` 已与 PR-AUC 名称区分。
- 不应根据测试集结果继续选择参数或阈值。

