# v3_methodology

定位：不增加新算法，重点修正评估、校准、阈值和统计推断。

核心改进：

- 糖尿病使用 5 折 OOF 概率选择 Recall≥0.90 阈值。
- 比较 raw、Sigmoid/Platt 和 Isotonic，并用交叉拟合结果选择校准方法。
- XGBoost 每折使用 Early Stopping，保存 Logloss、AUC、AUC-PR 和最佳轮数。
- PyTorch MLP 生成 5 折 OOF 概率；同时保存 AP 最佳和验证 Loss 最佳权重。
- XGBoost 与 MLP 使用相同测试病例进行 paired bootstrap。
- 增加 `0 vs 2` 清晰病例敏感性任务。
- ILPD 使用外层 5折×5次、内层3折的嵌套 CV。
- 保存阈值分折结果和 Bootstrap 区间。
- 增加亚组描述及每 1000 人筛查收益表。
- 保存环境版本、GPU、数据 SHA-256 和运行元数据。

正式运行：

```powershell
cd "D:\ml&dl"
python run_v3_methodology.py
```

输出：

```text
runs/v3_methodology/results/
```

现有固定测试集仅作为补充确认，不再表述为完全独立、无偏的外部验证。

