# v2_final

用途：专家审查后形成的正式实验版本。

主要特征：

- 糖尿病主任务：`2 vs 0+1`，预测确诊糖尿病。
- `0 vs 1+2` 作为糖代谢异常敏感性分析。
- 验证集/OOF 阈值选择：Recall≥0.90 和 Recall≥0.85。
- PyTorch 三隐藏层 MLP、CUDA、Early Stopping 和 Loss 曲线。
- ILPD 采用 5×5 重复分层交叉验证和 Bootstrap 95% CI。
- 保存全局和局部 SHAP、校准曲线及重复画像敏感性结果。

从项目根目录运行：

```powershell
python run_v2_final.py
```

结果默认保存到：

```text
runs/v2_final/results/
```

正式设计和结果细节见本目录中的 `experiment_notes.md`。

