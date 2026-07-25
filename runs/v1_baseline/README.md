# v1_baseline

用途：保存最初跑通的基线实验，便于与正式版进行可复核对比。

主要特征：

- 糖尿病标签：`0 vs 1+2`，实际含义是“无糖尿病 vs 糖代谢异常”。
- 糖尿病模型：LR、RF、XGBoost、sklearn MLP。
- ILPD：单次分层 5 折 GridSearchCV。
- 结果属于历史基线，不作为最终主结论。

从项目根目录运行：

```powershell
python run_v1_baseline.py
```

结果默认保存到：

```text
runs/v1_baseline/results/
```

注意：归档结果中的旧 ILPD joblib 是重构前生成的，可能引用旧的
`__main__.ILPDPreprocessor`。重新运行 v1 入口后生成的新模型不存在该问题。

