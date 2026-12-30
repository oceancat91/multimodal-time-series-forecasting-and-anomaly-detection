# multimodal-time-series-forecasting-and-anomaly-detection

Event-driven multimodal time series forecasting and anomaly detection through semantic alignment and bidirectional feedback.

**研究问题**　一个平台出现超出预期的变化后，利用事件文本找到相关平台，能否让下一次预测更准，并在给定误报预算下发现更多异常？

## 当前证据

两轮实验都已完成时间回放、第二套评分和干净检出复跑。**在线校正降低了原始模型误差，事件文本的独立增益尚未通过预设判据。**

| 预先指定的比较 | 结果 |
|---|---|
| 001 · 五平台归档量预测 | 完整模型比校准期选出的数值基线误差高 4.41% |
| 001 · UCI 四主题新闻复验 | 误差高 0.19%，95% 区间跨零 |
| 001 · BGL 异常检测 | 同为 7 次误报，完整模型命中 7/107 段，数值基线命中 10/107 段 |
| 002 · 2025 年不重叠时段 | 在线校正相对未校正的同一模型降误差 1.80%，相对选定数值基线降 0.14%，后者 95% 区间为 −0.25% 至 +0.54% |

[研究方法和推导](paper/method.md) · [实验结果章节](paper/results.md) · [自动生成的结果表](paper/tables.md) · [复现步骤](REPRODUCE.md)

## 实验记录

* **001** 检验预测创新量能否沿词汇相似度跨来源传播。见[预注册方案](protocol/001.md)、[评分前修订](protocol/001-addendum.md)、[开发记录](protocol/development.md)、[模型](model.py)和[全量汇总结果](results/001)。
* **002** 统一数值和多模态模型的在线更新方式，只用已揭晓的历史目标估计校正幅度。见[方案](protocol/002.md)、[在线模型](online.py)、[独立最优性校验](audit_online.py)和[全量汇总结果](results/002)。001 已经使用的三个面板在 002 中只作开发分析。新增的 2025 年时段来自同一归档。
* 每个结果目录都有开发期和留出期的分来源、分时距 MAE，数值基线选择、区块置信区间及复跑校验记录。复核文件中的 `gate_verified` 表示第二套实现确认了判据计算。研究假设是否通过由 `test/report.json` 中对应的 `passed` 给出。

## 数据边界

社交数据按发布时间回放帖子和评论的归档计数。历史抓取时间不完整，不能把结果解释成实时预测。仓库不上传原帖、用户标识、特征向量或逐时预测。具备原始归档访问权的研究者可按 SHA-256 校验后重建。公开的 [UCI 432 新闻](NEWS.md)和 [LogHub BGL](BGL.md)可独立下载复现。新闻使用标题和导语，BGL 使用此前小时的日志文本。当前事件表示是词汇重叠代理。各实验均未运行 Chronos、VoT 或 MindTS 的原始实现。
