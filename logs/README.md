# logs/ — 训练曲线数据

## 这是什么

`train_metrics.csv` 是 24 轮训练每轮结束时的两个汇总值，供任何人自行复核收敛过程、判断拐点，不需要相信任何人的结论。

## 来源

- 原始文件：服务器 `~/SAM3-I/slurm-277672.out`
- 提取位置：每轮结束时 `trainer.py:1188` 打印的 `Losses and meters: {...}` 那一行
- 字段对应：
  - `train_loss` ← `Losses/train_all_loss`
  - `train_miou_semantic_seg` ← `Losses/train_all_miou_semantic_seg`
- 训练规模：24 epochs，425328 steps（= 24 × 17722），用时 58h57m，`State=COMPLETED`，`ExitCode=0:0`
- 数值保留 4 位小数；原始值见服务器日志

## 注意

- **`train_loss` 不是分项之和。** 报告里 60 多项分项加起来约 3.4，而总 loss 是 28.0，说明有一项未单独打点的大权重项在主导。因此这个总 loss **不适合当收敛指标**，判断收敛请看 `train_miou_semantic_seg`。
- 这两列都是**训练集**指标，不代表泛化。验证集 mIoU 见 `reports/s6_checkpoint_24.json` 的 `S3_forward.loss_items.miou_semantic_seg`（0.576）。
- 最后 8 轮（17→24）loss 只降 1.51、mIoU 只涨 0.015，属于平台期。

## 怎么用

```python
import pandas as pd
df = pd.read_csv("logs/train_metrics.csv")
df.plot(x="epoch", y=["train_loss", "train_miou_semantic_seg"], subplots=True)
```

## 缺什么

完整日志里还有每 10 步的瞬时 loss、分项 loss、时间戳、梯度警告（`Non-adapter param ... is trainable!`）。本文件只保留每轮汇总值，因为完整日志体积大且大部分是重复行。需要更细的粒度时请到服务器取原始 `.out`。
