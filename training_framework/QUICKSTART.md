# 快速开始指南

这是一个5分钟快速开始教程，让你快速体验Transformer训练框架。

## 步骤1: 安装依赖

```bash
cd training_framework
pip install -r requirements.txt
```

## 步骤2: 准备数据

```bash
# 创建数据目录
mkdir -p data

# 使用示例数据
cp examples/sample_data.jsonl data/train.jsonl
cp examples/sample_data.jsonl data/val.jsonl
```

## 步骤3: 训练模型

```bash
python scripts/train.py --config configs/default.yaml --num_epochs 10
```

训练会自动：
- 构建词汇表
- 创建数据加载器
- 初始化模型
- 开始训练并保存检查点

## 步骤4: 监控训练

在另一个终端打开TensorBoard：

```bash
tensorboard --logdir runs/transformer
```

然后访问: http://localhost:6006

## 步骤5: 评估模型

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best_model.pt \
    --data data/val.jsonl
```

## 步骤6: 推理测试

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --input "Hello world"
```

## 使用真实数据

准备你的数据为JSONL格式：

```json
{"source": "Hello", "target": "你好"}
{"source": "Thanks", "target": "谢谢"}
```

然后修改配置文件中的数据路径：

```yaml
data:
  train_data: "path/to/your/train.jsonl"
  val_data: "path/to/your/val.jsonl"
```

## 调整配置

编辑 `configs/default.yaml` 来调整：

- `model.d_model`: 模型维度（256, 512, 1024）
- `training.batch_size`: 批次大小
- `training.learning_rate`: 学习率
- `training.num_epochs`: 训练轮数

## 多GPU训练

```bash
torchrun --nproc_per_node=4 scripts/train.py \
    --config configs/default.yaml \
    --distributed
```

## 常见问题

### 显存不足？

在配置中减小批次大小和模型维度：

```yaml
model:
  d_model: 256
training:
  batch_size: 16
  mixed_precision: true
```

### 需要更详细的文档？

查看完整文档：
- `README.md` - 框架概述
- `USAGE_GUIDE.md` - 详细使用指南

## 下一步

- 阅读完整的 [使用指南](USAGE_GUIDE.md)
- 探索不同的配置选项
- 尝试不同的学习率和模型大小
- 使用你自己的数据集

祝训练愉快！🚀
