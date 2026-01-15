# Transformer训练框架

一个完整的端到端Transformer模型训练框架，支持多种任务和灵活配置。

## 架构设计

### 目录结构
```
training_framework/
├── configs/                    # 配置文件目录
│   ├── default.yaml           # 默认配置
│   ├── ocr_training.yaml      # OCR任务配置示例
│   └── translation.yaml       # 翻译任务配置示例
├── models/                     # 模型定义
│   ├── __init__.py
│   ├── transformer.py         # Transformer模型架构
│   ├── encoder.py             # 编码器模块
│   ├── decoder.py             # 解码器模块
│   └── attention.py           # 注意力机制
├── data/                       # 数据处理
│   ├── __init__.py
│   ├── dataset.py             # 数据集类
│   ├── tokenizer.py           # 分词器
│   └── dataloader.py          # 数据加载器
├── training/                   # 训练相关
│   ├── __init__.py
│   ├── trainer.py             # 训练器主类
│   ├── optimizer.py           # 优化器配置
│   ├── scheduler.py           # 学习率调度器
│   └── checkpoint.py          # 检查点管理
├── utils/                      # 工具函数
│   ├── __init__.py
│   ├── config.py              # 配置管理
│   ├── logger.py              # 日志记录
│   ├── metrics.py             # 评估指标
│   └── distributed.py         # 分布式训练工具
├── scripts/                    # 执行脚本
│   ├── train.py               # 训练脚本
│   ├── evaluate.py            # 评估脚本
│   └── inference.py           # 推理脚本
└── README.md                   # 本文件
```

## 核心特性

### 1. 模型架构
- 标准Transformer编码器-解码器架构
- 多头注意力机制
- 位置编码（正弦/可学习）
- Layer Normalization和残差连接
- 支持自定义模型配置

### 2. 训练功能
- 混合精度训练（AMP）
- 梯度累积
- 梯度裁剪
- Early Stopping
- 学习率warmup
- 多种优化器（Adam、AdamW、SGD等）
- 多种学习率调度策略

### 3. 分布式训练
- 支持PyTorch DistributedDataParallel (DDP)
- 多GPU训练
- 梯度同步
- 分布式数据加载

### 4. 检查点管理
- 自动保存最佳模型
- 定期保存检查点
- 支持从检查点恢复训练
- 保存优化器状态和训练进度

### 5. 日志和可视化
- TensorBoard集成
- Weights & Biases (WandB)支持
- 实时训练指标监控
- 学习曲线可视化

### 6. 数据处理
- 灵活的数据集接口
- 支持多种数据格式
- 数据增强
- 动态批处理
- 词汇表管理

## 快速开始

### 安装依赖
```bash
cd training_framework
pip install -r requirements.txt
```

### 准备数据
```python
# 数据格式示例（JSON Lines）
{"source": "Hello world", "target": "你好世界"}
{"source": "Machine learning", "target": "机器学习"}
```

### 配置训练
编辑 `configs/default.yaml`:
```yaml
model:
  d_model: 512
  nhead: 8
  num_encoder_layers: 6
  num_decoder_layers: 6

training:
  batch_size: 32
  learning_rate: 0.0001
  num_epochs: 100
  device: cuda
```

### 开始训练
```bash
# 单GPU训练
python scripts/train.py --config configs/default.yaml

# 多GPU训练
torchrun --nproc_per_node=4 scripts/train.py --config configs/default.yaml --distributed
```

### 评估模型
```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best_model.pt
```

### 推理
```bash
python scripts/inference.py --checkpoint checkpoints/best_model.pt --input "Hello world"
```

## 配置说明

### 模型配置
- `d_model`: 模型维度
- `nhead`: 注意力头数
- `num_encoder_layers`: 编码器层数
- `num_decoder_layers`: 解码器层数
- `dim_feedforward`: 前馈网络维度
- `dropout`: Dropout率
- `activation`: 激活函数（relu/gelu）

### 训练配置
- `batch_size`: 批次大小
- `gradient_accumulation_steps`: 梯度累积步数
- `learning_rate`: 学习率
- `weight_decay`: 权重衰减
- `warmup_steps`: 学习率warmup步数
- `max_grad_norm`: 梯度裁剪阈值
- `mixed_precision`: 是否使用混合精度

### 数据配置
- `train_data`: 训练数据路径
- `val_data`: 验证数据路径
- `max_seq_length`: 最大序列长度
- `num_workers`: 数据加载线程数

## 扩展和自定义

### 自定义模型
继承 `BaseTransformer` 类并实现自己的forward方法。

### 自定义数据集
继承 `BaseDataset` 类并实现 `__getitem__` 和 `__len__` 方法。

### 自定义训练逻辑
继承 `Trainer` 类并重写 `training_step` 或 `validation_step` 方法。

## 最佳实践

1. **数据准备**: 确保数据质量，进行适当的预处理
2. **超参数调优**: 使用验证集选择最佳超参数
3. **监控训练**: 定期检查TensorBoard，观察loss曲线
4. **正则化**: 使用dropout和weight decay防止过拟合
5. **学习率**: 从小的学习率开始，使用warmup
6. **检查点**: 保存多个检查点以便回退

## 性能优化

- 使用混合精度训练减少显存占用
- 使用梯度累积模拟大批次
- 使用分布式训练加速
- 优化数据加载（增加num_workers）
- 使用Flash Attention加速注意力计算

## 故障排除

### OOM（显存不足）
- 减小batch_size
- 启用混合精度训练
- 使用梯度累积
- 减小模型大小

### 训练不收敛
- 检查学习率（可能太大或太小）
- 增加warmup步数
- 检查数据质量
- 调整模型架构

### 速度慢
- 增加num_workers
- 使用分布式训练
- 启用混合精度
- 检查数据预处理是否有瓶颈

## 许可证

MIT License
