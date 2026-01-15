# Transformer训练框架使用指南

## 目录
- [快速开始](#快速开始)
- [数据准备](#数据准备)
- [配置文件](#配置文件)
- [训练模型](#训练模型)
- [评估模型](#评估模型)
- [推理使用](#推理使用)
- [高级功能](#高级功能)
- [常见问题](#常见问题)

## 快速开始

### 1. 安装依赖

```bash
cd training_framework
pip install -r requirements.txt
```

### 2. 准备示例数据

使用提供的示例数据进行快速测试：

```bash
# 创建数据目录
mkdir -p data

# 复制示例数据
cp examples/sample_data.jsonl data/train.jsonl
cp examples/sample_data.jsonl data/val.jsonl
```

### 3. 运行训练

```bash
python scripts/train.py --config configs/default.yaml
```

## 数据准备

### 数据格式

训练数据应为JSON Lines格式（`.jsonl`），每行一个JSON对象：

```json
{"source": "Hello world", "target": "你好世界"}
{"source": "Good morning", "target": "早上好"}
```

### 字段说明

- `source`: 源语言文本
- `target`: 目标语言文本

### 数据集划分

建议按照以下比例划分数据集：

- 训练集：80%
- 验证集：10%
- 测试集：10%

### 示例脚本

创建数据集的Python脚本：

```python
import json
import random

# 读取所有数据
with open('all_data.jsonl', 'r') as f:
    data = [json.loads(line) for line in f]

# 打乱数据
random.shuffle(data)

# 划分数据集
n = len(data)
train_size = int(n * 0.8)
val_size = int(n * 0.1)

train_data = data[:train_size]
val_data = data[train_size:train_size + val_size]
test_data = data[train_size + val_size:]

# 保存
for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
    with open(f'data/{split_name}.jsonl', 'w') as f:
        for item in split_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
```

## 配置文件

### 基本配置结构

配置文件使用YAML格式，包含以下几个部分：

#### 1. 模型配置

```yaml
model:
  d_model: 512              # 模型维度
  nhead: 8                  # 注意力头数
  num_encoder_layers: 6     # 编码器层数
  num_decoder_layers: 6     # 解码器层数
  dim_feedforward: 2048     # 前馈网络维度
  dropout: 0.1              # Dropout率
  max_seq_length: 512       # 最大序列长度
```

#### 2. 训练配置

```yaml
training:
  batch_size: 32            # 批次大小
  num_epochs: 100           # 训练轮数
  learning_rate: 0.0001     # 学习率
  weight_decay: 0.01        # 权重衰减
  mixed_precision: true     # 混合精度训练
  optimizer: "adamw"        # 优化器
  scheduler: "cosine"       # 学习率调度器
```

#### 3. 数据配置

```yaml
data:
  train_data: "data/train.jsonl"
  val_data: "data/val.jsonl"
  max_seq_length: 512
  num_workers: 4
  tokenizer_type: "word"    # 分词方式：word或char
  build_vocab: true         # 是否构建词汇表
  min_freq: 2              # 最小词频
```

### 配置模板

框架提供了多个配置模板：

- `configs/default.yaml`: 默认配置，适合大多数任务
- `configs/translation.yaml`: 机器翻译任务配置

## 训练模型

### 基本训练

```bash
python scripts/train.py --config configs/default.yaml
```

### 自定义参数

可以通过命令行参数覆盖配置文件中的设置：

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --batch_size 64 \
    --learning_rate 0.0005 \
    --num_epochs 50
```

### 从检查点恢复训练

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --resume checkpoints/checkpoint_epoch_10_step_5000.pt
```

### 分布式训练

使用多GPU训练可以显著加速：

```bash
# 使用torchrun启动（推荐）
torchrun --nproc_per_node=4 scripts/train.py \
    --config configs/default.yaml \
    --distributed

# 或使用torch.distributed.launch
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    scripts/train.py \
    --config configs/default.yaml \
    --distributed
```

### 训练监控

#### TensorBoard

训练期间可以使用TensorBoard监控：

```bash
tensorboard --logdir runs/transformer
```

然后在浏览器中打开 `http://localhost:6006`

#### Weights & Biases

在配置文件中启用WandB：

```yaml
logging:
  use_wandb: true
  wandb_project: "my-transformer"
  wandb_entity: "my-team"
```

## 评估模型

### 基本评估

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best_model.pt \
    --data data/test.jsonl
```

### 计算BLEU分数

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best_model.pt \
    --data data/test.jsonl \
    --compute_bleu
```

### 自定义批次大小

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/best_model.pt \
    --batch_size 64
```

## 推理使用

### 单句翻译

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --input "Hello world"
```

### 批量翻译

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --input_file input.txt \
    --output_file output.txt
```

### 交互式模式

不提供`--input`或`--input_file`参数，进入交互模式：

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt
```

### 自定义生成参数

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pt \
    --input "Hello" \
    --max_length 100
```

## 高级功能

### 1. 混合精度训练

混合精度训练可以减少显存使用并加速训练：

```yaml
training:
  mixed_precision: true
```

### 2. 梯度累积

当显存不足时，可以使用梯度累积模拟大批次：

```yaml
training:
  batch_size: 16
  gradient_accumulation_steps: 4  # 等效批次大小: 16 * 4 = 64
```

### 3. 梯度裁剪

防止梯度爆炸：

```yaml
training:
  max_grad_norm: 1.0
```

### 4. 早停

避免过拟合：

```yaml
training:
  early_stopping: true
  early_stopping_patience: 10
  early_stopping_metric: "val_loss"
```

### 5. 学习率调度

多种学习率调度策略：

```yaml
training:
  scheduler: "cosine"    # cosine, linear, constant, plateau, noam
  warmup_steps: 4000
```

### 6. 位置编码

选择位置编码类型：

```yaml
model:
  use_positional_encoding: true
  positional_encoding_type: "sinusoidal"  # sinusoidal或learned
```

### 7. 标签平滑

减少过拟合：

```yaml
training:
  label_smoothing: 0.1
```

## 常见问题

### Q1: 显存不足（OOM）怎么办？

**解决方案：**

1. 减小批次大小：
   ```yaml
   training:
     batch_size: 16  # 从32减小到16
   ```

2. 启用混合精度训练：
   ```yaml
   training:
     mixed_precision: true
   ```

3. 使用梯度累积：
   ```yaml
   training:
     batch_size: 8
     gradient_accumulation_steps: 4
   ```

4. 减小模型大小：
   ```yaml
   model:
     d_model: 256        # 从512减小
     num_encoder_layers: 4  # 从6减小
   ```

### Q2: 训练速度慢怎么办？

**解决方案：**

1. 增加数据加载器的工作线程：
   ```yaml
   data:
     num_workers: 8  # 增加到8
   ```

2. 启用混合精度训练

3. 使用分布式训练（多GPU）

4. 减小验证频率：
   ```yaml
   logging:
     save_interval: 2000  # 增大保存间隔
   ```

### Q3: 如何调整超参数？

**建议的调参顺序：**

1. 首先固定其他参数，调整学习率（最重要）
2. 调整批次大小
3. 调整warmup步数
4. 调整模型大小（d_model, num_layers）
5. 调整dropout率

**学习率建议：**
- 小模型（d_model=256）: 1e-3 ~ 5e-4
- 中模型（d_model=512）: 5e-4 ~ 1e-4
- 大模型（d_model=1024）: 1e-4 ~ 5e-5

### Q4: 如何判断模型是否训练好了？

**观察指标：**

1. 训练损失持续下降
2. 验证损失不再下降（可能过拟合）
3. 训练和验证的准确率差距不大
4. 生成的样本质量好

**建议：**
- 使用早停机制自动停止训练
- 定期在验证集上评估
- 使用TensorBoard观察学习曲线

### Q5: 如何处理中文数据？

框架支持中文和其他语言。对于中文：

1. 使用字符级分词：
   ```yaml
   data:
     tokenizer_type: "char"
   ```

2. 或使用分词工具（如jieba）预处理：
   ```python
   import jieba
   text = "机器学习很有趣"
   tokens = " ".join(jieba.cut(text))  # "机器 学习 很 有趣"
   ```

### Q6: 模型输出质量不好怎么办？

**可能原因和解决方案：**

1. **数据质量差**
   - 清洗数据，去除噪声
   - 增加数据量

2. **模型欠拟合**
   - 增大模型（更多层、更大维度）
   - 训练更多轮数
   - 降低dropout率

3. **模型过拟合**
   - 增加数据
   - 增大dropout率
   - 使用标签平滑
   - 启用早停

4. **学习率不合适**
   - 尝试不同的学习率
   - 使用学习率调度器

## 性能优化技巧

### 1. 数据加载优化

```yaml
data:
  num_workers: 8
  pin_memory: true
  prefetch_factor: 2
```

### 2. 训练效率

- 使用混合精度训练（可节省40-50%显存）
- 使用分布式训练（多GPU线性加速）
- 启用torch.compile（PyTorch 2.0+）：
  ```yaml
  training:
    compile_model: true
  ```

### 3. 模型优化

- 对于短序列任务，减小max_seq_length
- 使用shared embeddings（输入和输出共享）

## 最佳实践

1. **数据预处理**
   - 清洗数据，去除HTML标签、特殊字符
   - 统一大小写（如果需要）
   - 过滤过长或过短的句子

2. **模型选择**
   - 从小模型开始，确保pipeline正常
   - 逐步增大模型验证效果

3. **训练策略**
   - 使用warmup
   - 保存多个检查点
   - 监控训练和验证指标

4. **实验跟踪**
   - 使用WandB或TensorBoard
   - 记录所有超参数
   - 保存配置文件

## 进阶使用

### 自定义模型

继承Transformer类实现自定义模型：

```python
from models.transformer import Transformer

class CustomTransformer(Transformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 添加自定义层

    def forward(self, *args, **kwargs):
        # 自定义前向传播
        pass
```

### 自定义数据集

继承Seq2SeqDataset：

```python
from data.dataset import Seq2SeqDataset

class CustomDataset(Seq2SeqDataset):
    def __getitem__(self, idx):
        # 自定义数据加载逻辑
        pass
```

### 自定义训练逻辑

继承Trainer类：

```python
from training.trainer import Trainer

class CustomTrainer(Trainer):
    def training_step(self, batch, batch_idx):
        # 自定义训练步骤
        pass
```

## 联系与支持

如有问题或建议，欢迎提Issue或Pull Request。

Happy Training! 🚀
