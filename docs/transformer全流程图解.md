# Transformer 全流程图解

先给一个总览：

> Transformer 的核心就是：
> **把每个词转换成向量，然后让每个词根据注意力机制动态读取其他词的信息，经过多层变换后预测下一个词。**

原始 Transformer 是一个 **Encoder-Decoder** 架构，最初用于机器翻译。

---

## 1. 整体架构

```mermaid
flowchart LR
    A[源文本<br/>I love AI] --> B[分词 Tokenize]
    B --> C[Token ID]
    C --> D[词向量 Embedding]
    D --> E[加入位置编码<br/>Positional Encoding]

    E --> F[Encoder Layer 1]
    F --> G[Encoder Layer 2]
    G --> H[...] 
    H --> I[Encoder Layer N]
    I --> J[Encoder 输出<br/>Memory]

    K[目标文本<br/>我 爱 AI] --> L[右移一位<br/>Decoder Input]
    L --> M[目标词向量 + 位置编码]
    M --> N[Decoder Layer 1]
    N --> O[Decoder Layer 2]
    O --> P[...] 
    P --> Q[Decoder Layer N]

    J --> Q

    Q --> R[Linear 全连接层]
    R --> S[Softmax]
    S --> T[预测下一个词]
```

以翻译为例：

```text
输入：I love AI

输出目标：
<开始> 我 爱 人工智能 <结束>
```

训练时，模型实际上会看到：

```text
Decoder 输入：<开始> 我 爱 人工智能
正确答案：   我      爱 人工智能 <结束>
```

也就是说，每个位置都在预测“下一个词”。

---

## 2. Transformer 的数据流

假设输入句子是：

```text
我 喜欢 学习 Transformer
```

经过分词后：

```text
[我, 喜欢, 学习, Transformer]
```

每个词会被映射成一个向量：

```text
我          -> [0.2, -0.5, ...]
喜欢        -> [0.7,  0.1, ...]
学习        -> [-0.3, 0.8, ...]
Transformer -> [0.4,  0.2, ...]
```

这些词向量本身不知道顺序，因此要加入位置编码：

```text
词向量 + 位置向量 = Transformer 的输入
```

```mermaid
flowchart LR
    A[Token ID] --> B[Embedding]
    C[位置 0] --> D[位置编码]
    B --> E[向量相加]
    D --> E

    E --> F[位置 1 的词向量]
    E --> G[位置 2 的词向量]
    E --> H[位置 3 的词向量]
```

输入矩阵可以表示为：

\[
X \in \mathbb{R}^{L \times d_{model}}
\]

其中：

- \(L\)：序列长度，例如 4
- \(d_{model}\)：模型隐藏维度，例如 512、768、4096
- \(X\)：所有 token 的向量组成的矩阵

---

## 3. Encoder 的内部结构

一个 Encoder Layer 通常包含两个主要模块：

1. Multi-Head Self-Attention
2. Feed Forward Network

并且每个模块外面都有：

- 残差连接 Residual Connection
- Layer Normalization

```mermaid
flowchart TD
    A[输入 X] --> B[Multi-Head<br/>Self-Attention]
    A --> C[残差连接]
    B --> D[相加]
    C --> D
    D --> E[LayerNorm]

    E --> F[Feed Forward Network]
    E --> G[残差连接]
    F --> H[相加]
    G --> H
    H --> I[LayerNorm]
    I --> J[输出]
```

数学形式：

\[
H_1 = \text{LayerNorm}(X + \text{SelfAttention}(X))
\]

\[
H_2 = \text{LayerNorm}(H_1 + \text{FFN}(H_1))
\]

实际现代模型中也常见 Pre-LN 结构：

\[
H_1 = X + \text{SelfAttention}(\text{LayerNorm}(X))
\]

两者主要区别是 LayerNorm 的位置不同。

---

## 4. Self-Attention 到底在做什么？

Self-Attention 的核心问题是：

> 当前这个词，在理解自己时，应该关注句子中的哪些其他词？

例如：

```text
小明 把 苹果 放进 冰箱，因为 它 很冷。
```

“它”可能需要关注：

```text
冰箱
```

而不是：

```text
苹果
```

注意力机制会计算每个词与其他词之间的相关程度。

```mermaid
flowchart TD
    A[输入词向量 X] --> B[线性变换]
    B --> C[Query Q]
    B --> D[Key K]
    B --> E[Value V]

    C --> F[Q 与 K 做点积]
    D --> F
    F --> G["除以 sqrt(d_k)"]
    G --> H[Softmax 得到注意力权重]
    H --> I[与 V 加权求和]
    E --> I
    I --> J[得到新的词表示]
```

### 4.1 Q、K、V 分别是什么？

可以把注意力理解成一个信息检索过程：

| 向量 | 作用 | 类比 |
|---|---|---|
| Query | 我正在寻找什么信息 | 搜索关键词 |
| Key | 我能提供什么信息 | 文档索引 |
| Value | 真正被读取的内容 | 文档正文 |

对于输入矩阵 \(X\)：

\[
Q = XW_Q
\]

\[
K = XW_K
\]

\[
V = XW_V
\]

其中：

- \(W_Q\)：Query 的可学习矩阵
- \(W_K\)：Key 的可学习矩阵
- \(W_V\)：Value 的可学习矩阵

### 4.2 注意力权重如何计算？

首先计算 Query 和 Key 的相似度：

\[
QK^T
\]

然后除以 \(\sqrt{d_k}\)：

\[
\frac{QK^T}{\sqrt{d_k}}
\]

再经过 Softmax：

\[
A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)
\]

最后对 Value 加权求和：

\[
\text{Attention}(Q,K,V)
=
\text{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

完整流程：

```text
Q、K、V
  │
  ├─ Q × Kᵀ
  │
  ├─ 除以 √dₖ
  │
  ├─ Softmax
  │
  └─ 乘以 V
       │
       ▼
   注意力输出
```

### 4.3 一个直观例子

句子：

```text
小明 喜欢 吃 苹果
```

计算“吃”的表示时，它可能得到如下注意力权重：

```text
小明    喜欢    吃    苹果
 0.10   0.25   0.15   0.50
```

说明“吃”这个词最关注“苹果”。

经过加权后：

```text
新的“吃”向量
≈ 0.10 × 小明向量
+ 0.25 × 喜欢向量
+ 0.15 × 吃向量
+ 0.50 × 苹果向量
```

所以，Transformer 中每个词都会不断吸收上下文信息。

---

## 5. 为什么要 Multi-Head Attention？

单个注意力头只能学习一种关系。

多个注意力头可以分别学习：

- 主语和谓语关系
- 指代关系
- 近距离词语关系
- 长距离依赖关系
- 语法关系
- 语义关系

```mermaid
flowchart LR
    A[输入 X] --> B[Head 1]
    A --> C[Head 2]
    A --> D[Head 3]
    A --> E[...]
    A --> F[Head h]

    B --> G[Concat 拼接]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H[线性变换 W_O]
    H --> I[多头注意力输出]
```

每个 Head 都有自己的一组参数：

\[
Q_i = XW^i_Q
\]

\[
K_i = XW^i_K
\]

\[
V_i = XW^i_V
\]

每个头分别计算注意力：

\[
head_i =
\text{Attention}(Q_i,K_i,V_i)
\]

然后拼接：

\[
\text{MultiHead}(X)
=
\text{Concat}(head_1,\dots,head_h)W_O
\]

例如：

```text
d_model = 512
head 数 = 8

每个 head 的维度：
d_k = 512 / 8 = 64
```

每个头只在 64 维空间中工作，但 8 个头合起来仍然得到 512 维信息。

---

## 6. 为什么需要缩放因子 \(\sqrt{d_k}\)？

如果直接计算：

\[
QK^T
\]

当 \(d_k\) 很大时，点积结果可能数值很大。

进入 Softmax 后，容易出现：

```text
[非常大, 非常小, 非常小, ...]
```

Softmax 变得过于尖锐，梯度接近 0，训练不稳定。

所以使用：

\[
\frac{QK^T}{\sqrt{d_k}}
\]

把数值控制在更合适的范围。

---

## 7. 位置编码：Transformer 如何知道顺序？

Self-Attention 本身没有顺序概念。

对于它来说：

```text
我 喜欢 你
```

和：

```text
你 喜欢 我
```

如果只看词向量集合，可能很相似。

因此必须注入位置信息。

### 7.1 原始 Transformer 的正弦位置编码

原始论文使用：

\[
PE(pos,2i)
=
\sin\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
\]

\[
PE(pos,2i+1)
=
\cos\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
\]

最终：

\[
X = Embedding(token) + PE(position)
\]

```mermaid
flowchart LR
    A[Token Embedding] --> C[逐元素相加]
    B[Position Encoding] --> C
    C --> D[带有词义和位置信息的向量]
```

### 7.2 现代模型中的位置编码

现代 Transformer 常见：

- Learned Positional Embedding
- RoPE：旋转位置编码
- ALiBi
- 相对位置编码

例如很多 Decoder-only 大模型使用 RoPE。

核心思想仍然是：

> 让模型能够区分“第几个词”，并理解词语之间的相对距离。

---

## 8. Feed Forward Network 做什么？

注意力模块负责：

> 不同 token 之间的信息交流。

Feed Forward Network 负责：

> 对每个 token 自己的表示进行更深层的非线性变换。

最经典的形式：

\[
\text{FFN}(x)
=
\text{GELU}(xW_1+b_1)W_2+b_2
\]

原始论文中常用 ReLU：

\[
\text{FFN}(x)
=
\max(0,xW_1+b_1)W_2+b_2
\]

典型维度：

```text
输入维度：  512
中间维度： 2048
输出维度：  512
```

```mermaid
flowchart LR
    A[一个 token 的向量<br/>d_model] --> B[Linear]
    B --> C[扩展到更高维<br/>d_ff]
    C --> D[GELU / ReLU]
    D --> E[Linear]
    E --> F[还原到 d_model]
```

注意：

- Self-Attention 在 token 之间通信
- FFN 通常对每个 token 独立处理

可以把 Transformer Layer 理解为：

```text
先让词语互相交流
再让每个词独立思考
```

---

## 9. 残差连接为什么重要？

如果网络层数很深，直接把信息一层层传递，可能出现：

- 梯度消失
- 梯度爆炸
- 原始信息丢失
- 深层网络难以训练

残差连接让输入可以直接绕过某个模块：

\[
输出 = x + F(x)
\]

```mermaid
flowchart LR
    A[输入 x] --> B["变换层 F(x)"]
    A --> C[跳跃连接]
    B --> D[相加]
    C --> D
    D --> E["输出 x + F(x)"]
```

这样，如果某一层暂时没有学到有用变化，也至少可以保留原始信息。

---

## 10. LayerNorm 做什么？

LayerNorm 会对每个 token 的隐藏维度进行归一化，使数值分布更加稳定。

简化表示：

\[
\text{LayerNorm}(x)
=
\gamma
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
\]

其中：

- \(\mu\)：均值
- \(\sigma^2\)：方差
- \(\gamma,\beta\)：可学习参数
- \(\epsilon\)：防止除零的小数

它的作用是让每一层接收到更加稳定的输入。

---

## 11. Decoder 的结构

原始 Transformer 的 Decoder 比 Encoder 多一个模块：

1. Masked Self-Attention
2. Cross-Attention
3. Feed Forward Network

```mermaid
flowchart TD
    A[Decoder 输入] --> B[Masked Self-Attention]
    B --> C[Add & LayerNorm]

    C --> D[Cross-Attention]
    E[Encoder 输出] --> D
    D --> F[Add & LayerNorm]

    F --> G[Feed Forward Network]
    G --> H[Add & LayerNorm]
    H --> I[Decoder 输出]
```

### 11.1 Masked Self-Attention

Decoder 生成文本时，不能偷看未来答案。

例如生成：

```text
我 爱 人工智能
```

当模型生成“爱”时，只能看到：

```text
<开始> 我
```

不能看到：

```text
人工智能
```

因此使用上三角遮罩：

```text
位置       1    2    3    4
位置 1    可见  不可见 不可见 不可见
位置 2    可见  可见   不可见 不可见
位置 3    可见  可见   可见   不可见
位置 4    可见  可见   可见   可见
```

通常使用一个因果 Mask：

\[
M_{ij}
=
\begin{cases}
0, & j \le i \\
-\infty, & j > i
\end{cases}
\]

然后：

\[
Attention(Q,K,V)
=
\text{softmax}
\left(
\frac{QK^T+M}{\sqrt{d_k}}
\right)V
\]

因为：

\[
e^{-\infty} \approx 0
\]

所以未来 token 的注意力权重就会变成 0。

### 11.2 Cross-Attention

Cross-Attention 用于让 Decoder 读取 Encoder 的输出。

这里：

- Query 来自 Decoder
- Key、Value 来自 Encoder

\[
Q = H_{decoder}W_Q
\]

\[
K = H_{encoder}W_K
\]

\[
V = H_{encoder}W_V
\]

```mermaid
flowchart LR
    A[Decoder 当前状态] --> B[生成 Query Q]
    C[Encoder 输出] --> D[生成 Key K]
    C --> E[生成 Value V]

    B --> F[Q 与 K 匹配]
    D --> F
    F --> G[注意力权重]
    G --> H[读取 Encoder 信息]
    E --> H
    H --> I[Decoder 更新状态]
```

在翻译任务中，Decoder 生成中文词时，会通过 Cross-Attention 关注对应的英文词。

例如：

```text
英文：I love AI
中文：我 爱 人工智能
```

生成“人工智能”时，Decoder 可能主要关注：

```text
AI
```

---

## 12. 训练过程

Transformer 通常使用 Teacher Forcing 训练。

假设目标句子是：

```text
我 爱 人工智能
```

训练数据会被错开：

```text
Decoder 输入：<开始> 我   爱       人工智能
正确标签：    我      爱   人工智能 <结束>
```

```mermaid
flowchart LR
    A[Encoder 输入] --> B[Encoder]
    B --> C[Encoder 表示]

    D[目标序列右移] --> E[Masked Decoder]
    C --> E

    E --> F[每个位置的隐藏向量]
    F --> G[Linear 投影到词表]
    G --> H[Softmax 概率]
    H --> I[与真实标签计算交叉熵损失]
```

假设词表大小是 \(V\)，Decoder 输出：

\[
Z \in \mathbb{R}^{L \times V}
\]

每个位置都有一个词表概率分布：

```text
位置 1：我 0.70，爱 0.02，人工智能 0.01，...
位置 2：我 0.03，爱 0.80，人工智能 0.04，...
位置 3：我 0.01，爱 0.02，人工智能 0.75，...
```

损失通常是交叉熵：

\[
\mathcal{L}
=
-\sum_{t=1}^{L}
\log P(y_t \mid y_{<t},x)
\]

训练时的一个重要特点：

> 虽然生成逻辑是从左到右，但因为真实的前缀已经提供给模型，所以所有位置可以并行计算。

这使 Transformer 比传统 RNN 更容易并行训练。

---

## 13. 推理过程：如何生成文本？

推理时没有真实答案，因此模型只能一个词一个词地生成。

```mermaid
flowchart TD
    A[输入提示词] --> B[计算隐藏状态]
    B --> C[预测下一个 token]
    C --> D[把 token 接回输入]
    D --> E{是否遇到结束符?}
    E -- 否 --> B
    E -- 是 --> F[输出完整结果]
```

例如：

```text
输入：今天天气
第 1 次预测：很好
第 2 次预测：，
第 3 次预测：适合
第 4 次预测：出去
第 5 次预测：散步
第 6 次预测：<结束>
```

数学上：

\[
P(y_1,y_2,\dots,y_T|x)
=
\prod_{t=1}^{T}
P(y_t|y_1,\dots,y_{t-1},x)
\]

也就是把完整序列的概率分解成每一步的条件概率。

---

## 14. 生成下一个词时，如何选择？

模型会输出整个词表的概率：

```text
今天天气 ->

很好：0.42
不错：0.25
晴朗：0.12
适合：0.08
...
```

常见策略包括：

### Greedy Decoding

每次选择概率最大的词。

```text
优点：简单
缺点：容易过早选择局部最优
```

### Sampling

按照概率随机采样。

```text
优点：结果更多样
缺点：可能生成不稳定内容
```

### Temperature

调整概率分布的尖锐程度：

\[
P_i
=
\text{softmax}
\left(
\frac{z_i}{T}
\right)
\]

- \(T < 1\)：更确定
- \(T > 1\)：更多样

### Top-k

只在概率最高的 k 个词中采样。

### Top-p

只在累计概率达到 p 的候选集合中采样。

---

## 15. KV Cache：为什么大模型推理可以加速？

生成第 \(t\) 个 token 时，历史 token 的 Key 和 Value 通常不需要重新计算。

因此可以缓存：

```text
历史 token 的 K
历史 token 的 V
```

下一步只计算新 token 的 Query、Key、Value，然后复用旧的 K、V。

```mermaid
flowchart LR
    A[历史 token] --> B[缓存 K、V]
    C[新 token] --> D[计算 Q、K、V]

    B --> E[拼接历史 K、V]
    D --> E
    E --> F[Attention]
    F --> G[预测下一个 token]
```

没有 KV Cache：

```text
每一步重复计算整个上下文
```

有 KV Cache：

```text
历史 K、V 复用，只处理新增 token
```

代价是需要更多显存来保存缓存。

---

## 16. Encoder-only、Decoder-only、Encoder-Decoder

现代模型不一定都使用完整的 Encoder-Decoder。

### Encoder-only

代表：BERT

```mermaid
flowchart LR
    A[输入文本] --> B[双向 Self-Attention]
    B --> C[上下文表示]
    C --> D[分类 / 抽取 / 匹配]
```

特点：

- 可以同时看左边和右边
- 擅长理解任务
- 不适合直接自回归生成长文本

应用：

- 文本分类
- 情感分析
- 命名实体识别
- 语义检索

### Decoder-only

代表：GPT、Llama、Qwen 等

```mermaid
flowchart LR
    A[输入前缀] --> B[因果 Masked Self-Attention]
    B --> C[预测下一个 token]
    C --> D[循环生成]
```

特点：

- 只能看当前 token 左侧的内容
- 天然适合自回归生成
- 训练和推理机制简单统一

应用：

- 对话
- 写作
- 代码生成
- 长文本续写

### Encoder-Decoder

代表：原始 Transformer、T5、部分翻译模型

```mermaid
flowchart LR
    A[输入序列] --> B[Encoder]
    B --> C[语义表示]
    C --> D[Decoder]
    E[目标序列] --> D
    D --> F[生成输出序列]
```

特点：

- Encoder 负责理解输入
- Decoder 负责生成输出
- 适合输入和输出不同的转换任务

应用：

- 翻译
- 摘要
- 改写
- 问答转换

---

## 17. 一层 Transformer 到底做了什么？

可以用下面这句话理解：

```text
输入 token 表示
    ↓
通过 Self-Attention 与其他 token 交换信息
    ↓
通过残差连接保留原始信息
    ↓
通过 LayerNorm 稳定数值
    ↓
通过 FFN 做非线性变换
    ↓
再次残差连接和归一化
    ↓
输出更丰富的上下文表示
```

用伪代码表示：

```python
def transformer_layer(x):
    # token 之间交流
    x = x + self_attention(layer_norm(x))

    # 每个 token 独立进行非线性变换
    x = x + feed_forward(layer_norm(x))

    return x
```

重复很多层之后：

```text
浅层：词法和局部关系
中层：句法和语义关系
深层：上下文、任务和抽象概念
```

这不是严格固定的分工，但可以作为直观理解。

---

## 18. 一个完整的 Decoder-only 大模型流程

以 GPT 类模型为例：

```mermaid
flowchart TD
    A[用户输入文本] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Token Embedding]
    D --> E[位置编码 RoPE 等]

    E --> F[Transformer Block 1]
    F --> G[Transformer Block 2]
    G --> H[...]
    H --> I[Transformer Block N]

    I --> J[Final LayerNorm]
    J --> K[Linear LM Head]
    K --> L[Logits]
    L --> M[Softmax]
    M --> N[选择下一个 token]

    N --> O{是否继续生成?}
    O -- 是 --> P[加入上下文]
    P --> F
    O -- 否 --> Q[返回文本]
```

每个 Decoder Block 内部：

```mermaid
flowchart TD
    A[输入隐藏状态] --> B[LayerNorm]
    B --> C[Causal Self-Attention]
    C --> D[残差相加]

    D --> E[LayerNorm]
    E --> F[MLP / FFN]
    F --> G[残差相加]

    G --> H[输出隐藏状态]
```

---

## 19. Transformer 的核心优势与代价

### 优势

#### 1. 能建模长距离关系

RNN 需要一步一步传递信息，而 Self-Attention 可以直接连接任意两个 token。

```text
第 1 个词  <---------------->  第 100 个词
```

#### 2. 训练可以高度并行

同一个序列中的多个位置可以同时计算。

#### 3. 多头注意力能学习多种关系

不同 Head 可以关注不同类型的模式。

#### 4. 扩展性强

增加：

- 层数
- 隐藏维度
- 注意力头数
- 训练数据
- 参数量

通常可以提升模型能力。

### 代价

标准 Self-Attention 的计算复杂度大约是：

\[
O(L^2d)
\]

其中 \(L\) 是序列长度。

因为要计算：

\[
QK^T
\]

它的形状是：

\[
L \times L
\]

所以序列越长，注意力矩阵增长越快。

---

## 20. 最后用一张图总结

```mermaid
flowchart TD
    A[文本] --> B[Tokenizer]
    B --> C[Token Embedding]
    C --> D[位置编码]

    D --> E[Q K V 投影]
    E --> F[计算 QKᵀ]
    F --> G[缩放]
    G --> H[因果 Mask 或 Padding Mask]
    H --> I[Softmax]
    I --> J[加权求和 V]

    J --> K[多头拼接]
    K --> L[输出投影]
    L --> M[残差连接 + LayerNorm]

    M --> N[FFN / MLP]
    N --> O[残差连接 + LayerNorm]

    O --> P[重复 N 层]
    P --> Q[Linear 输出词表 Logits]
    Q --> R[Softmax 概率]
    R --> S[选择下一个 token]
    S --> T[循环生成文本]
```

## 最核心的记忆方式

```text
Embedding：
    把词变成向量

Position：
    告诉模型词的顺序

Self-Attention：
    让词与词之间交流

Multi-Head：
    同时学习多种关系

FFN：
    对每个词做非线性加工

Residual：
    保留原始信息，帮助训练深层网络

LayerNorm：
    稳定每层的数值分布

Causal Mask：
    防止生成时偷看未来

Linear + Softmax：
    把隐藏状态转换为下一个词的概率
```

一句话概括：

> Transformer 是一个由大量“信息交流层”和“非线性加工层”堆叠起来的神经网络；它通过注意力动态决定每个词应该从上下文中读取什么信息，最后把上下文表示转换成下一个 token 的概率。
