# AI 大模型全生命周期技术名词全解（通俗对照版）

> 本文基于 [AI大模型全生命周期知识图谱_2026-11-19.md](../AI大模型全生命周期知识图谱_2026-11-19.md) 整理，覆盖 **13 个分支（00–12）、132 个主题组** 中的核心技术名词。
> 写作原则：**先说人话（通俗类比），再讲本质（核心原理），最后给对比与工程落脚点**。

---

## 00 Transformer 原理

> 一句话总览：Transformer 抛弃了“一个词接一个词排队算”的 RNN，靠 **Self-Attention（自注意力）** 让句子里任意两个词一步直连、全序列并行计算。

### 核心原理与 Self-Attention 细节

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **序列并行计算与 GPU 友好** | 训练时把整句话拼成一个大矩阵一次性算完，而不是像 RNN 那样等第 1 个词算完才能算第 2 个词 | 完美契合 GPU Tensor Core 的海量矩阵乘加，是大模型能堆到万亿参数的根因 |
| **任意两词距离为 1（长程依赖）** | 第 1 个词和第 1000 个词可以直接算内积交互，信息无需像 RNN 那样一步步传递衰减 | 代价是原生计算复杂度为 `O(T²)` |
| **Query / Key / Value (Q/K/V)** | 类比图书馆查资料：**Q** 是“我要找什么”，**K** 是“每本书的检索标签”，**V** 是“书里的实际内容” | 同一输入向量乘以 3 个不同权重矩阵 `W_Q, W_K, W_V` 分裂得到 |
| **缩放因子 `1/√d_k`** | 把 `Q·Kᵀ` 点积结果除以 `√d_k`，把方差拉回 1 | 不除以 `√d_k` 时点积数值过大，进入 Softmax 后概率极化（非 0 即 1），导致**梯度消失** |
| **Multi-Head 多头注意力** | 把高维向量拆成 `h` 个小头并行算注意力，比如 1 号头看主谓、2 号头看指代、3 号头看时态 | 最后把 `h` 个头的输出拼接再过 `W_O` 投影回 `d_model` |
| **Causal Mask（因果掩码）** | 在注意力分数矩阵右上角填 `-∞`，经 Softmax 后权重变 0，**严禁当前词偷看未来的词** | Decoder-only 模型（GPT/LLaMA）的核心约束 |
| **Padding Mask（填充掩码）** | 批处理中短句子末尾补的 `<PAD>` 占位符填 `-∞`，不让模型关注无意义空位 | Sequence Packing 技术通过紧凑拼接减少 Padding 浪费 |

### 矩阵 Shape 全链路与编码解码对比

| 阶段 / 名词 | 矩阵维度变化 / 核心机制 | 关键说明 |
| --- | --- | --- |
| **输入 → Embedding** | `[B, T]` → `[B, T, d]` | `B` 为批大小，`T` 为序列长度，`d` 为隐藏维度 |
| **拆多头 Reshape + Transpose** | `[B, T, d]` → `[B, h, T, d_k]` | 其中 `d = h × d_k`，把头数 `h` 提前方便并行矩阵乘 |
| **注意力分数矩阵 `Q·Kᵀ`** | `[B, h, T, d_k] × [B, h, d_k, T]` → `[B, h, T, T]` | 序列越长，这个 `T×T` 矩阵显存消耗呈平方爆炸（FlashAttention 解决的就是它） |
| **加权 V 与合并多头** | `[B, h, T, T] × [B, h, T, d_k]` → `[B, T, d]` | 聚合上下文后的新向量 |
| **FFN 升维与降维** | `[B, T, d]` → `[B, T, d_ff]` → `[B, T, d]` | Attention 负责“词间交流”，FFN 负责“单向知识加工” |
| **LM Head 词表投影** | `[B, T, d]` → `[B, T, V]` | 映射到词表大小 `V`，经 Softmax 输出每个词的概率 |
| **Encoder vs Decoder** | **Encoder** 双向可见、产出语义记忆 `Memory`；**Decoder** 单向因果、逐字生成 | 现代 LLM 去掉了 Encoder 和 Cross-Attention，统一为 **Decoder-only** |
| **Teacher Forcing（右移一位）** | 训练时把标准答案右移一位一次性并行喂给 Decoder 算所有位置 Loss | 推理时没有标准答案，只能自回归逐字循环直到 `<EOS>` |
| **Cross-Attention** | `Q` 来自 Decoder，`K/V` 来自 Encoder，产出 `[B, h, T_tgt, T_src]` | 机器翻译、多模态视觉注入中负责“跨模态/跨语言对齐” |
| **Pre-Norm vs Post-Norm** | **Pre-Norm** 先归一化再进子层（现代标配）；**Post-Norm** 残差相加后再归一化 | Pre-Norm 给梯度留出直通高速路，深层训练极稳 |
| **Decode KV Cache 瘦身** | 推理生成阶段输入退化为 `[B, 1, d]`，矩阵乘从 **GEMM** 退化为 **GEMV** | 计算量极小但每步要搬运全部权重与 KV，导致 **Memory-bound（显存带宽受限）** |

---

## 01 基础与训练范式

> 一句话总览：建立对大模型“怎么学、学多好、花多少钱、边界在哪”的全局定量认知。

### 核心概念与算力账本

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Token 与词表（Vocabulary）** | 文本切分后的最小积木编号（字、词根或字节）；词表是编号字典（通常 32K–152K） | 词表越大单句 Token 越少（推理越快），但首尾 Embedding/LM Head 显存更大 |
| **Embedding 向量表示** | 把离散 Token ID 查表映射为高维连续向量，语义相近的词空间距离更近 | 模型理解语义的“第一坐标系” |
| **Next-token Prediction / 自回归** | 永远只做一件事：根据前面所有词，猜下一个词的概率分布 `P(x_t | x_<t)` | 生成的词拼回末尾继续猜，形成自回归循环 |
| **上下文窗口（Context Window）** | 模型单次最多能同时读写的 Token 总数（8K / 128K / 1M） | 受限于 `O(T²)` 注意力算力与线性增长的 KV Cache 显存 |
| **总参数量 vs 激活参数量** | **总参数量** = 权重总大小（决定显存能不能装下）；**激活参数量** = 单 Token 实际参与计算的参数（决定快不快） | Dense 模型两者相等；MoE 模型（如 671B-A37B）激活远小于总量 |
| **训练 FLOPs vs 推理 FLOPs** | 训练 `≈ 6 × N × D`（前向 2N + 反向 4N）；推理 `≈ 2 × N_active × T` | 记住 `6ND` 和 `2N`，可秒算集群训练天数与推理算力 |
| **知识截止时间（Knowledge Cutoff）** | 预训练语料收集的截止日期，之后的新事件模型参数里没有 | 工程上用 RAG、联网搜索或继续预训练（CPT）补齐 |

### 训练阶段全链路对比

| 阶段 | 一句话类比 | 算力/数据特征 | 产出模型状态 |
| --- | --- | --- | --- |
| **Pretraining（预训练）** | 通读人类万卷书 | 万亿级 Token、消耗 95%+ 算力 | 博学但只会续写的 **Base 模型** |
| **Continued Pretraining (CPT)** | 考上大学后读专业书 | 百亿~千亿领域/长文 Token | 具备医疗/代码/超长文专长的 Base 模型 |
| **Supervised Fine-tuning (SFT)** | 刷标准问答卷学答题格式 | 万~十万级高质量问答对 | 听懂指令、会按格式对话的 **Instruct 模型** |
| **Preference Alignment（偏好对齐）** | 老师对比两份答案讲“哪份更好” | 成对偏好数据（DPO / RLHF） | 回答更符合人类审美与安全规范 |
| **Reinforcement Learning (RL / RLVR)** | 自己刷题、对答案、反思纠错 | 可验证数学/代码环境（GRPO） | 涌现出慢思考、多步推演的 **Reasoning 模型** |
| **蒸馏、合并与后训练压缩** | 名师带徒 + 轻装上阵 | 知识蒸馏、权重合并、FP8/INT4 量化 | 适合低成本高并发上线的生产模型 |

### 训练目标对比

| 训练目标 | 怎么考（掩码方式） | 代表模型 | 适用场景 |
| --- | --- | --- | --- |
| **Causal LM (CLM)** | 从左到右猜下一个词 | GPT / LLaMA / Qwen / DeepSeek | 通用生成绝对主流，完美复用 KV Cache |
| **Masked LM (MLM)** | 句中随机挖空 15% 双向填空 | BERT / RoBERTa | 文本分类、语义理解与 Embedding |
| **Span Corruption** | 挖掉连续片段，Encoder 读、Decoder 还原 | T5 | 翻译、摘要等序列到序列任务 |
| **Prefix LM** | 前缀双向可见，生成部分单向因果 | GLM-130B | 兼顾输入理解与生成 |
| **Multi-token Prediction (MTP)** | 同一位置同时预测未来 `n` 个词 | DeepSeek-V3 | 迫使模型长远规划，推理时可直接当投机解码草稿头 |
| **Contrastive Objective** | 正样本拉近、负样本推远（InfoNCE） | CLIP / BGE Embedding | 向量检索与跨模态对齐 |
| **Verifier / Reward Objective** | 对整段回答或单步推理打标量分 | ORM / PRM 奖励模型 | 强化学习打分与 Test-time 重排 |

### 规模化规律、能力限制与优化维度

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Kaplan vs Chinchilla Scaling Laws** | 两者都揭示 Loss 随算力幂律下降；Kaplan 主张“优先做大模型”，**Chinchilla** 修正为“参数与数据等比例放大，计算最优约 `D ≈ 20N`” | 现代小模型为省推理费往往走 **Data-optimal（过训练）**，训到 `200N–2000N` |
| **muP（Maximal Update Parametrization）** | 一套数学缩放规则：在 100M 小模型上调好最优学习率，零样本迁移到 70B 大模型依然最优 | 避免千亿模型盲目试错烧钱 |
| **Emergent Abilities（涌现能力）争议** | 大模型在特定规模后突然学会某些复杂任务；争议点在于这可能只是离散评测指标（全对才给分）造成的视觉跳变 | 换用连续指标时能力提升往往是平滑的 |
| **Test-time Compute Scaling** | 不把模型训更大，而是让模型推理时“多想一会儿”（长 CoT、多路采样验证）换取更高智商 | 导致 Decode 步数与 KV Cache 暴增，直接推高推理成本 |
| **幻觉、校准与上下文污染** | **幻觉**：一本正经胡说；**校准**：模型自信度是否匹配真实准确率；**上下文污染**：多轮/RAG 混入噪声或冲突指令干扰判断 | 必须配合 RAG 溯源、拒答训练与安全护栏治理 |
| **7 大工程优化维度** | 数据效率、参数/激活效率、显存带宽效率、通信效率、算力利用率（MFU）、推理吞吐/延迟、能效与单位 Token 成本 | 大模型工程永远是“算法 × 数据 × 硬件”的联合最优 |

---

## 02 数据工程与治理

> 一句话总览：Garbage In, Garbage Out。把 100TB 杂乱网页提纯成 10TB 高密度、合法、无污染的训练 Token，是决定模型上限的第一工程。

### 采集、合规、解析与清洗

| 主题组 | 核心技术名词 | 通俗解释与工程要点 |
| --- | --- | --- |
| **采集与合规** | **Web Crawl / 仓库级代码 / 合成数据**；**robots.txt / 版权 / Data Lineage（血缘） / Data Card** | 网页给广度、书籍给深度、代码给逻辑；每一批入训 Token 必须可追溯来源与许可，支持撤回与审计 |
| **解析与结构化** | **HTML 正文抽取 / PDF 版面与公式解析 / OCR / 表格结构化 / 音视频时间对齐** | PDF 是画在纸上的坐标，直接抽纯文本会串行丢公式；需用版面分析还原双栏、表格与 LaTeX |
| **清洗与规范化** | **Unicode NFC/NFKC / 语言识别 / 广告模板去除 / NSFW 与恶意代码过滤 / 代码块修复** | 既要清掉乱码和 SEO 垃圾，又不能误伤代码缩进、数学符号和低资源小语种 |

### 质量筛选、去重去污染与隐私安全

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **启发式规则 vs 分类器打分 vs LLM-as-a-Judge** | 规则查标点/词长（极快粗筛）；小分类器（FastText/BERT）模仿百科/教材打分；强 LLM 给种子打分后蒸馏给小分类器跑全量 | FineWeb-Edu、DCLM 靠教育价值分类器大幅提升小模型智商 |
| **困惑度（PPL）过滤** | 用参考模型算文本困惑度：太高 = 乱码，太低 = 无意义复读模板 | 剔除两头极端异常文本 |
| **精确哈希 vs MinHash/SimHash vs 后缀数组 vs 语义去重** | **精确哈希**：秒杀一模一样网页；**MinHash+LSH**：线性复杂度找“改了几个字”的近似重复；**后缀数组**：挖跨文档长重复子串；**语义去重（SemDeDup）**：向量聚类去同质化 | 不去重会导致算力浪费、模型死记硬背（Memorization）甚至复读崩坏 |
| **Benchmark 去污染（n-gram / Embedding）** | 检测并剔除训练集中混入的公开考题（MMLU/GSM8K 等）及其改写变体 | 否则榜单虚高、真实业务一塌糊涂 |
| **PII / 密钥过滤 / 数据投毒 / 成员推断 / 差分隐私** | 脱敏手机号身份证、扫描代码里的 API Key；防范攻击者在网页埋后门触发词；差分隐私（DP）降低反推训练样本风险 | 训练数据本身就是新的安全攻击面 |

### 配比、合成、标注、打包与数据闭环

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **温度采样 / 多阶段 Curriculum / 退火（Cooldown） / Replay** | 用温度系数平滑小语种采样；预训练末期降学习率切换极高质量精筛数据（退火）；领域微调时混入 5%–15% 通用数据（Replay）防遗忘 | 决定“先学什么、后学什么、学几遍” |
| **Self-Instruct / Evol-Instruct / 拒绝采样 / Model Collapse** | 让强模型衍生指令、逐步加难、生成多答案由代码沙盒/验证器挑最优；**Model Collapse**：若模型只吃自己生成的合成数据，分布尾部多样性会迅速坍缩 | 铁律：**真实数据与合成数据必须混合**，严禁纯合成自循环 |
| **IAA（标注者一致性） / 主动学习 / Red Team** | 用 Kappa/Alpha 衡量多人标注是否统一；主动学习专挑模型最不确定的样本给专家标；红队专门构造越狱对抗样本 | 后训练拼质量不拼人海 |
| **Parquet / WebDataset / Sequence Packing / 块对角 Mask** | Parquet 适合离线清洗，WebDataset 适合流式喂料；**Packing** 把多条短文档拼满上下文避免 Padding 浪费，配合 **块对角 Attention Mask + Position ID 重置** 隔离跨文档串味 | 直接决定 GPU 训练吞吐（MFU）与稳定性 |
| **断点恢复 / 数据闭环（Data Flywheel）** | Dataloader 精确记录消费游标支持故障续训；把线上 Bad Case、用户隐式偏好、Agent 执行轨迹筛选回流到下一轮训练 | 真正拉开产品护城河的持续进化机制 |

---

## 03 分词、表示与上下文

> 一句话总览：Tokenizer 是模型看世界的“眼镜”，决定了文字如何变成数字、多模态信号如何接入，以及哪些 Token 参与梯度更新。

### 主流分词算法对比

| 算法 / 工具 | 核心思想 | 代表模型 | 特点 |
| --- | --- | --- | --- |
| **BPE / Byte-level BPE (BBPE)** | 从基础字符/UTF-8 256 字节出发，反复合并最高频相邻对 | GPT-4 / LLaMA-3 / Qwen / DeepSeek | BBPE 永远不会出现 `<UNK>` 未知词，现代绝对主流 |
| **WordPiece** | 按“合并后语言模型似然增益最大”而非纯频率合并 | BERT | 擅长保留英文词干 |
| **Unigram LM** | 从大词表出发，按概率损失逐步裁剪冗余子词 | T5 / 早期 LLaMA | 支持子词正则化随机切分 |
| **SentencePiece / tiktoken** | SentencePiece 语言无关（把空格当 `▁`）；tiktoken 是 Rust 高速 BPE 引擎 | LLaMA / Gemma / GPT-4o | tiktoken 预处理速度比传统实现快 3–6 倍 |
| **无分词器 Byte-level 模型** | 直接以字节或动态 Patch 建模（如 BLT） | ByT5 / BLT | 消除拼写盲区与分词偏见，但序列变长需局部压缩 |

### 词表、特殊 Token、表示、多模态与风险

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Token Fertility（繁殖率）与 Glitch Token** | Fertility = 平均 1 个字/词切出几个 Token（越低越省算力）；Glitch Token 是进词表却几乎没在训练语料里出现过的“僵尸词”，触发即乱码 | 现代中文优化词表可做到 ~0.68 Token/字，比早期 32K 英文词表提速 2 倍+ |
| **特殊 Token（BOS/EOS/PAD/Chat/Think/Tool）** | 控制模型行为的信号灯：`<EOS>` 触发停止生成，`<think>` 隔离思考链，`<tool_call>` 标记工具调用 | 线上推理模板与训练模板差一个换行符都会导致胡乱复读 |
| **Tied vs Untied Embeddings** | Tied 让输入 Embedding 和输出 LM Head 共享同一份矩阵（省一半词表显存）；Untied 解耦提升大模型表达容量 | 小模型（<3B）多用 Tied，大模型（7B+）多用 Untied |
| **多模态离散化（Patch / Codec / 时空 Token）** | 图像切 Patch 过 ViT 变视觉 Token；音频用 RVQ Codec 离散化；视频做时空池化压缩 Token 数 | 让全模态（Omni）统一进同一个 Transformer 序列 |
| **Assistant-only Loss / Tool-result Mask** | SFT 和 Agent 训练时把 User 提问和外部 Tool 返回结果的标签设为 `-100`，只对模型自己生成的回答算 Loss | 防止模型去“背诵用户提问或环境输出” |
| **Chat Template 注入 / Unicode 同形字攻击** | 攻击者在用户输入里伪造 `<|im_end|><|im_start|>system` 或用外观相同的异种字符绕过安全审核 | Token 层漏洞会直接级联到上层安全 |

---

## 04 模型架构

> 一句话总览：现代大模型架构演进的核心驱动力只有两个——**训练更稳**、**推理 KV Cache 更小更快**。

### 注意力机制演进对比

| 架构 | KV 头配置 / 核心机制 | KV Cache 体积 | 代表模型 |
| --- | --- | --- | --- |
| **MHA（多头注意力）** | 每个 Q 头配独立 K、V 头 | 100%（基准） | GPT-3 / LLaMA-1 |
| **MQA（多查询注意力）** | 所有 Q 头共享 1 组 K、V | 极小（约 1/h） | PaLM / Falcon |
| **GQA（分组查询注意力）** | Q 头分成若干组，每组共享 1 组 K、V | 约 12.5%–25% | LLaMA-3 / Qwen2.5（工业界甜点） |
| **MLA（多头潜在注意力）** | 把 K、V 联合低秩压缩进极窄隐向量 `c_KV`，推理时矩阵吸收 | 约 5%–10% | DeepSeek-V2 / V3 |
| **SWA（滑动窗口） / Sparse / Linear** | 只看局部窗口、稀疏块或核函数降为 `O(T)` | 极低 | Mistral / Gemma-2 |
| **Attention Sink（注意力汇点）** | 模型习惯把多余注意力倾泻到开头几个 Token 上 | 流式推理必须永久保留开头 4 个 Sink Token | StreamingLLM |

### 位置编码、归一化、FFN 与 MoE

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **RoPE（旋转位置编码）与 NTK/YaRN** | 不往向量里“加”位置，而是把 Q/K 在复平面旋转 `mθ` 角度，内积天然只依赖相对距离 `m-n`；调大基频 `θ_base` 或用 YaRN 分频插值可扩展到 128K–1M | 彻底取代绝对/正弦位置编码；ALiBi 靠距离惩罚偏置，NoPE 则靠因果掩码隐式感知 |
| **RMSNorm / QK Norm / Z-loss** | **RMSNorm** 去掉减均值操作省 15%–30% 开销；**QK Norm** 对 Q/K 归一化防 Attention 爆炸；**Z-loss** 惩罚 Softmax 分母过大稳住 BF16/FP8 训练 | 现代千亿模型防 Loss Spike 的“稳压三件套” |
| **SwiGLU / GeGLU（门控 FFN）** | 用门控相乘 `SiLU(xW₁) ⊙ xW₃` 取代传统两层 MLP，中间维度常取 `8/3 d` 并对齐 128/256 倍数 | 同样参数量下表达能力显著强于 ReLU/GELU MLP |
| **Sparse MoE（混合专家）与 Top-k Router** | FFN 拆成几十~几百个专家，每个 Token 由路由器只激活 Top-k 个专家计算；搭配**共享专家**（处理通用常识）与**负载均衡**（防专家坍缩） | 总参数决定显存门槛，激活参数决定计算量；多卡依赖 **Expert Parallel (EP)** 的 All-to-All 通信 |
| **SSM / Mamba / RWKV / Hybrid 架构** | 用固定大小的递推隐状态实现 `O(1)` 推理显存，避免 KV Cache 爆炸；**Hybrid** 把多层 Mamba/线性注意力与少量全注意力混排 | 兼顾超长上下文低显存与精确“大海捞针”检索 |
| **多模态结构（Projector / Cross-Attn / Early Fusion）** | 常见做法是 ViT 提特征后过 MLP Projector 拼进语言模型输入（Early Fusion），或用 Cross-Attention 注入；Omni 模型则全模态端到端统一 | Image Token 压缩决定多模态推理吞吐 |
| **硬件感知工程细节** | 无 Bias Linear、Parallel Residual、维度凑 64/128/256 整数倍、FP8 友好结构 | 全部为了榨干 GPU Tensor Core 矩阵乘利用率 |

---

## 05 预训练与训练系统

> 一句话总览：把千亿模型平稳、高效地跑在成千上万张 GPU 上，同时攻克**显存墙、算力墙、通信墙、故障墙**。

### 数值精度、优化器与超参数配方

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Warmup / Cosine / WSD Schedule** | 训练初期学习率线性爬坡（Warmup）防震荡；Cosine 按余弦退火；**WSD（Warmup-Stable-Decay）** 保持平台期，随时可切分支退火，无需重训 | WSD 极大降低了大规模预训练的实验沉没成本 |
| **Weight Decay & Gradient Clipping** | Weight Decay 抑制权重过大防过拟合；Gradient Clipping（如 `max_norm=1.0`）砍掉异常大梯度防止一步训崩 | 预训练标配稳定器 |
| **FP32 / TF32 / BF16 / FP16 / FP8 / Stochastic Rounding** | **BF16** 指数位同 FP32 极难溢出（现代训练主力）；**FP16** 易下溢必须配 Loss Scaling；**FP8** 在 H100/B200 上算力翻倍，配合分块缩放与随机舍入（Stochastic Rounding）保精度 | 混合精度中 Master Weight 与累加器仍保留 FP32 |
| **AdamW / Lion / Sophia / Shampoo / Muon** | **AdamW** 为绝对主流，但每参数需 16 Bytes 静态显存（BF16 权重2 + 梯度2 + FP32 副本4 + 一阶矩4 + 二阶矩4）；**Muon** 等新优化器通过正交化更新探索更快收敛 | 优化器状态往往比权重本身更吃显存 |

### 分布式并行策略对比（3D / 4D / 5D 并行）

| 并行策略 | 切分什么 | 通信原语与频次 | 硬件拓扑要求 |
| --- | --- | --- | --- |
| **DDP / Data Parallel** | 切分 Batch 数据，每卡存完整模型 | 反向末尾做 `All-Reduce` 同步梯度 | 跨机 IB/RoCE 即可 |
| **ZeRO-1 / 2 / 3 & FSDP** | 把优化器状态（Z1）、梯度（Z2）、权重（Z3）也切片分摊到各卡 | `Reduce-Scatter` + `All-Gather` | 极大降低单卡静态显存 |
| **Tensor Parallel (TP)** | 把单层内 QKV、FFN 大矩阵按行/列切开 | 每层前反向共 2 次高密 `All-Reduce` | **必须限制在单机 8 卡 NVLink 域内** |
| **Pipeline Parallel (PP)** | 把 80 层按层段切给不同机器（1F1B / DualPipe 降气泡） | 相邻段间点对点 `Send/Recv` 激活 | 通信量小，适合跨机扩展 |
| **Expert Parallel (EP)** | 把 MoE 不同专家放到不同 GPU 上 | `All-to-All` 分发与回收 Token | 强依赖高带宽低延迟互联 |
| **Context / Sequence Parallel (CP/SP)** | 把 128K 超长序列沿长度维度切分到多卡 | Ring Attention 或 Ulysses `All-to-All` | 长上下文预训练刚需 |

### 通信、显存优化、稳定性与集群监控

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **NCCL / NVLink / IB / RoCE / Overlap** | NCCL 是 NVIDIA 集合通信库；通过多 CUDA Stream 在算第 L 层反向时异步传第 L+1 层梯度，实现**通信与计算重叠** | 拓扑感知调度避免跨 Spine 拥塞 |
| **Activation Checkpointing（激活重计算）** | 前向丢弃部分中间激活，反向用到时临时重算，用 ~33% 额外算力换 70%+ 激活显存 | 大模型训练几乎必开 |
| **FlashAttention / Triton / CUDA Graph / Offload** | 算子融合减少 HBM 读写；CUDA Graph 消除 Python CPU 发射延迟；CPU/NVMe Offload 兜底显存不足 | 显存池碎片治理防假性 OOM |
| **Loss Spike / 静默数据损坏（SDC） / 弹性恢复** | 遇到 Loss 尖峰、NaN 或硬件静默算错，自动回滚分片异步 Checkpoint、跳过坏数据切片或热替换坏卡 | 千卡集群每天都可能掉卡，**异步 Checkpoint + 弹性续训**是生命线 |
| **MFU / MBU / ECC** | **MFU**：实际有效算力 ÷ GPU 峰值算力（优秀值 35%–55%）；**MBU**：显存带宽利用率；**ECC**：显存纠错计数 | 同时紧盯 Loss、吞吐与硬件健康 |

---

## 06 监督微调与适配（SFT & PEFT）

> 一句话总览：SFT 不靠量多靠质精（LIMA 原则），核心是激活 Base 模型已有知识，教会它**对话格式、推理链、工具调用与拒答边界**。

### 全参微调 vs 参数高效微调（PEFT）对比

| 微调方法 | 可训练参数 | 显存需求 | 推理额外延迟 | 核心原理与适用场景 |
| --- | --- | --- | --- | --- |
| **Full Fine-tuning（全参微调）** | 100% | 极高（~16B/参数） | 0 | 容量最大但最容易灾难性遗忘，适合大数据量深度改写 |
| **LoRA** | ~0.5%–2% | 中低（底座 BF16 冻结） | **0（可合并回原权重）** | 训练低秩旁路矩阵 `ΔW = B·A`，工业界微调首选 |
| **QLoRA** | ~0.5%–2% | **极低（底座 4-bit NF4）** | 反量化开销（可合并） | 单张 24GB 消费卡也能微调 30B+ 模型，配 Paged Optimizer |
| **DoRA** | ~0.5%–2% | 同 LoRA | 0（可合并） | 把权重拆成“幅度 + 方向”分别微调，效果更逼近全参 |
| **Adapter / IA3 / Prefix & Prompt Tuning** | <0.1%–1% | 极低 | 略有额外层/前缀开销 | 适合多租户极轻量插件，但复杂任务上限不如 LoRA |

### 微调关键概念、模型合并与蒸馏

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Rank / Alpha / Target Modules** | `Rank (r)` 决定低秩瓶颈容量（常用 8–64）；`Alpha` 控制缩放系数 `α/r`；Target Modules 建议覆盖 **Attention + FFN 全线性层** | 只微调 Q/V 往往效果不如全线性层 |
| **Chat Template / Prompt Mask / Tool Result Mask** | 用模板区分角色，训练时只算 Assistant 回答部分的 Loss，把 User 提问和外部 Tool 返回全部 Mask 为 `-100` | 训练模板必须与上线推理模板 100% 一致 |
| **Catastrophic Forgetting（灾难性遗忘）** | 专攻某领域微调后，模型把通用常识或写代码能力“忘光了” | 用 5%–15% 通用数据 **Replay**、Adapter 隔离与能力回归测试兜底 |
| **模型合并（Linear / SLERP / TIES / DARE / Task Arithmetic）** | 无需重训，在权重空间把多个专长微调模型融合成一个：**SLERP** 球面插值、**TIES** 消解符号冲突、**DARE** 随机丢弃冗余增量 | 低成本“集百家之长”的黑科技 |
| **知识蒸馏（Logit / Feature / Sequence / On-policy）** | 让小“学生”模仿大“教师”的输出概率分布、中间特征或推理思维链；**On-policy 蒸馏**让学生自己生成再由老师逐字纠偏 | 兼顾大模型的智商与小模型的低推理成本 |

---

## 07 对齐、偏好与强化学习

> 一句话总览：SFT 教会“怎么模仿标准答案”，对齐与强化学习教会“什么是人类更喜欢的回答”以及“如何自己探索出复杂难题的解法”。

### 四大主流对齐 / RL 范式对比

| 方法 | 驻留模型数 | 是否在线采样（Rollout） | 奖励来源 | 核心优势与适用场景 |
| --- | --- | --- | --- | --- |
| **RLHF + PPO** | **4 个**（Actor / Critic / Ref / RM） | 是 | 神经网络 Reward Model | 经典完整框架，配合 GAE、PPO Clip、KL Penalty，但显存最重、调参最难 |
| **DPO / IPO / KTO / SimPO** | **2 个**（SimPO/ORPO 仅 **1 个**） | 否（离线偏好对） | 静态 Chosen/Rejected 数据 | 把 RL 目标化成封闭损失函数，极简省显存；KTO 连成对数据都不用 |
| **RLAIF / Constitutional AI / Iterative DPO** | 1–2 个 | 周期性在线采样 | AI 裁判 + 宪法规则 | 降低人工标注成本，用新一轮模型生成缓解离线分布漂移 |
| **RLVR + GRPO（DAPO / GSPO）** | **2 个**（Actor + Ref，**无 Critic**） | 是（同题采样一组 G 条） | **可验证规则/代码单测/数学校验** | 用组内相对均值当 Baseline 砍掉 Critic 显存减半；**DeepSeek-R1 / 慢思考推理核心范式** |

### Reward Model、Agent RL 与失败模式

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Bradley-Terry RM / Generative RM / ORM / PRM** | **BT RM** 末尾输出标量分；**Generative RM** 先写评语再打分；**ORM** 只看最终结果对错；**PRM** 给每一步推理打分 | PRM 信号更密，但标注与训练成本远高于 ORM |
| **Rollout / GAE / KL Penalty** | **Rollout** 用推理引擎批量采样回答（占 RL 70%+ 耗时）；**GAE** 平衡优势估计的方差与偏差；**KL Penalty** 拉住模型别为刷高分而说火星文 | 催生了“vLLM/SGLang + Megatron/FSDP”训推一体新架构（verl/OpenRLHF） |
| **Agent RL 与 Credit Assignment（功劳分配）** | 模型在沙盒环境里执行 30 步才成功，到底第 5 步还是第 25 步立了功？这就是多步 Credit Assignment 难题 | 需结合中间过程奖励、环境模拟器与严格沙盒隔离 |
| **Reward Hacking / 长度偏置 / 熵坍塌 / 模式坍塌** | **Reward Hacking**：模型钻奖励漏洞（比如疯狂堆砌礼貌废话刷分）；**熵坍塌**：探索性归零、只会背固定模板 | 离线奖励涨不等于真实体验涨，必须配人类盲评、胜率与安全/推理回归 |
| **HHH（Helpful / Honest / Harmless）与过度拒答** | 有用、诚实、无害三者博弈；安全对齐过头会导致连正常代码问题都拒绝（Over-refusal） | 需精细校准拒答边界与多语言安全一致性 |

---

## 08 推理、RAG 与 Agent

> 一句话总览：把一个静态权重变成**会控制输出格式、能查最新私域资料、还能安全调用工具干活**的智能应用。

### 解码采样策略对比

| 策略 | 做法 | 特点与适用场景 |
| --- | --- | --- |
| **Greedy Decoding / Beam Search** | 每步选最高概率词 / 保留多条累计概率最高路径 | 确定性强但易重复，适合翻译与抽取 |
| **Temperature** | 缩放 Logits：`T<1` 分布更尖锐保守，`T>1` 更发散有创意 | 代码/数学常用 `0.0–0.2`，写作常用 `0.7–1.0` |
| **Top-k / Top-p (Nucleus) / Min-p** | Top-k 只留前 k 个词；Top-p 留累计概率达 p 的最小词集；**Min-p** 按最高概率比例设动态门槛（`min_p × p_max`） | Min-p 在高温度下也能有效拦截离谱低概率词 |
| **Repetition Penalty** | 对已生成过的 Token 压低概率 | 专治小模型或长文“复读机” |

### 提示工程、推理编排、结构化输出、RAG 与 Agent

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Zero-shot / Few-shot / Prompt Chaining / Compression** | 零示例/少示例引导；把大任务拆成多步 Prompt 接力；压缩冗余提示省 Token | 生产中必须把 Prompt 当代码一样做版本管理 |
| **CoT / Self-Consistency / ReAct / Reflexion / ToT / Plan-and-Execute** | **CoT** 一步步写草稿；**Self-Consistency** 多路采样投票；**ReAct** 思考→调工具→观察循环；**Reflexion** 失败后自我复盘；**ToT** 树状探索剪枝 | 配合 **Best-of-N / MCTS / 模型级联** 构成测试时计算体系 |
| **Grammar-Constrained Decoding（JSON Schema / Regex）** | 推理引擎在每步采样前把破坏 JSON/正则语法的 Token 概率置为 `-∞` | 比“求求你只输出 JSON”靠谱 100 倍，做到程序消费零解析失败 |
| **RAG（Chunking / Hybrid Search / HyDE / Reranker / Graph RAG）** | **Chunking** 合理切段；**Hybrid Search** = 向量语义召回（Dense）+ BM25 关键词精确召回（Sparse）；**HyDE** 先让模型编一段假设答案再去搜；**Reranker** 交叉编码器精排；**Graph RAG** 建知识图谱解跨文档全局问题 | 生产 RAG 必须做 **Citation 溯源、文档权限过滤（ACL）与删改同步** |
| **Agent 核心与 MCP 协议** | 由 Planner、Executor、Reflection、Tool Calling 组成；**MCP（Model Context Protocol）** 统一模型连接外部工具、数据库与文件系统的标准协议 | 告别为每个工具写一套胶水代码 |
| **Agent 沙盒、最小权限与长期记忆** | 代码与终端操作必须在隔离容器/微虚拟机跑，敏感动作加人工确认节点；用**会话摘要 + Vector Memory + 结构化偏好**打破上下文窗口限制 | 重点防范外部网页藏毒触发的 **Indirect Prompt Injection** |

---

## 09 评测、安全与治理

> 一句话总览：“没法衡量就无法优化，没有门禁就不敢上线。”评测既要防刷榜作弊，也要守住事实、安全与合规底线。

### 主流 Benchmark 基准速查

| 基准名称 | 考察能力 | 通俗说明 |
| --- | --- | --- |
| **MMLU / MMLU-Pro / GPQA** | 综合知识与博士级科学推理 | 跨 57 门学科多选题；GPQA 难度极高，普通人查资料都难答对 |
| **GSM8K / MATH / BBH** | 数学与复杂逻辑推理 | 小学应用题到奥数竞赛级多步推导 |
| **HumanEval / MBPP / LiveCodeBench / SWE-bench** | 代码与真实软件工程 | LiveCodeBench 防污染动态题库；**SWE-bench** 直接给真实 GitHub 仓库 Issue 让 Agent 改代码跑单测 |
| **IFEval / RULER** | 指令遵循与有效长上下文 | IFEval 测严格格式约束；RULER 测 128K 长文里多针检索与聚合（检验是不是“假长文”） |
| **MT-Bench / Chatbot Arena / WebArena / OSWorld** | 真实对话体验与 Agent 任务 | Arena 是人类匿名盲评 Elo 天梯；WebArena/OSWorld 测真实浏览器与操作系统操作 |

### 评测方法、污染控制、安全与治理

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **Pass@k / Win Rate / Elo / LLM-as-a-Judge / Bootstrap** | **Pass@k**：生成 k 次至少 1 次通过单测的概率；**LLM Judge**：强模型按评分标准当裁判（需防范位置偏置和长度偏置）；**Bootstrap**：算置信区间验证提升是否显著 | 排行榜小数点后 0.2% 的差距往往在误差范围内 |
| **Benchmark Saturation（基准饱和）与去污染** | 公开题库被各家刷到 95%+ 失去区分度，且易泄漏进训练集 | 必须维护**企业私有 Golden Set** 与动态时间切分测试集 |
| **Factuality vs Faithfulness vs Calibration** | **Factuality**：是否符合客观世界事实；**Faithfulness**：RAG 回答是否忠于给定证据不瞎编；**Calibration**：置信度是否诚实 | 语言流畅 ≠ 事实准确 |
| **越狱 / Prompt Injection / 供应链攻击 / 模型窃取** | 绕过安全限制、外部文档劫持指令、恶意权重文件（Pickle 反序列化漏洞）、通过大量 API 询问蒸馏窃取闭源模型能力 | 安全边界已从“文本内容”扩展到“Agent 沙盒逃逸与工具越权” |
| **机器遗忘（Machine Unlearning）与隐私公平** | 在不重训的前提下让模型“忘掉”特定用户隐私数据；检测 PII 吐出、群体偏见与多语言公平性 | 对接 EU AI Act / NIST AI RMF 合规要求 |
| **Model Card / System Card / CI 评测门禁** | 模型与系统的“成分说明书 + 风险体检报告”；在 CI/CD 流水线中设置硬门槛，核心能力或安全指标回退直接阻断发布 | 让评测成为持续交付（EvalOps）的一等公民 |

---

## 10 压缩、加速与推理优化

> 一句话总览：Decode 是显存带宽受限（Memory-bound），优化的全部秘诀就是**把权重和 KV Cache 变小、减少 HBM 搬运、让多个请求拼车分摊读取成本**。

### 主流量化方案对比

| 量化方案 | 精度形态 | 核心原理 | 适用场景 |
| --- | --- | --- | --- |
| **PTQ vs QAT** | 训练后量化 vs 量化感知训练 | PTQ 用少量校准集快速压缩；QAT 在训练中模拟量化噪声，极低比特精度更好 | 工业界 90% 先用 PTQ，INT4/FP4 极致压缩上 QAT |
| **FP8 (W8A8)** | 权重/激活均 8-bit 浮点 | 原生调用 H100/B200 FP8 Tensor Core | **高并发线上首选，精度几乎无损** |
| **GPTQ / AWQ (W4A16)** | 权重 4-bit，激活 FP16 | **AWQ** 识别并保护 1% 显著权重通道不被量化失真 | **小 Batch 低延迟与显存吃紧场景** |
| **SmoothQuant (W8A8 INT8)** | 权重/激活均 INT8 | 把激活值里的异常尖峰（Outliers）数学平滑转移到权重上 | A100/L40S 等无原生 FP8 硬件的加速利器 |
| **GGUF / bitsandbytes / KV Cache 量化** | 端侧格式 / 轻量库 / 缓存压缩 | GGUF 是 llama.cpp 生态标准；KV Cache 量化让超长上下文并发翻倍 | 本地部署与长文高并发 |

### 注意力、批处理、投机解码与性能指标

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **剪枝（结构化 / 2:4 稀疏 / Wanda / SparseGPT）** | 直接删掉不重要的权重、注意力头、层或 MoE 专家；**2:4 稀疏**每 4 个数删 2 个，可触发 NVIDIA 硬件稀疏 Tensor Core 加速 | 非结构化剪枝难在通用 GPU 提速，结构化与 2:4 更实用 |
| **PagedAttention / Prefix Caching / Chunked Prefill** | **PagedAttention** 借鉴操作系统虚拟内存分页管理 KV Cache，消除 60%+ 显存碎片；**Prefix Caching** 跨请求复用相同前缀 KV；**Chunked Prefill** 把长 Prompt 切块与 Decode 混跑防卡顿 | 现代推理引擎（vLLM/SGLang）的三大基石 |
| **投机解码（Draft Model / Medusa / EAGLE / Lookahead）** | 让极快的小草稿模型或轻量预测头一口气猜 5 个词，大模型一次前向并行验证（Rejection Sampling 保证数学分布 100% 无损） | 利用 Decode 算力富余换 2–3 倍单人生成速度 |
| **Static vs Continuous Batching & PD 分离** | **Continuous Batching** 按单步迭代动态插拔请求（吞吐飙升 3–10 倍）；**PD 分离**把算力密集的 Prefill 和带宽密集的 Decode 拆到不同机器池，通过 RDMA 传 KV | 彻底消除 Prefill 抢占导致的 Decode 延迟抖动 |
| **CUDA / Triton / CUTLASS / CUDA Graph / 算子融合** | 算子融合减少 HBM 往返；**CUDA Graph** 录制静态计算图消除 Python CPU 发射开销 | Decode 阶段 CPU Launch 常成为隐性瓶颈 |
| **TTFT / TPOT / ITL / p99 / Goodput / Cost per 1M Tokens** | **TTFT**：首字等待时间；**TPOT/ITL**：吐字间隔；**Goodput**：满足 SLA 下的有效吞吐；**Cost per 1M Tokens**：最终商业经济性指标 | 不能只看离线最大吞吐，必须看 p99 延迟下的 Goodput |

---

## 11 部署、服务与 LLMOps

> 一句话总览：把推理引擎变成**高可用、可观测、多租户安全、成本透明**的企业级生产云服务。

### 主流推理引擎横向对比

| 推理引擎 | 核心卖点 | 典型适用场景 |
| --- | --- | --- |
| **vLLM** | PagedAttention + 连续批处理，模型生态最全、上手快 | 通用生产级高并发 API 部署首选 |
| **SGLang** | RadixAttention 自动前缀缓存极强，结构化输出与超大 MoE/Agent 性能顶尖 | 多轮对话、RAG、Agent 与 DeepSeek 类 MoE |
| **TensorRT-LLM** | NVIDIA C++/TRT 深度编译与 FP8/FP4 极客级压榨 | 对极致低延迟有严苛要求的定型模型 |
| **TGI / Triton Inference Server** | HuggingFace 轻量方案 / NVIDIA 企业级多框架统一服务框架 | 多模态与传统模型混合部署 |
| **llama.cpp / Ollama** | GGUF 量化，纯 C++ 零重依赖，CPU/Mac 端侧友好 | 本地开发、私有 PC 与边缘端侧 |

### 网关、编排、可靠性、可观测性与 LLMOps

| 技术名词 | 通俗解释与核心原理 | 对比 / 工程实战要点 |
| --- | --- | --- |
| **AI Gateway（SSE / 限流 / KV-aware 路由 / Fallback）** | 统一 OpenAI 兼容入口，按 Token 速率（TPM）限流，把相同前缀请求路由到已有 KV 缓存的实例，故障时自动切换备用模型 | 避免前端业务与底层模型强耦合 |
| **K8s + GPU Scheduler / MIG / 冷启动优化** | 用 MIG 硬件切卡服务小模型；靠 P2P 镜像分发 + 本地 NVMe 预热 + 零拷贝加载把权重冷启动从分钟级压到秒级 | 支撑突发流量弹性扩缩容 |
| **SLO / Circuit Breaker / Canary / Shadow** | **熔断器**防雪崩；**Canary 灰度**小流量验证新模型；**Shadow 流量镜像**把线上真实请求复制给新模型暗测而不影响用户 | 生产变更不翻车的标准护栏 |
| **多级缓存（Prompt / KV / Embedding / Semantic Cache）** | L1 显存 KV → L2 主机内存/NVMe KV 卸载 → L3 语义缓存（相似问题直接命中返回，零 GPU 开销） | 降本增效立竿见影 |
| **DLP / Secrets / 供应链签名 / 审计日志** | 数据防泄漏拦截隐私外发、密钥托管、验证模型权重与镜像签名防篡改、完整操作审计 | 企业私有化与多租户合规刚需 |
| **LLMOps（CI/CD/CT）与成本治理（FinOps）** | 数据集、权重、Prompt、评测全版本化（CT = 持续训练）；按部门核算 Token 账单，通过**小模型路由 + 错峰离线批处理 + Spot 实例**压低单位业务成本 | 形成“线上观测 → Bad Case 聚类 → 回归验证 → 灰度上线”的质量闭环 |

---

## 12 应用形态与前沿演进

> 一句话总览：AI 正从“单一静态聊天框”演进为**会深度慢思考、能操作真实世界、原生全模态、端云协同的复合智能系统**。

| 前沿方向 | 核心技术名词 | 通俗解释与演进趋势 |
| --- | --- | --- |
| **推理模型（System 2）** | Reasoning-first Model / Long CoT / Test-time Scaling / 自适应思考预算 | 按问题难易动态决定“快答”还是“多想几千 Token”，并压缩冗余思考链 |
| **Agentic AI** | Long-horizon Agent / Computer Use / Deep Research / Coding Agent / 多 Agent 协作 | 从单轮对话变成能连续工作数小时、自己操作电脑/浏览器/IDE 交付结果的数字员工 |
| **可验证环境** | 代码沙盒 / 浏览器与 OS 环境 / 模拟器与数字孪生 / 过程验证器 | 为强化学习提供无穷无尽、可自动评分的真实交互训练场 |
| **长上下文与持久记忆** | 百万级上下文 / 分层稀疏注意力 / 长期情景记忆 | 从“单次能塞多少字”走向“跨月跨年记住你的工作习惯与知识库” |
| **多模态与全模态（Omni）** | VLM / Audio LLM / Omni Model / 世界模型 / 具身智能 | 图文音视频端到端原生统一，毫秒级语音打断，进一步走向理解物理规律的世界模型与机器人 |
| **合成数据与自我改进** | Self-Play / Synthetic Reasoning / Self-Rewarding / Model Collapse 防护 | 结合可验证环境让模型自我博弈生成高难教材，突破人类存量语料瓶颈 |
| **高效架构与端侧小模型** | Ultra-sparse MoE / Hybrid SSM-Transformer / SLM / NPU 端侧量化 / 端云协同 | 手机/PC 本地跑高智商小模型处理隐私与低延迟任务，复杂难题无缝路由上云 |
| **异构算力与复合 AI 系统** | GPU/TPU/NPU / 超节点（NVL72）/ 液冷 / Open-weight / Compound AI Systems | 未来的最强 AI 不是孤立的大模型，而是“多模型路由 + RAG + 工具沙盒 + 记忆 + 人类审批”的精密系统工程 |
