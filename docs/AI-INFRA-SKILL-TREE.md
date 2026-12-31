# AI Infra 学习技能树

> 目标：具备设计、部署、调度、优化和运维 AI 计算平台的能力。
>
> 适用范围：GPU 服务器、训练集群、推理平台、数据与存储、Kubernetes/Slurm、分布式训练、LLM Serving、MLOps 和 AI 集群运维。

## 1. 先理解 AI Infra 在做什么

AI Infra 可以看成一条从硬件到模型服务的完整链路：

```text
用户 / 业务
    |
    v
模型应用与 API
    |
    +-- 推理服务：模型加载、批处理、KV Cache、量化、扩缩容
    |
    +-- 训练平台：数据、任务提交、分布式训练、Checkpoint、评估
    |
    v
调度与平台层
    |
    +-- Kubernetes / Slurm / Volcano / Kueue
    +-- GPU 资源池、配额、队列、优先级、抢占、拓扑感知
    |
    v
计算、网络、存储
    |
    +-- GPU / CPU / CUDA / NCCL / NVLink / PCIe
    +-- Ethernet / RoCE / InfiniBand / RDMA
    +-- NVMe / 分布式存储 / 对象存储 / 数据缓存
    |
    v
基础操作系统与数据中心
    |
    +-- Linux / 内核 / 容器 / 网络 / 安全 / 监控 / 自动化
```

核心能力不是只会部署某一个模型，而是能够回答：

- 任务需要多少 GPU、显存、CPU、内存、网络和存储？
- 训练或推理为什么慢，瓶颈在计算、通信、显存还是数据读取？
- 多用户如何公平、安全、高效地共享集群？
- 节点、GPU、网络、容器、模型服务出现故障时如何定位？
- 如何把一次性的实验变成可重复、可观测、可扩展的生产平台？

---

## 2. 总技能树

```text
AI Infra
├── A. 计算机与 Linux 基础
│   ├── A1. Linux 系统管理
│   ├── A2. 网络基础
│   ├── A3. 存储与文件系统
│   ├── A4. 编程与自动化
│   └── A5. 操作系统与性能基础
│
├── B. AI 硬件与加速栈
│   ├── B1. CPU / 内存 / NUMA
│   ├── B2. GPU 架构与显存
│   ├── B3. PCIe / NVLink / NVSwitch
│   ├── B4. CUDA / CUDA Runtime
│   ├── B5. NCCL / CUDA-aware 通信
│   └── B6. GPU 监控、隔离与故障诊断
│
├── C. 容器与集群平台
│   ├── C1. Docker / containerd / OCI
│   ├── C2. Kubernetes 核心
│   ├── C3. GPU Operator / Device Plugin / NFD
│   ├── C4. Kubernetes 网络、存储与安全
│   ├── C5. Helm / Kustomize / GitOps
│   └── C6. Slurm / Volcano / Kueue
│
├── D. 高性能网络与存储
│   ├── D1. TCP/IP / Ethernet / DNS / Load Balancing
│   ├── D2. RDMA / InfiniBand / RoCE v2
│   ├── D3. PFC / ECN / 无损网络
│   ├── D4. NVMe / NVMe-oF / RAID
│   ├── D5. NFS / Ceph / Lustre / 对象存储
│   └── D6. 数据缓存、带宽和 I/O 性能优化
│
├── E. AI 模型与训练基础
│   ├── E1. Transformer / Attention / Tokenization
│   ├── E2. 模型文件、权重、Checkpoint
│   ├── E3. 数据管道与数据质量
│   ├── E4. 预训练、SFT、LoRA / QLoRA
│   ├── E5. RLHF / DPO / 评估
│   └── E6. 量化、蒸馏、剪枝和模型合并
│
├── F. 分布式训练与 HPC
│   ├── F1. 数据并行 DP
│   ├── F2. 张量并行 TP
│   ├── F3. 流水线并行 PP
│   ├── F4. ZeRO / FSDP / 3D 并行
│   ├── F5. Checkpoint、容错和弹性训练
│   └── F6. 吞吐、扩展效率和通信性能分析
│
├── G. LLM 推理与服务平台
│   ├── G1. 推理生命周期与模型加载
│   ├── G2. Batch / Continuous Batching
│   ├── G3. KV Cache / Prefix Cache
│   ├── G4. 量化与显存规划
│   ├── G5. vLLM / SGLang / TensorRT-LLM / llama.cpp
│   ├── G6. API 网关、路由、限流和多模型服务
│   └── G7. 延迟、吞吐、成本与质量评估
│
├── H. MLOps 与平台工程
│   ├── H1. 实验跟踪与模型注册
│   ├── H2. 数据、模型和代码版本管理
│   ├── H3. 训练流水线与 CI/CD
│   ├── H4. 模型发布、灰度、回滚和扩缩容
│   ├── H5. 在线评估与反馈闭环
│   └── H6. 多租户、配额、成本和资源治理
│
└── I. 可观测性、安全与可靠性
    ├── I1. Metrics / Logs / Traces
    ├── I2. GPU、节点、网络、作业和服务监控
    ├── I3. 告警、SLO、容量规划和成本分析
    ├── I4. 身份、权限、密钥和镜像安全
    ├── I5. 数据隔离、网络策略和供应链安全
    └── I6. 故障演练、备份恢复和应急响应
```

---

## 3. 分层学习内容

### A. 计算机与 Linux 基础

**学习目标：** 能独立安装、配置、排查和自动化管理一台 Linux GPU 服务器。

**必须掌握：**

- Linux：进程、线程、信号、systemd、权限、用户、SSH、日志、内核参数。
- Shell：Bash、管道、重定向、文本处理、定时任务、脚本错误处理。
- 网络：OSI/TCP-IP、路由、ARP、MTU、DNS、TCP 拥塞、端口和连接状态。
- 存储：块设备、分区、LVM、文件系统、inode、mount、I/O 调度、RAID。
- 编程：Python 用于自动化和平台工具；Go 用于 Kubernetes 生态和高并发服务；C/C++ 用于理解 CUDA 与性能问题。
- 性能工具：`top`、`htop`、`vmstat`、`iostat`、`sar`、`perf`、`strace`、`lsof`、`ss`。

**验收标准：**

- 能从裸机完成 SSH、用户、磁盘、网络、时间同步、日志和基础安全配置。
- 能定位 CPU、内存、磁盘 I/O、网络连接和进程异常。
- 能写脚本批量检查节点健康状态并输出结构化结果。

### B. AI 硬件与加速栈

**学习目标：** 能根据 GPU、CPU、内存、PCIe、NUMA 和 GPU 互联拓扑判断工作负载是否适配。

**必须掌握：**

- GPU 指标：计算能力、显存容量、显存带宽、SM、Tensor Core、功耗和温度。
- 拓扑结构：PCIe Gen、NUMA、NVLink、NVSwitch、GPU-GPU 和 GPU-NIC 路径。
- CUDA：Driver、Runtime、Toolkit、版本兼容、显存分配、Stream、Event、异步执行。
- 通信：NCCL 的 AllReduce、AllGather、All-to-All、ReduceScatter 和通信拓扑。
- 诊断：`nvidia-smi`、DCGM、GPU Xid 错误、ECC、掉卡、显存不足、温度和功耗。

**验收标准：**

- 能解释一次 GPU 任务从 CPU 内存、PCIe 到显存的完整数据路径。
- 能判断瓶颈是算力、显存容量、显存带宽、PCIe、NVLink 还是网络。
- 能使用 GPU 监控数据解释利用率低、显存高、功耗低等现象。

### C. 容器与集群平台

**学习目标：** 能从单机容器部署扩展到可调度、多租户的 GPU Kubernetes 集群。

**必须掌握：**

- 容器：镜像分层、Registry、containerd、OCI、Namespace、Cgroups、GPU 容器运行时。
- Kubernetes：Pod、Deployment、Job、StatefulSet、DaemonSet、Service、Ingress、ConfigMap、Secret、PV/PVC、调度器和控制器。
- GPU 集成：NVIDIA Driver、NVIDIA Container Toolkit、Device Plugin、GPU Operator、Node Feature Discovery。
- 调度：request/limit、nodeSelector、affinity、taint/toleration、拓扑感知、优先级和抢占。
- 训练调度：Gang Scheduling、队列、配额、作业生命周期、失败重试和清理。
- 交付：Helm、Kustomize、镜像离线导入、GitOps 和环境配置管理。

**验收标准：**

- 能部署一个 GPU Pod，并证明容器内 CUDA、GPU 和模型服务可用。
- 能部署一个多 Pod 训练任务，避免只启动部分 worker 的“半死”作业。
- 能为不同团队设置 GPU 配额、队列、优先级、节点隔离和审计。

**平台工具建议：**

```text
基础 Kubernetes -> GPU Operator -> Volcano / Kueue -> Kubeflow Training
                  -> Prometheus/Grafana -> Argo CD -> 多租户平台
```

### D. 高性能网络与存储

**学习目标：** 能建设和验证支撑分布式训练的低延迟网络和高吞吐存储。

**必须掌握：**

- 网络性能：带宽、PPS、延迟、抖动、丢包、MTU、拥塞和队列。
- RDMA：Verbs、QP、CQ、MR、零拷贝、内核旁路、CPU offload。
- 网络方案：InfiniBand、RoCE v2、iWARP，以及 IB/RoCE 的适用边界。
- RoCE：PFC、ECN、DCQCN、交换机 buffer、优先级和无损配置。
- 存储：NVMe、NVMe-oF、NFS、Ceph、Lustre、对象存储、缓存和本地盘亲和性。
- AI 数据路径：数据集读取、预处理、缓存、Checkpoint 写入和模型加载。

**验收标准：**

- 能使用 `ib_write_bw`、`ib_read_bw`、`ib_send_bw` 等工具验证 RDMA。
- 能分析训练时网络带宽不满、延迟抖动、PFC pause 或丢包问题。
- 能区分模型加载慢、数据读取慢和 Checkpoint 写入慢的不同根因。

### E. AI 模型与训练基础

**学习目标：** 不需要成为算法研究员，但要能理解模型资源需求、训练过程和模型工件。

**必须掌握：**

- Transformer：Embedding、Attention、FFN、LayerNorm、Residual、位置编码和 Tokenizer。
- 资源估算：参数量、权重显存、梯度、优化器状态、激活值、KV Cache 和 Checkpoint 空间。
- 数据：清洗、去重、分片、采样、混合、数据格式和数据加载吞吐。
- 训练类型：预训练、继续预训练、SFT、LoRA、QLoRA、DPO 和评估。
- 模型文件：`safetensors`、Tokenizer、配置文件、权重分片、Checkpoint 和导出格式。
- 优化方式：FP32、FP16、BF16、FP8、INT8、INT4、GPTQ、AWQ、GGUF。

**验收标准：**

- 能解释一个模型为什么装不进显存，以及量化或 CPU offload 的代价。
- 能完成一次小模型 LoRA 微调、合并、量化和推理验证。
- 能建立模型版本、评估结果和部署工件之间的对应关系。

### F. 分布式训练与 HPC

**学习目标：** 能部署、调优和排查多 GPU、多节点训练任务。

**必须掌握：**

- 数据并行：每张 GPU 处理不同数据，理解梯度同步和有效 batch size。
- 张量并行：切分单层矩阵，理解高频通信和 NVLink/高速网络的要求。
- 流水线并行：按层切分模型，理解 micro-batch、bubble 和 stage 平衡。
- 参数分片：ZeRO-1/2/3、FSDP、参数/梯度/优化器分片和通信开销。
- 训练系统：PyTorch Distributed、DeepSpeed、Megatron-LM、NCCL、MPI 基础。
- 可靠性：Checkpoint、断点续训、节点失败、弹性训练、作业重试和数据一致性。

**核心公式：**

```text
总 GPU 数 = TP size × PP size × DP size
```

**验收标准：**

- 能在单机多卡上跑通 DDP，并解释 GPU 间通信。
- 能在多节点上跑通一个训练任务，并验证 NCCL、RDMA 和拓扑配置。
- 能使用吞吐、扩展效率、GPU 利用率和通信时间评估并行策略。

### G. LLM 推理与服务平台

**学习目标：** 能把模型变成可访问、可扩展、可观测和可计费的服务。

**必须掌握：**

- 推理阶段：模型加载、Prefill、Decode、采样、流式输出和停止条件。
- 性能指标：TTFT、TPOT、E2E Latency、QPS、Tokens/s、并发数和 P95/P99。
- 关键机制：Continuous Batching、KV Cache、Prefix Cache、Paged Attention、Speculative Decoding。
- 资源治理：显存预估、并发上限、最大上下文、批大小、量化和 CPU offload。
- 服务引擎：先掌握一个主力引擎，再了解 vLLM、SGLang、TensorRT-LLM、llama.cpp 和 Ollama 的边界。
- 平台能力：API 兼容、鉴权、限流、路由、模型热更新、灰度、弹性、故障转移和审计。

**验收标准：**

- 能对同一模型在不同量化、并发和上下文长度下做基准测试。
- 能解释吞吐上升但延迟恶化的原因，并给出容量规划建议。
- 能部署多副本模型服务并实现健康检查、指标采集和滚动升级。

### H. MLOps 与平台工程

**学习目标：** 能把训练和推理流程标准化，降低重复操作和发布风险。

**必须掌握：**

- 版本管理：Git、数据版本、模型版本、配置版本、镜像版本和实验版本。
- 流水线：数据准备、训练、评估、打包、注册、部署、验证和回滚。
- 模型仓库：模型元数据、依赖、许可证、评估指标、来源和血缘。
- 发布策略：蓝绿、灰度、金丝雀、自动扩缩容、回滚和资源预热。
- 质量门禁：离线评估、回归集、性能基准、安全测试和上线审批。
- 平台 API：任务提交、队列查询、日志查看、指标查询、模型发布和权限控制。

**验收标准：**

- 训练任务可以通过配置提交，不依赖手工登录节点执行命令。
- 模型从训练产物到线上服务有可追溯的自动化流程。
- 失败任务能自动保留日志、指标、Checkpoint 和失败原因。

### I. 可观测性、安全与可靠性

**学习目标：** 能让集群“看得见、查得清、恢复快、风险可控”。

**必须掌握：**

- 指标：Prometheus、Grafana、DCGM Exporter、Node Exporter、Kube State Metrics。
- 日志：容器日志、节点日志、GPU Xid、NCCL、训练框架和网关访问日志。
- 追踪：请求链路、模型路由、排队时间、推理阶段和外部依赖。
- SLO：可用性、成功率、延迟、吞吐、GPU 利用率、作业等待时间和恢复时间。
- 安全：RBAC、NetworkPolicy、Secret、镜像扫描、最小权限、租户隔离和审计。
- 可靠性：备份、恢复、故障演练、容量预警、节点下线和升级策略。

**验收标准：**

- 从一个告警出发，能定位到节点、Pod、容器、GPU、网络或模型服务。
- 能建立 GPU 利用率、任务排队和模型服务延迟的统一看板。
- 能在不影响其他租户的情况下隔离故障并完成恢复。

---

## 4. 推荐学习顺序

### 阶段 0：建立全局认知

先理解模型、GPU、网络、存储、容器、调度和服务之间的关系。重点不是背命令，而是建立“请求/数据/模型/资源”的完整链路。

**输出物：** 画出一套从用户请求到 GPU 推理结果的数据流和资源流。

### 阶段 1：Linux + 网络 + 容器

学习 Linux 系统管理、TCP/IP、磁盘、Docker、containerd，并完成单机容器服务部署。

**实战项目：** 在一台 GPU 服务器上部署 Ollama 或 llama.cpp，完成模型导入、API 调用、日志查看和重启恢复。

### 阶段 2：CUDA + GPU + Kubernetes

掌握 GPU 驱动、CUDA、NVIDIA Container Toolkit、Device Plugin、Kubernetes 基础和 GPU 调度。

**实战项目：** 建立 3 节点 GPU Kubernetes 集群，完成 GPU Pod、模型服务、PVC、Ingress、监控和节点故障验证。

### 阶段 3：调度、存储和可观测性

学习 Volcano/Kueue、配额、队列、优先级、NVMe、对象存储、Prometheus/Grafana 和 GPU 监控。

**实战项目：** 为训练、推理和交互式开发配置不同队列，比较公平调度、GPU 利用率和作业等待时间。

### 阶段 4：RDMA + 分布式训练

学习 NCCL、RDMA、RoCE/IB、DP/TP/PP/ZeRO，并跑通多节点训练。

**实战项目：** 对比 TCP 与 RDMA、单机与多机、不同 TP/PP/DP 配置的带宽、吞吐和扩展效率。

### 阶段 5：推理性能与服务平台

学习 vLLM 或 SGLang 的调度机制、KV Cache、连续批处理、量化、限流、扩缩容和多模型路由。

**实战项目：** 建立一个包含模型注册、部署、压测、灰度、监控和自动回滚的 LLM Serving 平台。

### 阶段 6：生产化与平台治理

学习 MLOps、多租户、安全、SLO、成本分析、容量规划、备份恢复和故障演练。

**实战项目：** 完成一套可审计的 AI 平台：用户提交任务、平台排队调度、自动执行、记录指标、产出模型并发布服务。

---

## 5. 按岗位选择重点

| 方向 | 必修分支 | 重点工具/技术 | 典型产出 |
| --- | --- | --- | --- |
| GPU 集群运维 | A、B、C、D、I | Linux、NVIDIA Driver、CUDA、K8s、Slurm、RDMA、Prometheus | 集群部署、故障处理、容量规划 |
| AI 平台工程 | A、C、H、I | Kubernetes、Helm、Kueue、Argo CD、API、RBAC | 训练/推理平台、租户和权限体系 |
| 分布式训练 Infra | B、D、E、F、I | NCCL、RDMA、DeepSpeed、Megatron、FSDP | 多节点训练、并行策略、性能优化 |
| LLM Serving Infra | B、C、G、H、I | vLLM、SGLang、TensorRT-LLM、网关、压测 | 高吞吐低延迟模型服务 |
| MLOps 工程 | A、C、E、G、H、I | MLflow、Kubeflow、Argo、Registry、CI/CD | 训练发布流水线、模型生命周期 |
| AI 应用工程 | E、G、H | RAG、Embedding、向量库、Agent、API | RAG/Agent 应用和评估体系 |

---

## 6. 当前已有资料对应关系

当前上级目录已有内容已经覆盖了 AI Infra 的一部分核心主题：

| 已有资料方向 | 对应技能树 | 下一步建议 |
| --- | --- | --- |
| NVIDIA GPU、GPU 对比、显存与模型能力边界 | B、E、G | 补充 CUDA、NUMA、拓扑和基准测试 |
| PCIe、NVMe、RoCE、RDMA | B、D、F | 补充 PFC/ECN、NCCL 和跨节点实测 |
| Kubernetes、GPU 调度、离线集群 | C、H、I | 补充 GPU Operator、Kueue、权限和可观测性 |
| Slurm、Kubeflow、NVIDIA AI Operations | C、F、H、I | 做一套统一的作业提交和资源治理实验 |
| 3D 并行、LoRA、量化、模型文件 | E、F、G | 用固定模型和固定 GPU 做性能对照实验 |
| Ollama、本地部署、RAG | E、G | 增加生产级网关、限流、压测和回滚 |
| K8s 中 RDMA Device Plugin | C、D、F | 验证 Pod 内 RDMA、NCCL 和网络故障场景 |

建议把现有资料重新归档为：

```text
01-linux-network-storage/
02-gpu-cuda-hardware/
03-container-kubernetes/
04-rdma-network/
05-ai-model-training/
06-distributed-training/
07-llm-serving/
08-mlops-observability/
09-labs-and-runbooks/
```

---

## 7. 最小实验室路线

如果资源有限，按下面的实验顺序即可搭建一条完整闭环：

1. **单机基础：** Linux + Docker + NVIDIA Container Toolkit + Ollama/llama.cpp。
2. **模型基础：** 下载模型、查看 `safetensors`、运行量化模型、比较显存和延迟。
3. **Kubernetes：** 单节点 K8s + Device Plugin + GPU Pod + Service。
4. **多节点平台：** 3 节点 K8s + GPU 调度 + PVC + Ingress + Prometheus/Grafana。
5. **训练任务：** PyTorch DDP + Job，增加 Checkpoint、失败重试和日志留存。
6. **调度治理：** Volcano 或 Kueue，增加队列、配额、优先级和抢占。
7. **网络优化：** TCP 与 RDMA benchmark，观察 NCCL 通信性能。
8. **推理压测：** 比较不同量化、并发、上下文长度和 batch 策略。
9. **平台闭环：** API 提交任务，自动排队、执行、评估、注册和发布。
10. **故障演练：** 模拟 GPU 掉卡、节点下线、网络丢包、存储满和服务超时。

每个实验都应保留四类结果：

```text
配置文件 + 执行命令 + 指标截图/数据 + 故障与结论
```

---

## 8. 能力等级与毕业标准

### L1：能运行

- 能启动容器、模型和 GPU Pod。
- 能看懂基本日志和监控。
- 能按照文档完成部署和复现。

### L2：能维护

- 能处理节点、GPU、容器、网络和存储常见故障。
- 能管理队列、配额、权限、镜像和模型版本。
- 能通过指标定位主要性能瓶颈。

### L3：能优化

- 能对 GPU、网络、存储、调度和模型服务做基准测试。
- 能选择 DP/TP/PP/ZeRO、量化、批处理和缓存策略。
- 能用数据解释优化前后的收益、代价和适用边界。

### L4：能设计

- 能设计多节点、多租户、可观测、可扩展的 AI 平台。
- 能完成容量规划、成本分析、SLO、容灾和安全设计。
- 能将平台能力封装成稳定的 API、流程和运维手册。

### 推荐毕业项目

建设一套小型 AI Infra 平台，至少包含：

- GPU 节点注册、健康检查和资源发现。
- 训练任务队列、配额、优先级和失败重试。
- 推理服务部署、压测、扩缩容和灰度发布。
- 模型、镜像、数据和实验结果的版本管理。
- GPU、节点、网络、作业和服务的统一监控。
- 一份故障手册，覆盖 GPU、NCCL、RDMA、Kubernetes、存储和模型服务。

完成这个项目后，基本具备从“会部署模型”进阶到“能建设和运营 AI 基础设施”的能力。

---

## 9. 学习时的判断原则

1. **先掌握数据路径，再记产品名。** 先弄清数据从磁盘到 CPU、GPU、网络和服务的路径，再学习具体组件。
2. **先测量，再优化。** 任何“优化”都要有基线、指标、变化和结论。
3. **先单机，再多机。** 先跑通单 GPU、单节点多 GPU，再进入跨节点分布式系统。
4. **区分训练和推理。** 两者对显存、网络、调度、延迟和可靠性的要求不同。
5. **把实验变成资产。** 保留配置、脚本、指标、日志、故障原因和复盘结论。
6. **以生产问题组织学习。** 优先解决资源利用率、任务排队、服务延迟、故障定位和成本问题。

