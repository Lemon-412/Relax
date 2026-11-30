# fix(megatron): release the HC pre-MLP norm manager after use

Qwen38 Flash Next 的 HC 层在 MLP 前保存了聚合输入。post-MLP 完成最后一次 offload 调用后即可解除这条引用。32 卡满长 1M 对照中，稳态峰值从 230.76 降到 163.52 GiB，六次更新的 LM loss、MTP raw CE 和梯度范数逐步一致。

Release the HC layer’s pre-MLP norm manager after its final offload call. On 32 GPUs with full-length 1M inputs, peak allocated memory fell from 230.76 to 163.52 GiB. LM loss, MTP raw CE and gradient norm matched on all six updates.

## What

在 Megatron 的 `HyperConnectionTransformerLayer` 中，`group_offload` 返回后将层上的 `mlp_norm_manager` 置空。普通前向在这里完成最后一次 offload 调用。MoE router 的部分 CUDA Graph 在 replay 时可以再次进入同一段 post-MLP，此时只在 manager 存在时调用它。普通 Transformer 层在对应位置已有相同处理。

## Why

每层先把多条 HC residual stream 聚合成单条 MLP 输入，再构造 `FineGrainedActivationOffloadingInterface`。它的构造函数会把输入存进 `.tensor`，关闭 activation offload 时也如此。MLP 结束后，`group_offload` 消费的是 post-MLP 输出，层上的 manager 却仍指向之前的聚合输入。原实现一直保留该引用，直到同一层下次执行 MLP 前向并覆盖字段。

开启整层重算时，一次 microbatch 会执行初次前向、反向中的前向重放和梯度计算。重放打开 autograd，聚合输入上的 `grad_fn` 可以连到重算块的输入叶子。叶子的梯度累积后也由它持有。若这些对象活到下一波前向，新的临时张量开始分配时，上一波仍占用显存。峰值取决于两批分配在时间上重叠了多少。

## How

图中实线表示强引用。两侧都把 post-MLP 输出传给后续计算。修改只切断层字段到 manager 的引用，autograd 依照反向计算的需要持有和释放它保存的张量。

```mermaid
flowchart TB
  subgraph old["改动前 · post-MLP 返回后"]
    L["HC 层"] --> M["mlp_norm_manager"]
    M --> A["单流 pre-MLP 聚合输入"]
    A --> G["重放时的 grad_fn"]
    G --> X["checkpoint 输入叶子"]
    X --> D["累积的输入梯度"]
  end
  subgraph new["改动后 · post-MLP 返回后"]
    K["HC 层"] --> N["mlp_norm_manager = None"]
    B["反向计算"] --> S["autograd 保存的张量"]
  end
```

### 128K 的单层生命周期

在 32 卡满长 128K 文本训练中，固定 TP1/PP1/CP4/EP8、GBS64/MBS1、48 层、MTP1，每两层整块重算，每步 8 个 microbatch。跟踪 rank 0 第 2 层的 manager、聚合输入和重算输入叶子，按设备地址与分配代次配对 allocator 的 alloc 和 free_completed 事件。下文时间从更新 2 的训练入口算起。

下图取第 2 层最后一个 microbatch。横条从底层 storage 分配开始，到 allocator 记录 free_completed 为止。黑色菱形标出 manager 对象销毁。两次运行各自以本层最后一波前向的 post-MLP 入口为横轴零点。

![第 2 层前向、反向重放和跨更新的 storage 生命周期](https://raw.githubusercontent.com/Lemon-412/Relax/fd7c2361f0be4fdad0d7c3d462d3215c29b22e43/PR_docs/hc-memory/128k-layer2-storage-lifetime.png)

| 第 2 层跟踪对象 | 实际大小 | 改动前分配 → 释放（秒） | 改动后分配 → 释放（秒） |
| --- | ---: | ---: | ---: |
| 初次前向的聚合输入 | 160 MiB | 50.018 → 56.857 | 49.860 → 49.865 |
| 反向重放的聚合输入 | 160 MiB | 56.856 → 60.632 | 56.731 → 56.744 |
| checkpoint 输入叶子的 storage | 640 MiB | 49.929 → 60.632 | 49.777 → 56.767 |
| 输入叶子的梯度 | 640 MiB | 56.887 → 60.632 | 56.765 → 56.767 |

表中秒数均从各次运行更新 2 的训练入口算起。单流聚合输入为 BF16 的 `[32768, 1, 2560]`，四流输入及其梯度均为 BF16 的 `[32768, 1, 10240]`。[逐对象事件数据](https://raw.githubusercontent.com/Lemon-412/Relax/fd7c2361f0be4fdad0d7c3d462d3215c29b22e43/PR_docs/hc-memory/128k-hc-lifetimes.csv)

改动前，初次前向的聚合输入一直活到反向重放覆盖字段。重放留下的新 manager 又跨过更新 2 的结束时刻（57.517 秒）。进入更新 3，第 2 层重建 manager 时（60.630 秒），上一轮的聚合输入、checkpoint 输入及其梯度才相继可回收。仅这三个实际地址就保留了 1440 MiB。改动后，重放在 56.736 秒释放 manager，autograd 随后用完聚合输入、四流输入及其梯度。最后一块 storage 在 56.767 秒释放，早于这次反向结束的 56.945 秒。

![更新 2 的 rank 0 allocator 时间线，叠加八个 microbatch 的前向和反向](https://raw.githubusercontent.com/Lemon-412/Relax/fd7c2361f0be4fdad0d7c3d462d3215c29b22e43/PR_docs/hc-memory/128k-allocator-timeline.png)

图中的蓝底和米色背景分别对应真实 GPU 前向和反向区间。两次峰值都落在第八波反向，rank 0 的 peak allocated 从 **152.97 降至 119.29 GiB（−33.69 GiB）**，步末 allocated 从 **115.54 降至 70.83 GiB（−44.71 GiB）**。改动前，多层上一波留下的存储会与当前反向的临时分配共存。释放引用改变了两者的重叠，峰值出现在反向中的别处，步末降幅因此不能直接当成峰值降幅。图中每版更新 2 都记录了 526,422 条 allocator 事件，未触及 600,000 条上限。按分配和释放事件重建的峰值与 PyTorch 计数器一致，层边界处核对误差小于 0.00005 GiB。[保留每 50 ms 极值的曲线数据](https://raw.githubusercontent.com/Lemon-412/Relax/fd7c2361f0be4fdad0d7c3d462d3215c29b22e43/PR_docs/hc-memory/128k-allocator-timeline.csv)

两次 128K 短跑均完成四次更新。每步的 token/mask 摘要、LM loss、MTP raw CE、梯度范数和各参数组学习率逐项相同。128K 采集包含事件记录开销，吞吐取下方独立的 1M 对照。

## Testing

### 满长 1M 的整步峰值与训练结果

固定 32 卡、TP1/PP1/CP16/EP8、GBS32、MoK BF16 和 Adam，每步 16 个 microbatch。两次短跑逐步核对输入与监督 mask 的摘要。六步的 LM loss、MTP raw CE、梯度范数和学习率均一致。下表的稳态窗口为更新 3–5，共 100,663,296 个输入 tokens。

| 指标 | 改动前 | 改动后 |
| --- | ---: | ---: |
| 更新 1 结束后 rank 0 的 allocated | 160.01 GiB | 71.12 GiB |
| 稳态窗口内 32 卡最高 peak allocated | 230.76 GiB | 163.52 GiB |
| 稳态窗口内 32 卡 allocator 重试次数之和 | 178 | 0 |
| 整步吞吐（tokens/s/卡） | 2847.69 | 3263.07 |
| 端到端 MFU | 6.190% | 7.093% |

![六次更新逐步的最高已分配显存与累计分配重试](https://raw.githubusercontent.com/Lemon-412/Relax/7df6aa14a1eff6759012e3021f7b062c677b2993/PR_docs/hc-memory/1m-step-peaks.png)

步末 rank 0 少占 88.89 GiB，全卡稳态峰值下降 67.24 GiB。它们对应不同的采样时刻和 rank。吞吐提升 14.59% 来自这组接近显存上限且曾出现重试的 1M 运行。[逐步数据](https://raw.githubusercontent.com/Lemon-412/Relax/7df6aa14a1eff6759012e3021f7b062c677b2993/PR_docs/hc-memory/1m-step-peaks.csv)

满长 1M 的更新 2 另有 GPU compute stream 的 forward/backward 区间。按同一台机器的时钟叠加 rank 0 设备上的 NVML 样本，每版各有 21 个采样点。背景色覆盖 16 波前反向，点表示整张卡实际在用的物理显存，包含 allocator 缓存。单个 tensor 的释放时刻需要由上面的 128K allocator 事件给出。

![1M 更新 2 的前反向区间与物理显存采样](https://raw.githubusercontent.com/Lemon-412/Relax/7df6aa14a1eff6759012e3021f7b062c677b2993/PR_docs/hc-memory/1m-forward-backward-nvml.png)

### 代码验证

从镜像固定的 Megatron 和 Bridge 源码按构建顺序应用 common、cu13 和 blackwell 补丁，核对运行时的唯一差异。CPU 对照使用同一版本的 manager 和 post-MLP 方法，在两组 checkpoint 上执行两次更新。12 组输出与梯度逐项相等。反向结束并回收临时对象后，仍存活的重放输入叶子由 2 个降至 0 个，仍挂在层上的 manager 由 4 个降至 0 个。额外使用固定版本的 HC 层方法，在 CPU 上连续执行两次 post-MLP。第一次调用后聚合输入的弱引用失效，第二次在 manager 为空时返回相同的输出，反传两次所得梯度逐项正确。此回归用例在修改前因聚合输入仍存活而失败，在修改后通过。最终提交通过全仓 16 项 pre-commit 检查。

两组 GPU 对照均使用 MoK BF16 和整层重算。连续 router replay 覆盖的是 CPU 上的 post-MLP 调用边界，完整 CUDA Graph replay 和开启细粒度 activation offload 的端到端训练仍缺实测。

[参考 PR #716](https://github.com/redai-studio/Relax/pull/716)

## Type of Change

- [x] 缺陷修复
- [x] 显存优化
