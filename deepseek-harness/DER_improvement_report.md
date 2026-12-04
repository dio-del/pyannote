# DER 优化分析报告

> 数据来源：本仓库 `test_result/` 中已有的 4 组 baseline（各 20 个文件），复算脚本在会话工作区：`der_diag.py` / `summarize_diag.py` / `der_diagnosis.csv`。
> 评分口径：`pyannote.metrics.DiarizationErrorRate`，collar = 0，重叠语音计入评分，逐文件匈牙利匹配。

---

## 1. 结论速览

1. **聚类确实是主要问题，但只占一半左右。** AISHELL-4 上 11.30% 的 DER 里，混淆（聚类错）3.57 点；AliMeeting far 上 23.38% 里混淆 9.27 点，且几乎全部集中在 **说话人数估错** 的 3 个文件（这 3 个文件 DER 高达 47%）。
2. **换 `community-1` 零成本、收益集中在 AliMeeting**：far 测试集 23.38% → 19.76%（混淆 9.27 → 5.64），说话人数 20/20 全对；AISHELL-4 基本不变（11.30 → 11.21），个别文件变好、个别变差。
3. **剩下的误差大头不是聚类，而是边界、重叠和 VAD/分割**：
   - 加 0.25 s 宽容度，AISHELL DER 降 3.6 点、AliMeeting 降 4.3 点 → 边界附近误差占比很大；
   - 不计重叠区域，AliMeeting DER 降 5.8 点（该集 16.2% 的语音是重叠的）；
   - 即使聚类完全正确，AISHELL 也只能到 **7.73%**、AliMeeting 到 **14.12%**（这就是当前前端的上限）。
4. 所以路线应该是：**先换聚类拿到 3–4 点，再补边界/重叠/VAD，最后再考虑换端到端模型**。MOSS 那种端到端方案的优势很可能正是「人数估计 + 重叠建模」，这也是为什么它效果好但慢。

---

## 2. 现状测量

| 测试集 | DER | MISS | FA | CONF | 无混淆上限 | collar 0.25 | collar 0.5 | 不计重叠 | 重叠占比 | 人数全对 |
|---|---|---|---|---|---|---|---|---|---|---|
| AISHELL-4 / 3.1 | 11.30 | 3.79 | 3.93 | 3.57 | 7.73 | 7.67 | 5.88 | 9.05 | 4.7% | 45% (9/20) |
| AISHELL-4 / community-1 | 11.21 | 3.79 | 3.93 | 3.49 | 7.73 | 7.62 | 5.86 | 9.04 | 4.7% | 65% (13/20) |
| AliMeeting far / 3.1 | 23.38 | 9.80 | 4.32 | 9.27 | 14.12 | 19.10 | 16.58 | 17.54 | 16.2% | 80% (16/20) |
| AliMeeting far / community-1 | 19.76 | 9.80 | 4.32 | 5.64 | 14.12 | 15.14 | 12.38 | 13.18 | 16.2% | 100% (20/20) |

「无混淆上限」= MISS + FA，即假设聚类 100% 正确时的 DER，是纯前端（VAD + 分割）决定的天花板。

### 2.1 按说话人数误差分组

| 测试集 | 分组 | 文件数 | DER | MISS | FA | CONF |
|---|---|---|---|---|---|---|
| AISHELL / 3.1 | 少判 (h<r) | 3 | 11.26 | 2.61 | 3.39 | 5.26 |
| AISHELL / 3.1 | 正好 (h=r) | 9 | 10.62 | 3.26 | 4.53 | 2.84 |
| AISHELL / 3.1 | 多判 (h>r) | 8 | 12.02 | 4.79 | 3.51 | 3.73 |
| Ali / 3.1 | 少判 | 3 | **46.96** | 14.87 | 3.69 | **28.39** |
| Ali / 3.1 | 正好 | 16 | 18.38 | 8.72 | 4.38 | 5.28 |
| Ali / 3.1 | 多判 | 1 | 23.44 | 9.95 | 5.57 | 7.92 |
| Ali / community-1 | 正好 | 20 | 19.76 | 9.80 | 4.32 | 5.64 |

**读法**：AliMeeting 的「少判」3 个文件贡献了绝大部分混淆，把人数修对就把 23.38 拉到 ~19，community-1 实测正好落在这个位置。AISHELL 则是「多判」8 个文件，但多判的代价比少判小得多（12.02 vs 10.62）。

### 2.2 最差的几个文件

| 测试集 | 文件 | 人数 ref→hyp | DER | CONF | MISS | FA | 重叠% |
|---|---|---|---|---|---|---|---|
| Ali / 3.1 | R8008_M8016_MS808 | 3→2 | 49.40 | 36.43 | 7.67 | 5.30 | 9.8 |
| Ali / 3.1 | R8002_M8003_MS803 | 4→2 | 48.66 | 28.67 | 16.42 | 3.57 | 23.2 |
| Ali / 3.1 | R8005_M8007_MS806 | 4→3 | 44.02 | 23.27 | 17.94 | 2.82 | 28.5 |
| Ali / 3.1 | R8005_M8009_MS802 | 4→4 | 34.07 | 9.90 | 20.87 | 3.29 | 33.7 |
| Ali / 3.1 | R8004_M8006_MS805 | 4→4 | 33.46 | 9.26 | 21.32 | 2.87 | 31.4 |
| Ali / 3.1 | R8006_M8012_MS803 | 4→4 | 27.31 | 8.98 | 8.15 | **10.18** | 21.7 |
| AISHELL / 3.1 | M_R003S04C01 | 6→6 | 18.86 | 4.90 | 2.77 | **11.19** | 8.2 |
| AISHELL / 3.1 | L_R003S03C02 | 6→9 | 17.09 | 7.15 | 6.55 | 3.40 | 10.8 |

注意两类「非聚类」问题：
- **MISS 20%+**（Ali 的几个 4 人会议）：远场低信噪比，分割直接漏人；
- **FA 10%+**（M8006、M_R003S04C01）：噪声/音乐/串音被当成语音，纯 VAD/降噪问题。

### 2.3 community-1 到底改了什么

MISS 与 FA 在 3.1 和 community-1 之间**几乎逐位相同**（如 1651.42 vs 1651.47 秒），只有混淆在变。说明 community-1 换的是聚类/人数估计，前端分割完全一样。这既解释了它为什么在 AliMeeting 上大赢、在 AISHELL 上持平，也说明**想再往下走必须动前端**。

逐文件对比（3.1 → community-1）：

| 文件 | 3.1 | community-1 | 变化 |
|---|---|---|---|
| Ali R8008_M8016 | 3→2, 49.40 | 3→3, 17.14 | −32.3 |
| Ali R8002_M8003 | 4→2, 48.66 | 4→4, 27.35 | −21.3 |
| Ali R8005_M8007 | 4→3, 44.02 | 4→4, 31.56 | −12.5 |
| AISHELL L_R004S06C01 | 7→6, 9.84 | 7→7, 4.00 | −5.8 |
| AISHELL L_R003S03C02 | 6→9, 17.09 | 6→6, 14.80 | −2.3 |
| AISHELL L_R003S01C02 | 6→7, 14.92 | 6→5, 16.72 | **+1.8（变差）** |

---

## 3. 误差归因（我的判断）

按可优化空间从大到小：

| 损失项 | AISHELL-4 | AliMeeting far | 性质 |
|---|---|---|---|
| 聚类 / 人数估计 | 3.6 点（上限） | 9.3 点（上限，community-1 已拿回 3.6） | 算法问题，成本低 |
| 边界精度 | ~3.6 点（collar 0.25 消失的部分） | ~4.3 点 | 分段后处理 / 前处理 |
| 重叠语音 | ~2.3 点 | ~5.8 点 | 模型能力 + 后处理 |
| VAD 误报 / 漏检 | FA 3.9（部分文件 8–11） | FA 4.3、MISS 9.8 | 降噪 + VAD |

> 三项不能直接相加（collar 与不计重叠有重叠），但量级关系成立：**前端（VAD+分割+边界）在两个集上都是 7.7 / 14.1 的硬下限**，只调聚类到不了更低。

---

## 4. 改进路线（按 ROI 排序）

### P0：换聚类后端（1 天内可上线，已验证收益）

- **直接用 `pyannote/speaker-diarization-community-1`**：本仓库已有，RTF 与 3.1 持平（0.0292 vs 0.0297），AliMeeting far 实测 **−3.6 点**，AISHELL 持平。官方 benchmark 也是 AISHELL-4 12.2 → 11.7（[pyannote community-1](https://huggingface.co/pyannote-community/speaker-diarization-community-1)）。
- 注意它**不是全面更好**：AISHELL 有文件从 6→7 变 6→5、DER 反而 +1.8。如果生产数据说话人数波动大，建议按「自动估计人数 + 置信度」做模型选择，而不是无脑切换。

### P1：把聚类从「换模型」升级为「换方法」

现在 community-1 之后剩下的混淆（AISHELL 3.49、Ali 5.64）主要在：

1. **人数估计**：用 eigengap / NME-SC / 最小簇约束，而不是单一阈值 AHC；或先做超聚再合并。
2. **打分函数**：现在用余弦相似度 + AHC。换成 **VBx**（贝叶斯 HMM + PLDA）在 AMI/CALLHOME/DIHARD 上都稳定优于 AHC（[VBx 论文](https://dihardchallenge.github.io/dihard3workshop/slide/Bayesian%20HMM%20clustering%20in%20speaker%20diarization.pdf)）。
3. **嵌入模型**：现在 `wespeaker-voxceleb-resnet34-LM`。可换 ReDimNet / ECAPA-TDNN / WavLM-large 微调（[WavLM 方案在 AMI、AISHELL-4 上 SOTA](https://ieeexplore.ieee.org/abstract/document/10889475)），并加 AS-norm 分数归一化。
4. **只在不重叠区间提嵌入**，短 turn（<0.5 s）不参与质心、只做标签继承——`merge_clusters.py` 已是这个思路，但还没跑过实验。

> 预期：AISHELL 从 11.3 → 8.5–9.5；Ali 从 19.8 → 16–18。需要重跑推理，每个集合约 20 分钟/方案。

### P2：边界精修（收益可能被低估）

`collar 0.25` 就让 AISHELL 掉 3.6 点，说明现有很多 turn 的起止点偏了 0.1–0.25 s。三个阶段都能做：

- **后处理**：按能量/VAD 把每个 turn 的两端重新对齐（类似 `experiments/vad_filter.py --mode trim`，但用更细的能量门限）；
- **分割参数**：`segmentation-3.0` 的 step/window 调小，或改用 `community-1` 的更细分辨率；
- **HMM 平滑**：在帧级后验上做 Viterbi 平滑，减少碎片。

> 预期：0.5–2 点，取决于生产数据的静音比例；成本低（纯后处理，秒级）。

### P3：重叠语音

AliMeeting 有 16.2% 的语音重叠，不计重叠能降 5.8 点。可选：

- **重叠区域单独处理**：用 powerset 输出检测重叠帧，对重叠段用双说话人约束重新分配；
- **TS-VAD / 目标说话人提取**（MossFormer2、TF-GridNet）把重叠拆开再重聚类；
- **端到端带重叠建模**：Sortformer（streaming，AliMeeting far 15.6% DER，[nvidia/diar_streaming_sortformer_4spk-v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)）、DiariZen（WavLM，AMI/AISHELL-4/AliMeeting 训练，[BUT-FIT/diarizen](https://huggingface.co/BUT-FIT/diarizen-meeting-base)）。

> 注意：这类模型对「说话人数上限」敏感（Sortformer 固定 4 人），且是另一个技术栈；如果生产场景人数 ≤4 会是很划算的替换，否则要自己做 speaker cache/扩展。

### P4：VAD 与降噪（专治 FA/MISS 极端文件）

个别文件 FA 10%+、MISS 20%+，属于信噪比问题而不是聚类：

- 前置降噪（FRCRN / GTCRN / MossFormer2-SE）后再跑 diarization；
- 换 VAD（silero-vad 对比 pyannote VAD），或对低能量区做二次判定；
- 对长静音/音乐段做硬过滤。

> 预期：FA 从 4 降到 2–3，MISS 在远场文件上降 2–4 点；成本中等（要试 2–3 个降噪模型）。

### P5：关于 MOSS

如果 MOSS 是端到端/token-based 方案，它能同时解决「人数估计 + 重叠」，所以比 pipeline 好是合理的。不建议直接放弃，可以考虑：

1. **只借它的说话人数**：MOSS 跑离线得到人数先验，喂给轻量聚类，成本极低；
2. **蒸馏**：用它给 AISHELL-4/AliMeeting 打 teacher 标签，蒸馏到小模型；
3. **分块推理**：MOSS 慢可能因为整段 attention，按会议分块 + 重叠拼接，RTF 可以降一个量级。

---

## 5. 建议的实验顺序（可并行验证）

| 编号 | 内容 | 成本 | 预期 |
|---|---|---|---|
| E1 | community-1 全量两集 | 已做（复用现有结果） | Ali −3.6，AISHELL 持平 |
| E2 | `merge_clusters.py` 阈值 0.7/0.8/0.9 扫 community-1 输出 | GPU 约 5–10 分钟/集 × 3 档 | AISHELL 上修「多判」8 个文件，约 −0.5~1 |
| E3 | `vad_filter.py --mode trim` 细粒度边界重对齐 | GPU 约 2–5 分钟/集 | 0.5–2 点 |
| E4 | 换嵌入模型（ReDimNet/ECAPA）+ 只取不重叠段，重聚类 | 20 分钟/集 | 1–2 点 |
| E5 | VBx 重聚类（基于现有分割输出） | 1–2 天开发 | Ali 2–3 点 |

E2/E3 可以立刻在现有 RTTM 上并行跑，不需要 GPU 重推理；E4/E5 要重跑。建议先做 E2/E3 验证「后处理能拿多少」，再决定是否投入 E4/E5。

---

## 6. 评估流程本身也要改

现在的 `score_results.py` 只有 collar=0 一档、没有人数准确率指标，容易把「边界抖动」和「聚类错」混在一起。建议加三个诊断指标（都是分钟级改动）：

1. `collar=0.25` 的 DER（边界灵敏度）；
2. 人数准确率 / 平均人数误差；
3. `skip_overlap` 的 DER（重叠灵敏度）。

本次报告的三张表就是用这三个指标算出来的，验证了它们对定位问题的价值。

---

## 7. 复现

```bash
# 误差归因（逐文件 + 汇总）
python der_diag.py C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote --out der_diagnosis.csv
python summarize_diag.py
```

产物：`der_diagnosis.csv`（100 行，含每个文件的 DER 分解、人数、纯度、collar/重叠灵敏度）。
