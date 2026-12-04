# E2 / E3 实验结果（2026-12-04 会话）

> 承接 `HANDOFF.md` 第 4 节的 E2（`merge_clusters.py` 阈值扫描）与 E3（`vad_filter.py` 边界重对齐）。
> 评分口径与既有基线一致：`pyannote.metrics.DiarizationErrorRate(collar=0, skip_overlap=False)`，
> 逐文件匈牙利映射，重叠语音计入评分。
> 原始产物：`experiments/output/merge/`、`experiments/output/merge_absorb/`、
> `deepseek-harness/vad_sweep_*.csv`、`sweep_e3_*.csv`、`oracle_probe.csv`、`uniform_shift_sweep.csv`。

---

## 0. 结论速览

| 实验 | 预期（handoff） | 实测 | 判定 |
|---|---|---|---|
| E2 阈值合并，AISHELL-4 | −0.5 ~ −1.0 | **−0.08**（community-1）/ **−0.13**（3.1） | 无效（量级太小） |
| E2 阈值合并，AliMeeting far | 未预期 | **+0.41 ~ +13.2**（越合并越差） | 有害 |
| E3 边界重对齐 | −0.5 ~ −2.0 | **0.00 ± 0.02**（能量 32 个变体 + VAD 21 个变体 × 3 个阈值，两个数据集） | 实测为 0 |
| E3 的理论上限（oracle） | — | **−2.21**（AISHELL）/ **−1.62**（Ali） | 存在但拿不到 |

三条硬证据：

1. **合并只能救“确定过分割”，且收益极小。** AISHELL 上 0.7 是唯一有效阈值，只让 1–3 个文件人数变对，CONF 3.49→3.41（community-1）/ 3.57→3.44（3.1），MISS/FA 一位不变。AliMeeting 上 0.7 直接把多个 4 人会议并成 1 人（CONF 5.64→18.84，DER 19.76→32.96）。
2. **边界误差不是“偏移”，是“方差 + 噪声”。** 每个 turn 平均多出 0.20 s（AISHELL）/ 0.13 s（Ali）不在参考语音里的时间（FA 总时长 ÷ turn 数），但均匀收缩/扩展的最优点就是 0（−0.04 s 使 AISHELL 11.21→11.52），说明不存在系统偏置。
3. **能量门限在原理上就不可行。** AISHELL 假警报帧能量 p50 = −50.1 dB，而语音帧 p50 = −42.5 dB、p5 = −52.5 dB；同时语音帧数量是假警报帧的 **43 倍**。任何全局 dB 阈值 t 的收益 `removed_FA(t) − removed_speech(t)` 在全部 60 个取值上都不为正（Ali 更是没有任何正值）。逐 turn 自适应阈值也只能在“不动”与“过裁 10 个点 MISS”之间选。

→ **E2/E3 这条路已经走完，后处理最高只能拿到 0.1 点量级；要再往下必须动前端/聚类后端（E4/E5），并且需要先把 pipeline 的帧级后验存下来。**

---

## 1. 环境与方法

- 仓库 `.venv`（Python 3.13.12，torch 2.15.0+cu134，RTX 4060 Laptop，CUDA 可用）。
- **`uv run` 在本机会失败**：DSH 沙箱不允许写 `C:\Users\xuptd\AppData\Local\uv\cache`（`os error 5`）。本次全部改用 `.\.venv\Scripts\python.exe <script>`，与 `uv run` 等价（`.venv` 已 sync）。若要在沙箱内继续用 `uv`，需设 `UV_CACHE_DIR` 到仓库内目录。
- **`pyannote/voice-activity-detection` 不可用**：本机没有 HF token，该仓库是 gated（`GatedRepoError 401`）。因此 E3 的 VAD 后端改用**已缓存**的 `pyannote/segmentation-3.0`：`Inference(..., pre_aggregation_hook=max-over-classes)` 得到 10 ms 语音分数，再用 `Binarize(onset=t, offset=t)` 生成语音区间（与官方 `VoiceActivityDetection` pipeline 内部做法一致，只是阈值可调）。脚本：`deepseek-harness/vad_sweep.py`。
- 新增仓库脚本：
  - `experiments/boundary_refine.py` — 10 ms 能量门限的边界精修（`edge`/`trim`/`snap` 三种模式，逐 turn 自适应阈值）。
  - `experiments/merge_absorb.py` — 只允许“吸收小簇”的受约束合并（保护 Ali 那种“人数已对”的集合）。
- 复现命令见第 7 节。

---

## 2. E2：聚类合并阈值扫描

`merge_clusters.py`（wespeaker 质心 + 贪心余弦合并）跑 4 个输入 × 3 个阈值（0.7/0.8/0.9），
每个输入 20 个文件，单次约 200 s GPU。

### 2.1 主表

| 输入 | variant | DER | MISS | FA | CONF | 人数 对/多/少 |
|---|---|---|---|---|---|---|
| AISHELL-4 / community-1 | baseline | 11.21 | 3.79 | 3.93 | 3.49 | 13/4/3 |
| | merge 0.7 | **11.13** | 3.79 | 3.93 | 3.41 | 14/3/3 |
| | merge 0.8 | 11.21 | 3.79 | 3.93 | 3.49 | 13/4/3 |
| | merge 0.9 | 11.21 | 3.79 | 3.93 | 3.49 | 13/4/3 |
| AISHELL-4 / 3.1 | baseline | 11.30 | 3.79 | 3.93 | 3.57 | 9/8/3 |
| | merge 0.7 | **11.16** | 3.79 | 3.93 | 3.44 | 12/5/3 |
| | merge 0.8 | 11.28 | 3.79 | 3.93 | 3.55 | 10/7/3 |
| | merge 0.9 | 11.30 | 3.79 | 3.93 | 3.57 | 9/8/3 |
| AliMeeting far / community-1 | baseline | 19.76 | 9.80 | 4.32 | 5.64 | 20/0/0 |
| | merge 0.7 | 32.96 | 9.80 | 4.32 | 18.84 | 13/0/7 |
| | merge 0.8 | 24.89 | 9.80 | 4.32 | 10.77 | 16/0/4 |
| | merge 0.9 | 20.17 | 9.80 | 4.32 | 6.05 | 19/0/1 |
| AliMeeting far / 3.1 | baseline | 23.38 | 9.80 | 4.32 | 9.27 | 16/1/3 |
| | merge 0.7 | 34.37 | 9.80 | 4.32 | 20.25 | 12/0/8 |
| | merge 0.8 | 26.58 | 9.80 | 4.32 | 12.46 | 15/0/5 |
| | merge 0.9 | 23.38 | 9.80 | 4.32 | 9.27 | 16/1/3 |

（“人数”= 假设人数等于/多于/少于参考的文件数；`merge_clusters` 只合并不拆分，所以“少判”只会变多。）
基线精确值：AISHELL-4/community-1 = 11.211，AISHELL-4/3.1 = 11.296（表中四舍五入到两位）。

### 2.2 逐文件（只列变化 > 0.01 的）

- AISHELL-4 / 3.1，thr 0.7：L_R003S03C02 17.09→15.53，S_R003S03C01 10.89→10.32，S_R004S01C01 6.37→5.92，M_R003S01C01 13.00→12.69，S_R003S04C01 15.56→15.26，**L_R004S03C01 12.25→12.93（变差）**。
- AISHELL-4 / community-1，thr 0.7：L_R003S04C02 14.93→13.21（7→6 人），其它文件不变。
- Ali / community-1，thr 0.9：R8002_M8003_MS803 27.35→34.47（4→3 人，变差）。

### 2.3 为什么失败

1. **相似度分布不可分。** Ali 上阈值 0.9 只触发 1 次合并却仍 +0.41；阈值 0.7 触发 7 个文件“人数变少”，其中 3 个文件 4→1。说明远场同房间不同说话人的质心余弦大量落在 0.7–0.9，而 AISHELL 真正需要合并的过分割簇相似度 < 0.7。**一个阈值不可能同时适配两个语料**，这解释了为什么 handoff 里“阈值 0.8”的设想在 Ali 上必然出事。
2. **受约束合并也救不了。** 新增的 `merge_absorb.py`（仅当较小簇 ≤ 20% 语音权重时才允许合并）在 thr 0.6 上：

| 输入 | baseline | merge_absorb 0.6 / abs 0.2 | CONF |
|---|---|---|---|
| AISHELL-4 / 3.1 | 11.30 | **12.81** | 3.57 → 5.08 |
| AliMeeting far / community-1 | 19.76 | **22.57** | 5.64 → 8.45 |

   20 个文件里 13 个被合并（多数 6→5、7→5）。原因是 5–9 人的会议里每个真实说话人本来就只占 10–20%，`absorb-share=0.2` 形同虚设，而 0.6 的相似度会把**不同**说话人配成对。理论上收紧到 8% 能挡住误合并，但同时也会挡住真正的过分割修复（真实说话人也占 10–20%），所以这条路没有可用的中间点。
3. **可优化的量本来就只有 0.1 点。** community-1 已经 13/20 文件人数全对，剩下 4 个“多判”文件的多余簇只占很小语音量；0.7 修好 1 个文件只值 0.08 点。handoff 里“约 −0.5~1”的预期高估了可用空间。

---

## 3. E3：边界精修

### 3.1 先量上限：用参考语音活动做 oracle trim

`deepseek-harness/oracle_probe.py`（纯 RTTM 运算，不碰音频）。把假设 turn 与参考语音支撑集（所有参考 turn 的并集）求交，重写 RTTM 再打分：

| 测试集 | baseline | oracle trim | oracle snap | 只丢伪 turn | 只裁“支撑良好”的 turn |
|---|---|---|---|---|---|
| AISHELL-4 / community-1 | 11.21 | **9.00（−2.21）** | 10.01（−1.20） | 10.85（−0.36） | 9.37（−1.84） |
| AISHELL-4 / 3.1 | 11.30 | 9.09（−2.21） | 10.08（−1.21） | 10.94（−0.35） | 9.44（−1.85） |
| AliMeeting far / community-1 | 19.76 | 18.14（−1.62） | 19.02（−0.74） | 19.67（−0.10） | 18.25（−1.51） |
| AliMeeting far / 3.1 | 23.38 | 21.76（−1.62） | 22.66（−0.72） | 23.30（−0.08） | 21.86（−1.53） |

读法：收益几乎全部来自**把本来正确的 turn 的尾巴裁掉**（trim-good −1.84/−1.51），而不是丢掉伪 turn（−0.36/−0.10）。所以 E3 要做的事就是“把每个 turn 卡到真实语音边界”——问题是真实边界从哪来。

### 3.2 为什么能量门限做不到（关键证据）

`deepseek-harness/energy_separability.py`：把每个 10 ms 帧按“在假设 turn 内 / 在参考语音内”分成三类，统计能量分布，并枚举全局阈值 t 的收益 `removed_FA(t) − removed_speech(t)`（裁掉正确语音会等量变成 MISS）。

| 测试集 | 类 | 帧数 | p5 | p50 | p95 |
|---|---|---|---|---|---|
| AISHELL-4 | speech | 4,065,307 | −52.5 | **−42.5** | −32.2 dB |
| | false alarm | 93,842 | −55.8 | **−50.1** | −37.4 dB |
| | missed | 78,797 | −57.7 | −50.8 | −45.2 dB |
| AliMeeting far | speech | 3,513,741 | −61.1 | **−43.5** | −26.3 dB |
| | false alarm | 70,885 | −66.8 | **−60.9** | −40.1 dB |
| | missed | 53,878 | −67.1 | −59.6 | −43.1 dB |

- 两类分布只差 ~8 dB（AISHELL）/ ~17 dB（Ali），但**重叠严重**：AISHELL 的语音 p5（−52.5）比假警报 p50（−50.1）还低。
- 更要命的是数量比：静音/低能量**语音**帧是假警报帧的 43 倍（AISHELL）/ 50 倍（Ali）。任何一刀切下来，裁掉的正确语音都多于裁掉的噪声。
- 枚举 t ∈ [−70, −10] dB（步长 1）：**AISHELL 与 Ali 的最优收益都是 0.00 点**（AISHELL 全部 ≤ 0；Ali 最好也只是 −0.10）。这条结论不依赖门限形式，只依赖“全局能量阈值”这一族。

→ 那 2 个点必须来自“知道这里不是这个人在说话”，而不是“这里声音小”。

### 3.3 能量精修实测（`experiments/boundary_refine.py` + `sweep_e3.py`）

32 个变体 × 20 文件（AISHELL-4 / community-1，一次解码多参数），逐 turn 自适应阈值 `min(noise20 + delta, median − margin)`：

| 变体 | DER | MISS | FA | CONF |
|---|---|---|---|---|
| baseline | 11.21 | 3.79 | 3.93 | 3.49 |
| edge，margin=20 dB（几乎不动作） | 11.21 | 3.79 | 3.93 | 3.49 |
| edge，margin=16 dB | 11.25 | 3.83 | 3.93 | 3.48 |
| edge，margin=12 dB | 11.47 | 4.12 | 3.87 | 3.47 |
| edge，margin=8 dB | 12.17 | 5.05 | 3.68 | 3.43 |
| trim，margin=8 dB，gap=0.08 | 17.41 | 10.94 | 3.21 | 3.27 |

规律：**保守设置 = 几乎不动（+0.002），激进设置 = 用 MISS 换 FA，净亏**。FA 最多只能压 0.7 点，MISS 同时涨 7 点。

### 3.4 VAD（segmentation-3.0）trim / drop 实测

`deepseek-harness/vad_sweep.py`：21 个变体 × 3 个后验阈值（0.3/0.5/0.7）× 20 文件，输入 = community-1 的 RTTM。AISHELL-4 结果：

| 阈值 | 变体 | DER | MISS | FA | CONF |
|---|---|---|---|---|---|
| — | baseline | 11.21 | 3.79 | 3.93 | 3.49 |
| 0.3 | trim pad 0.05 / 0.3 s 最短片段 | 11.21 | 4.04 | 3.80 | 3.37 |
| 0.3 | drop support 0.3 | **11.20** | 3.79 | 3.93 | 3.48 |
| 0.5 | trim pad 0.05 | 11.23 | 3.87 | 3.90 | 3.47 |
| 0.5 | trim pad 0.0 | 11.28 | 3.98 | 3.85 | 3.45 |
| 0.7 | trim pad 0.0 | 11.52 | 4.38 | 3.72 | 3.41 |
| 0.7 | trim pad 0.1 | 11.29 | 3.97 | 3.87 | 3.45 |

AliMeeting far 同款扫描（21 变体，baseline 19.76）：

| 阈值 | 变体 | DER |
|---|---|---|
| 0.3 / 0.5 | drop support 0.3 / 0.5 | **19.76**（完全不动） |
| 0.3 | trim pad 0.1 | 19.78 |
| 0.5 | trim pad 0.0 | 19.79 |
| 0.7 | trim pad 0.0 | 20.03 |
| 0.7 | trim pad 0.05 / 0.3 s | 20.20 |

**两个集合上最好结果都只是“不动”（AISHELL 11.20 vs 11.21、Ali 19.76 vs 19.76），其余全部更差。** 原因和 3.2 一致：`segmentation-3.0` 与 pipeline 前端同源，它把 pipeline 误判的那些区域同样判成语音，trim 下去只能裁掉真语音。

### 3.5 均匀收缩/扩展（纯 RTTM，`uniform_shift_sweep.py`）

| delta（正=收缩） | AISHELL-4 DER | AliMeeting far DER |
|---|---|---|
| **0.00** | **11.21** | **19.76** |
| +0.02 | 11.28 | 19.96 |
| +0.04 | 11.41 | 20.24 |
| +0.06 | 11.59 | 20.60 |
| −0.04（扩展） | 11.52 | 20.44 |

0 是最优点：假设 turn 没有系统性偏长或偏短，边界误差是**逐 turn 的方差**。这也解释了为什么任何“全局一刀”都无效。

### 3.6 E3 小结

- 上限（完美 VAD trim）只有 −2.21 / −1.62；`handoff` 里“0.5–2 点”的预期是 oracle 级别的，不是可实现级别。
- 可用的两种信号（能量、segmentation-3.0）都拿不到；VAD trim 实测 0 点，能量精修实测 ≤ 0 点。
- 结论：**边界误差需要帧级说话人后验来判断**（“这个人在这一帧还在说吗”），而不是语音/静音判断。现在的 pipeline 输出已经把这些信息丢掉了（只存了 RTTM）。

---

## 4. 与 handoff 结论的对照

| handoff 结论 | 本次实测 | 评价 |
|---|---|---|
| “换 community-1 拿回 3.6 点（Ali）” | 19.76，与 handoff 一致 | 成立 |
| “AISHELL 是过分割，合并能修” | 能修，但只有 0.08–0.13 点 | 方向对、量级被高估 |
| “Ali 少判 3 个文件是主要病灶” | 成立（merge 反而制造“少判”，DER 34.37） | 成立 |
| “collar 0.25 掉 3.6 点 → 边界占比大” | 边界误差确实存在，但**不是偏移**；可裁掉的只有 2 点，且裁不动 | 需要修正措辞 |
| “E2 预期 −0.5~1 / E3 预期 0.5–2” | −0.13 / 0.00 | 均落空 |

需要修正的一点：**“collar 0.25 掉 3.6 点”被直接读成“假设多说了 3.6 点”，这是过度解读。** collar 0.25 会把边界附近的所有错误（MISS / FA / CONF）都免掉，而其中能用“假设 turn 多说了”解释的部分，用 oracle trim 实测只有 **2.21 点**（AISHELL）/ 1.62 点（Ali）；剩下的在 MISS 侧（漏检，AISHELL 3.79 / Ali 9.80，远场低信噪比）和边界处的标签切换误差（CONF）里，都不是 RTTM 后处理能修的。

---

## 5. 下一步建议（给下一个会话）

按 ROI 重排，且都**不建议**再走“RTTM 后处理”：

1. **先把帧级后验存下来（0.5 天，收益决定后续所有实验）**
   现在 `test_result/run_inference.py` 只写 RTTM，把 segmentation 后验和 VBx 的 speaker posterior 全丢了。加一个 `hook` 保存
   `segmentation` 输出（frame × speaker）与最终 turn 的 speaker 后验，后续的“Viterbi 平滑 / 置信度裁剪 / 边界重判”才有输入。成本：一次全量推理（20 min/集）即可，之后所有后处理都免费。
2. **E5 VBx 参数/后端（1–2 天）**：community-1 用的是 `VBxClustering(threshold=0.6, Fa=0.07, Fb=0.8)`。Ali 的 CONF 5.64 是“人数全对但边界处说话人切换错”，扫 Fa/Fb/threshold（需要在 pipeline 内重聚，不必重跑分割）比换嵌入模型的性价比高。**建议先做这个，而不是 E4。**
3. **E4 换嵌入（1–2 天）**：只有当 (2) 证明聚类后端是瓶颈时才值得；注意 Ali 的混淆已经全是“人数正确下的边界错”，换更判别性的嵌入未必能修，但 AS-norm + 不重叠段提取（`merge_clusters` 已有思路）值得一试。
4. **FA/MISS 的根因在远场信噪比**：Ali MISS 9.80（漏检），个别文件 FA 10%+。真正有效的是降噪前端（FRCRN/GTCRN）或换分割模型（DiariZen/Sortformer），不是后处理。
5. **不要再试**：`fuse_systems.py`（handoff 已完成，变差）、`merge_clusters.py` 任意阈值（本文档第 2 节）、`vad_filter.py` trim/drop（第 3.4 节，且官方 VAD 模型是 gated 的，本机跑不了）。

---

## 6. 产物清单

| 路径 | 内容 |
|---|---|
| `experiments/output/merge/<set>/thr0.7|0.8|0.9/{rttm,scores.csv}` | E2 主扫描（12 组） |
| `experiments/output/merge_absorb/<set>/thr0.6_abs0.2/{rttm,scores.csv}` | E2 受约束合并 |
| `deepseek-harness/oracle_probe.{py,csv}` | E3 上限 |
| `deepseek-harness/energy_separability.py` | 能量可分性（AISHELL / Ali 各跑一次） |
| `deepseek-harness/sweep_e3_aishell4_test_benchmark_speaker_community_1.csv` | 能量精修 24 变体 |
| `deepseek-harness/vad_sweep_<set>.csv` | VAD trim/drop 21 变体 × 3 阈值 |
| `deepseek-harness/uniform_shift_sweep.{py,csv}` | 均匀收缩/扩展 |
| `deepseek-harness/summarize_e2.py` / `per_file_deltas.py` | 汇总与逐文件对比 |
| `deepseek-harness/logs/e2_merge_sweep.log` / `e2b_e3_extra.log` | 运行日志 |

## 7. 复现命令

```powershell
# 环境：本机沙箱下 uv 缓存不可写，直接用仓库 venv
$py = ".\.venv\Scripts\python.exe"

# E2 主扫描（每个 set × 阈值约 3–4 min GPU）
& $py experiments\merge_clusters.py --test-set aishell4_test_benchmark_speaker_community_1 `
    --hyp-dir test_result\aishell4_test_benchmark_speaker_community_1\rttm --threshold 0.7
& $py experiments\score_hypotheses.py --test-set aishell4_test_benchmark_speaker_community_1 `
    --hyp-dir experiments\output\merge\aishell4_test_benchmark_speaker_community_1\thr0.7\rttm
# 也可以用 deepseek-harness\run_e2.ps1 一次跑完 4 输入 × 3 阈值

# E2 受约束合并
& $py experiments\merge_absorb.py --test-set aishell4_test_benchmark_speaker_3.1 `
    --hyp-dir test_result\aishell4_test_benchmark_speaker_3.1\rttm --threshold 0.6 --absorb-share 0.2

# E3 上限 / 可分性 / 扫描
& $py deepseek-harness\oracle_probe.py
& $py deepseek-harness\energy_separability.py --test-set aishell4_test_benchmark_speaker_community_1
& $py deepseek-harness\sweep_e3.py --test-set aishell4_test_benchmark_speaker_community_1
& $py deepseek-harness\vad_sweep.py --test-set aishell4_test_benchmark_speaker_community_1
& $py deepseek-harness\uniform_shift_sweep.py

# 单个边界精修变体（CLI 路径，与 sweep 内部同一份代码）
& $py experiments\boundary_refine.py --test-set aishell4_test_benchmark_speaker_community_1 `
    --hyp-dir test_result\aishell4_test_benchmark_speaker_community_1\rttm --mode edge --margin-db 15
```
