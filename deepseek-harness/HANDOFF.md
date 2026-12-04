# 交接说明：speaker-pyannote / DER 优化

给下一个会话的交接文档。建议把新会话的工作目录设为仓库根目录
`C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote`（这样代码和本目录都在沙箱内），
本次的分析材料放在仓库的 `deepseek-harness/` 子目录里。

## 1. 仓库与环境

- 仓库：`C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote`（远程 `github.com:dio-del/pyannote.git`，分支 `main`，当前与 origin 同步）
- Python：仓库自带 `.venv`（3.13.12），torch 2.15.0+cu134，CUDA 可用（RTX 4060 Laptop）
- 依赖管理：`uv`（`uv run ...` 会复用 `.venv`）
- 数据：`data/` 约 18 GB，已 gitignore，包含 AISHELL-4 test（20 flac + TextGrid/RTTM 参考）与 AliMeeting far/near（20 wav + 参考）
- 已有基线与实验产物都在 `test_result/`、`experiments/output/`，git 已跟踪

## 2. 已完成的事

1. **CLAUDE.md 重写**：按当前仓库真实结构重写（原来的 `speaker.py` / `evaluate.py` 已不存在），提交 `f3662b6`，已 push 到 `origin/main`。
2. **git 里 `data.tar` 清理**：原本是「已暂存新增、工作区已删除」的 `AD` 状态，已 `git rm --cached` 移出索引。磁盘上 `data.tar` 本就不存在；`.git` 里残留一个 1.72 GB 的 dangling blob（用户选择暂不 prune，需要时 `git gc --prune=now`）。
3. **DER 误差归因**：产出 `der_diagnosis.csv`（每个文件的 DER 分解、人数、纯度、collar/重叠灵敏度）与报告 `DER_improvement_report.md`。

## 3. 关键结论（答辩用）

| 测试集 | DER | MISS | FA | CONF | 聚类正确时的上限 | 人数全对 |
|---|---|---|---|---|---|---|
| AISHELL-4 / 3.1 | 11.30 | 3.79 | 3.93 | 3.57 | 7.73 | 9/20 |
| AISHELL-4 / community-1 | 11.21 | 3.79 | 3.93 | 3.49 | 7.73 | 13/20 |
| AliMeeting far / 3.1 | 23.38 | 9.80 | 4.32 | 9.27 | 14.12 | 16/20 |
| AliMeeting far / community-1 | 19.76 | 9.80 | 4.32 | 5.64 | 14.12 | 20/20 |

- AliMeeting 的「少判」3 个文件（4 人判成 2 人）DER 46.96、混淆 28.39，是主要病灶；community-1 把人数修对后 DER 降到 19.76。
- AISHELL 是「过分割」8 个文件，但多判代价较小（12.02 vs 10.62）。
- 加 0.25 s 宽容度：AISHELL 11.30→7.67、Ali 23.38→19.10 → 边界误差占比大。
- 不计重叠：AISHELL 9.05、Ali 17.54（该集 16.2% 语音重叠）。
- MISS 与 FA 在 3.1/community-1 之间几乎逐位相同 → community-1 只换聚类，想再降必须动前端。

完整分析见 `DER_improvement_report.md`。

## 4. 待办实验（按 ROI，均已规划但未执行）

| 编号 | 内容 | 命令要点 | 预期 |
|---|---|---|---|
| E2 | `merge_clusters.py` 阈值扫描 0.7/0.8/0.9，输入用 community-1 的 RTTM | `uv run experiments/merge_clusters.py --test-set <set> --hyp-dir <rttm> --threshold 0.8` | 修 AISHELL 过分割，约 −0.5~1 |
| E3 | `vad_filter.py --mode trim` 边界重对齐，或写更细粒度的能量/VAD 边界精修 | `uv run experiments/vad_filter.py --test-set <set> --hyp-dir <rttm> --mode trim` | 0.5–2 点 |
| E4 | 换嵌入模型（ReDimNet / ECAPA / WavLM），只在不重叠段提 embedding | 需要改 `merge_clusters.py` 或新写聚类脚本 | 1–2 点 |
| E5 | VBx 重聚类（基于现有分割输出） | 需要引入 vb-vbx 或自己实现 HMM+PLDA | Ali 2–3 点 |

> 状态：E2、E3 已完成，见 4.1（**均为负结果**）；下面只剩 E4/E5 值得投入。

过滤/融合类实验注意：现有的 `fuse_systems.py` 投票融合已试过，反而变差（AISHELL 11.65/12.88 vs 11.30），不要重复。

### 4.1 已完成的实验（2026-12-04 会话）：E2、E3 都是负结果

详细报告见 `E2_E3_report.md`。结论：

| 实验 | 实测 | 说明 |
|---|---|---|
| E2 `merge_clusters.py` 0.7/0.8/0.9 × 2 语料 × 2 输入 | AISHELL **−0.08 ~ −0.13**；Ali **+0.41 ~ +13.2** | 只有 0.7 在 AISHELL 生效（CONF 3.49→3.41）；Ali 0.7 把 4 人会议并成 1 人 |
| E2b `merge_absorb.py`（只吸收 ≤20% 小簇，thr 0.6） | AISHELL 11.30→12.81；Ali 19.76→22.57 | 受约束合并同样失败 |
| E3 oracle 上限（用参考语音活动 trim） | AISHELL −2.21；Ali −1.62 | 全部收益来自“裁掉正确 turn 的尾巴”，丢伪 turn 只值 0.1–0.36 |
| E3 能量精修（`boundary_refine.py`，32 变体） | ≤ 0 | 保守=不动（11.21），激进=用 MISS 换 FA（最差 17.41） |
| E3 VAD trim/drop（`segmentation-3.0`，3 阈值 × 7 变体） | −0.01（AISHELL） | 与 pipeline 同源，裁不掉 pipeline 的误判 |
| E3 均匀收缩/扩展 | 0 最优 | 边界误差是方差，不是系统偏移 |

关键机制（写进报告/答辩都成立）：
- 能量门限在原理上不可行：假警报帧能量 p50 = −50.1 dB，语音帧 p50 = −42.5 dB（AISHELL），但语音帧数量是假警报帧的 **43 倍**，任何全局阈值裁掉的正确语音都多于噪声；枚举全部阈值，最优收益 = 0。
- 每个假设 turn 平均多出 0.20 s（AISHELL）/ 0.13 s（Ali）不在参考语音里的时间。
- 要拿那 2 点，必须拿到**帧级说话人后验**（`run_inference.py` 现在只存 RTTM，把这些信息丢了）。

新增脚本（已写入 CLAUDE.md）：`experiments/merge_absorb.py`、`experiments/boundary_refine.py`；
一次性驱动/诊断脚本在 `deepseek-harness/`（`sweep_e3.py`、`vad_sweep.py`、`oracle_probe.py`、
`energy_separability.py`、`uniform_shift_sweep.py`、`summarize_e2.py`、`per_file_deltas.py`）。

### 4.2 下次开工建议

1. 先改 `run_inference.py`：用 `hook` 保存 segmentation 后验 + VBx speaker posterior（一次推理 20 min/集，之后所有帧级后处理免费）。
2. E5（VBx 的 `threshold/Fa/Fb` 参数扫描）优先于 E4：community-1 已是 VBx，Ali 的 CONF 5.64 是“人数全对、边界处切换错”。
3. 不要再跑：fuse、merge（任意阈值/约束）、vad trim/drop。

## 5. 常用命令

```bash
# 全量推理 + 打分（每个测试集约 20 分钟 GPU）
uv run test_result/run_inference.py --test-set aishell4_test_benchmark_speaker_3.1
uv run test_result/score_results.py  --test-set aishell4_test_benchmark_speaker_3.1

# 对任意 RTTM 目录打分
uv run experiments/score_hypotheses.py --test-set <set> --hyp-dir <dir> [--csv out.csv]

# 误差归因（本目录脚本）
python der_diag.py C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote --out der_diagnosis.csv
python summarize_diag.py
```

## 6. 注意事项

- 多方案并行验证：每个思路一个 `git worktree`（用户偏好），`data/` 不在 worktree 里，需要用 junction 或绝对路径指向原数据。
- GPU 只有一块，推理类实验一次跑一个；后处理类可以并行。
- 若要在生产数据上复现诊断：把数据登记进 `test_result/benchmark_datasets.py` 的 `DATASETS`，再跑同样的 `der_diag.py`。
- 所有写操作若在新会话里仍受限，走审批即可。
- **`uv run` 在 DSH 沙箱里会失败**（`Failed to initialize cache ... uv\cache ... os error 5`）。改用
  `.\.venv\Scripts\python.exe <script>`（与 `uv run` 等价，`.venv` 已 sync），或把 `UV_CACHE_DIR` 指到仓库内。
- **`pyannote/voice-activity-detection` 是 gated 且本机没有 HF token**，`vad_filter.py` 的默认命令跑不了。
  离线替代：用已缓存的 `pyannote/segmentation-3.0` 自己做 VAD（参考 `deepseek-harness/vad_sweep.py`）。
