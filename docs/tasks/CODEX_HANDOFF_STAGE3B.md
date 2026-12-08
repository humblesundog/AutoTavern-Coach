# AutoTavern-Coach → Codex 接棒交接单（Stage 3b + 37.2 高分数据闭环）

> **交接时间**：2026-12-09 01:40 (UTC+8)  
> **工作目录**：`C:\Users\iris\.gemini\antigravity\scratch\AutoTavern-Coach`  
> **分支**：`feat/t04-train-recovery`（已同步远端 `origin = https://github.com/humblesundog/AutoTavern-Coach.git`）  
> **引擎契约（Gate G2，严禁破坏）**：`game_version = 37.2.0.258741`，`source_hash = f9e91c13bd4f6d35`

---

## 1. 铁律与用户偏好（接棒必守）

1. **严禁修改 `crates/taverngym/`**：必须保持 `source_hash = f9e91c13bd4f6d35`，确保与所有已训 18M 权重和缓存 wheel 兼容。
2. **严禁提交敏感/大文件**：不得 `git add` `.env`、`runs/`、`*.log`、`*.pt`、`*.onnx`、`dist/`、`build/`、`frontend/package-lock.json`。
3. **只读解析与展示边界**：桌面教练仅通过只读解析 `Power.log` 与本地叠加层向玩家提供辅助建议。
4. **不要拿用户个人 `Power.log` 当策略基准**：用户明确表示个人对局是随便打的；策略强弱与校准**只看模拟器 64→256 对门禁和高分/冠军录像**（个人日志仅按需用于 Gate L1 客户端安全/兼容性检查）。
5. **严格晋级门禁（缺一不可）**：绝不凭 64 对初筛或训练 loss 替换生产模型；必须全部通过 **256 对 × 三擂台终审（`standard + heldout_pressure + 外部 mixed_pool`，`confirm.promoted=true`）+ `bench_37_2`（0ms & 450ms）+ Gate G2 ONNX 误差对齐 + Gate L1 安全检查**。
6. **Colab 规范**：
   - `colab/AutoTavern_Colab_L4.ipynb` 已按用户要求精简为 **3 个代码 Cell**（一键“全部运行”），**不要再堆积历史 Cell**。
   - **不要在 Colab T4（2 核 CPU / 12.7 GB RAM / 无原生 BF16）上跑训练**（速度甚至慢于本机 RTX 4060 且易爆内存）；仅在 **L4 或 A100** 可用时运行云端。
   - 若遇到 Google reCAPTCHA / 登录验证，停止并请用户手动在浏览器处理。
7. **DeepSeek 使用边界**：API Key 在 `.env`（额度充足，默认 `deepseek-flash`），仅用于离线高分录像提取、曲线校准与假设生成；绝不作为在线 actor 或未经模拟器验证的晋级裁判。结构化输出请带 `"thinking": {"type": "disabled"}`。
8. **Pytest 运行方式**：始终使用 `.\.venv\Scripts\python.exe -m pytest ...`（勿用裸 `pytest.exe`）。

---

## 2. 当前已验证基线与现役冠军

- **现役生产冠军（未替换）**：
  - PyTorch：`runs/colab_eval/s15_37_2_paper_stage2_kl0_s1041/iter_00042.pt`（SHA-256 `f76eff1875ff53c8dfc807e5c672f2202b26260c29a9591edc073183a02aec6e`）
  - 生产 ONNX：`runs/s15_37_2_18m/coach_18m.onnx`（SHA-256 `dfab8a8e61fabc9c4b411259990c0df2cdfd73b67316f0572a03ca6af040befa`）
  - `bench_37_2` 冠军基准：0ms `0.3956` / 450ms `0.3951`（`timewarp 0.4288`, `safety.passed=true`）
  - 桌面端打包成品：`dist/AutoTavernCoach/AutoTavernCoach.exe`（已验证自定义图标与异步 450ms 搜索）
- **最新已推送核心代码提交（均已通过测试与 `independent-reviewer` 审校）**：
  - `1ad494f`：修复 `timewarp` 0.35 边际门控与 `CoachRuntime` 异步搜索解耦（450ms 搜索在 1,243 窗实机验证净收益 `-0.0346` 名次，12 胜 2 负，保留）
  - `d14c37e`：独立对局 `min(turn)` 去重 + `--min-matches 10` 校准门槛 + `deepseek_powerlog_review.py`
  - `02a5a03` + `2044e6c`：多快照无放回 PFSP 采样（`PFSPPool.sample_opponents(k)`）+ 锁定外部异构池 `--seed-pool` + 逐对手观测日志 `pfsp_opponents_sampled`
  - `b565016`：Stage 3 双臂对照结论（`Arm A iter_00012` 在 256 对终审中 `standard +0.095 / mixed_pool +0.084 / bench_37_2 0.3935`，但 `heldout_pressure -0.070` 未达晋级线；Arm B 证明早期旧种子 `iter_00480 / Stage1 iter_00038` 偏弱，新异构池应只用同强度对手）
  - `a6c0fe9`：精简 `colab/AutoTavern_Colab_L4.ipynb` 为 3-Cell 一键启动 Stage 3b（已同步 Drive ID `1SmD8aFMTbb9Av2wJaZS8lUX22_Pp8i8q`）
  - `c3fd995` + `590cd16`（`independent-reviewer` 复查 **`PASS`**）：
    - `training/rl/pressure.py` & `training/scripts/calibrate_opponents.py`：新增 `champion_weight=2.0`、`HOLDOUT_RECORDING_IDS` + `BV*` 确定性留出防泄漏（`_row_is_holdout_video`）、无幸存者偏差的 `tiers_by_health`（`healthy >=22` vs `low_hp <=16`）、每回合身材分位 `turn_board_stats_quantiles`；重建并同步 Drive（ID `1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`）的 `runs/strategy_37_2/opponent_calibration_37_2.json`（`1,975` 训练行、`576` 冠军行、`303` 留出行严格剔除，全 5 档独立对局 `34/47/90/95/58`）。
    - `scripts/extract_modal_choices_37_2.py`：1120px 中央弹窗放大 + 视觉真弹窗门控 + `CatalogMatcher` 校验 + 无偏 `offered_with_choice` 选率表 + 确定性 `train/holdout` 切分；已在既有 `267` 弹窗候选中产出 **`61` 条 37.2 校验通过记录**（`44 verified_choice + 17 verified_options_only`，`37 train / 7 holdout`，详见 `runs/dataset_37_2/decisions_verified/modal_atlas_37_2.json`），并已自动接入 `scripts/daily_high_mmr_ingest.py --run-layer2`。

---

## 3. 正在进行的本机训练（立即接管项 #1）

- **目录**：`runs/s15_37_2_stage3b_peer_local_s3042`
- **配置**：`rtx4060_paper_stage`，起点 `Arm A iter_00012.pt`，锚点 `iter_00042.pt`（`kl_coef=0.0`），同强度锁定异构池 `iter_00042.pt + Arm B iter_00008.pt`，目标 `6,000,000` 步（`--iterations 100`），每轮落盘 `latest.pt`，每 2 轮归档 `iter_XXXXX.pt`。
- **交接时最新进度**：已完成 **Iter 70（`4,754,201 / 6,000,000` 步，`79.2%`，累计 Stage 3 约 `7.99M` 步）**，对机器人 `eval_avg_place=1.781 / Top4 96.88% / First 51.56%`，`entropy=0.4818`，`loop=0.000`，`orphan_terminals=0`；Iter 71 正在跑。
- **如何接管 / 确认是否仍在运行或断点续跑**：
  1. 先查进程与最新行：
     ```powershell
     Get-Content runs\s15_37_2_stage3b_peer_local_s3042\metrics.jsonl | Select-Object -Last 3
     nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
     ```
  2. 如果进程因交接/重启已退出且 `total_steps < 6000000`，直接用 `--resume auto` 无缝续跑（严禁换 `--init` 或改超参，否则会触发恢复配方校验）：
     ```powershell
     .\.venv\Scripts\python.exe -u -X utf8 -m training.scripts.train `
       --preset rtx4060_paper_stage --device cuda `
       --run-dir runs/s15_37_2_stage3b_peer_local_s3042 --seed 3042 --resume auto `
       --kl-anchor runs/colab_eval/s15_37_2_paper_stage2_kl0_s1041/iter_00042.pt `
       --kl-coef 0.0 --kl-anchor-steps 0 `
       --opponent-calibration runs/strategy_37_2/opponent_calibration_37_2.json `
       --seed-pool runs/colab_eval/s15_37_2_paper_stage2_kl0_s1041/iter_00042.pt `
       --seed-pool runs/colab_eval/s15_37_2_stage3_hetero_s3041/iter_00008.pt `
       --max-steps 6000000 --iterations 100 `
       --card-cache data/card_features.pt `
       --export-onnx runs/s15_37_2_stage3b_peer_local_s3042/coach_18m.onnx
     ```

---

## 4. 剩余工作清单（按优先级顺序执行）

### P0：等本机 Stage 3b 跑满 6M 步后，执行 64 → 256 对严格晋级评测
1. **64 对初筛 + `bench_37_2`（0ms & 450ms）**（测终盘 `iter_00088.pt` / `iter_00090.pt`，必要时顺便抽测 `iter_00070.pt` 或 `iter_00080.pt`）：
   ```powershell
   $CAND = "runs\s15_37_2_stage3b_peer_local_s3042\checkpoints\iter_00088.pt" # 替换为实际终盘 iter
   $CHAMP = "runs\colab_eval\s15_37_2_paper_stage2_kl0_s1041\iter_00042.pt"
   .\.venv\Scripts\python.exe -m training.scripts.evaluate --stage screen `
     --ckpt $CAND --baseline $CHAMP `
     --opponent-calibration runs\strategy_37_2\opponent_calibration_37_2.json `
     --device cuda --threads 6 `
     --output runs\s15_37_2_stage3b_peer_local_s3042\screen_64p_final_vs_champ00042.json

   .\.venv\Scripts\python.exe -m training.scripts.bench_37_2 score `
     --bench runs\strategy_37_2\bench_37_2_eval.jsonl --model $CAND --search-budget-ms 0 `
     --out runs\s15_37_2_stage3b_peer_local_s3042\bench_final_0ms.json
   ```
2. **若 64 对初筛 `passed=true` → 立即跑 256 对 × 三擂台终审**：
   ```powershell
   .\.venv\Scripts\python.exe -m training.scripts.evaluate --stage confirm `
     --ckpt $CAND --baseline $CHAMP `
     --pool-ckpts runs\colab_eval\s15_37_2_paper_stage_s1041\iter_00038.pt runs\strategy_37_2\search_conditional_s37211.pt `
     --opponent-calibration runs\strategy_37_2\opponent_calibration_37_2.json `
     --device cuda --threads 6 `
     --output runs\s15_37_2_stage3b_peer_local_s3042\confirm_256p_final_vs_champ00042.json
   ```
3. **仅当 `confirm.promoted == true` 且 `bench_37_2`（0ms & 450ms）无退化时才晋级**：
   - 验证 Gate G2 ONNX 数值对齐（`logits/value/placement` max diff `< 1e-4`）；
   - 在实机 `Power.log` 上跑 `audit_replay.py --verify-transitions --search-budget-ms 450` 确认 `gate_l1.passed == true`（0 违例/0 报错）；
   - 备份旧 `runs/s15_37_2_18m/coach_18m.onnx` 并替换新冠军 ONNX，重打并实机验证 `dist/AutoTavernCoach/AutoTavernCoach.exe`（确认 EXE/任务栏图标正常）。
   - 若 `confirm.promoted == false`：严守门禁不替换生产模型，将结论写入 `docs/tasks/T04_handoff.md`。

### P1：高分录像数据放量与 37.2 评测/校准闭环利用
1. 运行增量采集与 Layer 2 弹窗提取（零泄漏、自动刷新 5 档冠军加权 + 血线条件化校准池与 `modal_atlas_37_2.json`）：
   ```powershell
   .\.venv\Scripts\python.exe -u -X utf8 scripts\daily_high_mmr_ingest.py --max-new-videos 30 --run-layer2
   ```
2. **扩展 37.2 专属高分评测集**：随着 `modal_choices_37_2.jsonl` 中 `split == "holdout"` 且 `status == "verified_choice"` 样本从 7 条扩充到 50–200+ 条，特别是 **开局 4 选 1 `hero_select`**，补充构建独立留出评测子集并分析 37.2 冠军英雄偏好（Bradley-Terry 先验）以补强当前 `bench_37_2` 中 `hero_select`（`0.4826`）的短板。
3. **小打磨项（来自 reviewer 非阻塞备注）**：`scripts/extract_modal_choices_37_2.py:223-231` 当 Vision 同时输出无法解析的乱码 `chosen_zh` 与合法 `chosen_slot` 时，回填 `matched_opt["name_zh"]` 覆盖乱码。

### P2：云端 Colab L4/A100（可选加速）
- 若用户已在常规浏览器连上 **Colab L4 或 A100**，直接运行精简后的 3-Cell [AutoTavern_Colab_L4.ipynb](https://colab.research.google.com/drive/1SmD8aFMTbb9Av2wJaZS8lUX22_Pp8i8q)（`s15_37_2_stage3b_peer_s3042`，12M 步），拉回 `iter_00016 / 00030 / 00044` 走同样 64→256 对门禁。

### P3：收尾验收
- 训练停止、GPU 空闲后跑一次全量回归：`.\.venv\Scripts\python.exe -m pytest tests\ -q`（上一次全量基准 `143 passed`，本次新增测试后应为 `144 passed`）；
- 更新 `docs/tasks/T04_handoff.md` 并推送 `feat/t04-train-recovery`。

---

## 5. 关键 Google Drive ID 速查（CLI 语法 `gdrive readonly/mutate ...`）
- Notebook（3-Cell 一键版）：`1SmD8aFMTbb9Av2wJaZS8lUX22_Pp8i8q`
- `opponent_calibration_37_2.json`（已同步无泄漏最新版）：`1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`
- Drive `runs/` 根目录：`1DmSySqoNOM_mh26kqTlx_SRKsfj3fZr6`
- Stage 3 Arm A：`1YpMDrztITV-hINHW2ZST3l_tNl3kBVet` · Stage 3 Arm B：`1gXqK7r2k6ZpJ2FcKBIwN81KtRORuDrIK`

---

## 6. 回传 Antigravity 交接规范（Return-Handoff Protocol — 必做）

后续任务还会交回给 **Antigravity** 继续推进。你在本阶段收尾或准备交回前，请务必做好以下回传交接工作：

1. **Git 同步与卫生**：
   - 将所有代码、测试与文档改动提交并推送至 `origin/feat/t04-train-recovery`；
   - 保持 `crates/taverngym/` 零改动（`source_hash = f9e91c13bd4f6d35`），确保工作区干净（不提交 `.env`、`runs/`、`*.pt`、`*.onnx`、`dist/`、`frontend/package-lock.json`）。
2. **双文档落盘（便于 Antigravity 零损耗接回）**：
   - 按既有格式在 `docs/tasks/T04_handoff.md` 末尾顺延新增 `T04-M10`（及后续里程碑）记录；
   - 新建或更新 `docs/tasks/ANTIGRAVITY_RETURN_HANDOFF.md`，按以下清单逐项填实（仅写实测数据，不估测）：
     - **HEAD 提交与变更摘要**：`git log` 哈希列表与核心改动文件；
     - **现役生产冠军状态**：明确是否替换了 `runs/s15_37_2_18m/coach_18m.onnx`（附 PyTorch `.pt` 与 ONNX 的完整 SHA-256 及备份路径）；若发生晋级，说明是否已重打并核验 `dist/AutoTavernCoach/AutoTavernCoach.exe`；
     - **评测与门禁证据路径**：列出所有新产出的 64 对初筛、256 对 × 三擂台终审 JSON、`bench_37_2`（0ms & 450ms）、Gate G2 ONNX 误差对齐、Gate L1 实机日志核验的路径与关键指标；
     - **训练与数据仓库现场**：当前所有本机/Colab 训练目录的最新 `iteration / total_steps`、是否已停机或仍在后台运行（如在跑附 PID/日志路径，如已停附精确 `--resume auto` 命令）；`runs/dataset_37_2/` 与 `opponent_calibration_37_2.json` 最新样本量及是否已同步至 Google Drive（`1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`）；
     - **测试实证**：交回前在 GPU 空闲时运行 `.\.venv\Scripts\python.exe -m pytest tests\ -q` 并记录实际通过数与耗时；
     - **踩坑、已否决方向与下一步建议**：列出新发现的根因、不要重复的失败实验，以及建议 Antigravity 接回后最先执行的 1–3 项动作。
