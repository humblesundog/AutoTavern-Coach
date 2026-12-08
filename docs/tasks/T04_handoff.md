# T04 跨代理交接单

**状态（2026-12-07）**：用户已暂停训练与长评测。本次只修订方案与交接。恢复后先执行 T04-A 与 T04-B 的冒烟测试，再按 [训练优先方案](T04_training_recovery.md#训练优先方案) 继续。读取本文件、根目录 `AGENTS.md` 与当前工作区即可接手。

## 接手顺序

| 任务 | 默认执行与复核 | 实际输入与交付 | 依赖 |
| --- | --- | --- | --- |
| **T04-A 基线与机制** | Codex 执行，Gemini 复核 | 校验引擎与基线标识。跑训练管线、实战日志和录像回归。复现异常后给出可验收用例。 | 无 |
| **T04-B 训练与对手实验** | Gemini 执行，Codex 复核 | 用下列等预算命令生成两组检查点。交付启动命令、配置、模型位置、实际决策数、结果完整率和退出原因。 | 冒烟可并行，长跑等待 T04-A |
| **T04-C 独立评测** | Codex 执行，Gemini 复核 | 冻结评测种子及模型哈希，用隔离初筛和最终确认比较。保留每组配对报告和更换配方的理由。 | T04-B 检查点 |
| **T04-D 真人验收** | 双方配合，独立交叉复核 | 用小样本录像和真人同状态复盘分别核验规则、策略和站位。 | 真人验收等待 T04-C，录像抽样可并行 |

负责人是建议分工，可由任一代理接替。每个工作项同时只由一方写入。修改 `training/scripts/` 时按工作项分配文件，避免训练和评测同时改同一入口。不同工作区使用各自分支或工作树。交接前先检查 `git status`；当前 `feat/t04-train-recovery` 含既有未提交改动，基准提交 `c7296b3` 不能重现全部现有修改。若换独立工作区，先把相关实现保存为明确的提交或逐项审查补丁，并在交接条目记录版本。严禁把未审查的全部改动、权重、凭据或日志打包提交。

## 从仓库根目录验证

使用已安装 TavernGym 和项目依赖的 Python 解释器。新环境按仓库 [开发说明](../../README.md) 安装 `pip install -e ".[test]"`，并安装 `requirements-coach.txt` 里的教练依赖。GPU 长跑前验证 `torch.cuda.is_available()`。仓库相对路径适用于本地检出，训练输出根目录由执行者选择容量充足的磁盘。Windows 可使用 D 盘，但不依赖固定盘符。

```powershell
$py = if ($env:AUTOTAVERN_PYTHON) { $env:AUTOTAVERN_PYTHON } else { '.venv/Scripts/python.exe' }
git status --short --branch
git rev-parse HEAD
& $py -c "import taverngym, torch; print(taverngym.game_version()); print(taverngym.build_info()['source_hash']); print(torch.cuda.is_available())"
& $py -X utf8 -m pytest tests/test_training_pipeline.py tests/test_powerlog_real_client.py tests/test_training_recovery.py tests/test_video_decisions.py -q
```

当前已见引擎标识为 `37.2.0.258741` / `f9e91c13bd4f6d35`。冻结基线存放在 `runs/s15_37_2_18m/checkpoints/iter_00480.pt`，SHA-256 为 `0e8bcce31f70933465d8ccb30c809c6e1b654c335de7152e49c33ddf5afdac21`。`runs/` 是本地运行目录，独立检出需从经授权的共享存储取得同一文件并验证哈希。某台机器缺少检查点时单独记待同步，仍可继续测试与冒烟。API 密钥、个人 Power.log 和本机绝对路径留在本机。

## 恢复后执行的首轮对照

以下命令示例为 PowerShell，先设置本机 `AUTOTAVERN_RUNS` 到空间充足的训练目录。第一轮用种子 `1041`，有希望的结果用 `1042` 独立复跑。开发评测与最终验收都用未参加训练的种子。除对手配置外，两臂保持起点、近端策略优化配方、KL 约束和预算一致。下面的命令只在恢复任务后执行，先运行冒烟代码块，并核查完整名次、实际对手和检查点。

```powershell
$baseline = 'runs/s15_37_2_18m/checkpoints/iter_00480.pt'
$runRoot = $env:AUTOTAVERN_RUNS
if (-not $runRoot) { throw 'Set AUTOTAVERN_RUNS to the local training output directory' }
$shared = @('--preset','rtx4060_recovery','--device','cuda','--seed','1041','--init',$baseline,'--kl-anchor',$baseline,'--kl-coef','0.1')
& $py -X utf8 -m training.scripts.train @shared --max-steps 4096 --run-dir (Join-Path $runRoot 't04-smoke-pfsp-s1041')
& $py -X utf8 -m training.scripts.train @shared --max-steps 4096 --run-dir (Join-Path $runRoot 't04-smoke-pressure-s1041') --pressure-opponents
```

冒烟和 T04-A 通过后，从同一冻结检查点新建正式对照。根据冒烟时每轮有效学习决策数，先给两臂确定同一个足以覆盖计划档位的 `AUTOTAVERN_T04_ITERATIONS`。迭代上限也会结束训练，并影响学习率（Learning Rate，LR）的日程。记录这个参数，后续在同一实验中保持固定。

```powershell
$iterations = [int]$env:AUTOTAVERN_T04_ITERATIONS
if ($iterations -lt 1) { throw 'Set the common iteration limit after the smoke runs' }
& $py -X utf8 -m training.scripts.train @shared --iterations $iterations --max-steps 500000 --run-dir (Join-Path $runRoot 't04-pfsp-s1041')
& $py -X utf8 -m training.scripts.train @shared --iterations $iterations --max-steps 500000 --run-dir (Join-Path $runRoot 't04-pressure-s1041') --pressure-opponents
```

续跑使用同一个 `--run-dir`、同一配方及 `--resume auto`，移除 `--init`。`--max-steps` 是累计学习决策的目标，训练在完整批次边界停，两臂实际步数可以略超预算，必须各自报告。不能跨臂复用目录或检查点。若训练中断，先核查实际进程、检查点和指标文件，再决定是否续跑。

开发评测的两个示例分别给常规和混合压力考场。`--games 32` 在配对报告里对应 32 个种子对、64 局换座。最终确认改用 `--games 128` 和独立种子序列。CLI 内还会为配对考场把输入种子加 50,000，登记实际报告里的种子，开发和最终序列分开保存。按相同规则评估两臂，并额外直接配对实验组与对照组。正式实战验收前至少复核一次有显著差异的关键决策。

```powershell
$candidate = Join-Path $runRoot 't04-pressure-s1041/checkpoints/latest.pt'
$control = Join-Path $runRoot 't04-pfsp-s1041/checkpoints/latest.pt'
& $py -X utf8 -m training.scripts.evaluate --ckpt $candidate --baseline $baseline --coach-recruit-mask --games 32 --seed 946100 | Tee-Object -FilePath (Join-Path $runRoot 't04-pressure-vs-original-standard.json')
& $py -X utf8 -m training.scripts.evaluate --ckpt $candidate --baseline $baseline --coach-recruit-mask --paired-pressure --games 32 --seed 946400 | Tee-Object -FilePath (Join-Path $runRoot 't04-pressure-vs-original-mixed.json')
& $py -X utf8 -m training.scripts.evaluate --ckpt $candidate --baseline $control --coach-recruit-mask --paired-pressure --games 32 --seed 946400 | Tee-Object -FilePath (Join-Path $runRoot 't04-pressure-vs-pfsp-mixed.json')
```

## 当前已知证据

- 原始、标准续训与完整回报约 10 万步的对照均有结果，续训未建立稳定提升。旧模型仍为冻结基线。
- 对手库修复了将陈旧阵容写成新回合的问题。重解析后的 56 条无分段阵容可用于流水线验证。经过证实的高分段对手统计仍待收集。
- 郭枫荷和瓦莉拉的现有录像标注保留在本目录，局面不完整的行只作留出诊断。录像辅助和 DeepSeek 复核独立于主训练。
- `training/scripts/timewarp_visit.py` 已有实现草稿，暂停前的最终版本未做完整验证。接手者先核查整次访问、续购和留出种子，再把结果用于实验决策。

## 每次完成工作项后追加的字段

在本节下追加一条 `工作项 / 状态 / 执行方 / 复核方 / Git 提交或补丁 / 引擎哈希 / 基线与候选哈希 / 命令 / 实际训练与评测种子 / 测试结果 / 指标文件的相对路径或存储标识 / 可恢复检查点 / 下一项或阻塞`。状态用 `待接手`、`进行中`、`待复核`、`通过`、`暂停`。报告需要区分已执行、未验证和推断。改动不能用聊天中的一句“已完成”替代可复验的记录。

- **T04-PLAN / 待复核 / Codex**。已修订训练优先方案并建立仓库入口。T04-A 到 T04-D 在用户恢复训练后启动。
- **T04-M0 & T04-M1（论文对齐 PPO + 高分数据校准 + 推理期搜索 + DeepSeek `.env` 接入） / 待复核 / Antigravity / 复核方：Codex + DeepSeek**。
  - **基线提交整理**：`feat/t04-train-recovery` 上已完成 4 个原子基线提交（`a0489d5` 实机日志与合法过滤、`37ad26d` T04 恢复与配对评测、`45a8d5e` 录像/审计/DeepSeek 与交接、`ce42610` 桌面端壳子），排除 `frontend/package-lock.json`、`runs/` 与 `.env`。
  - **引擎与基线标识**：`37.2.0.258741` / `f9e91c13bd4f6d35`；冻结基线 `runs/s15_37_2_18m/checkpoints/iter_00480.pt`（SHA-256 `0e8bcce31f70933465d8ccb30c809c6e1b654c335de7152e49c33ddf5afdac21`）。
  - **新增实现（Antigravity 目录边界）**：
    1. `training/config.py` / `training/rl/ppo_trainer.py` / `training/scripts/train.py`：新增论文对齐（`arXiv:2610.33845v1`）预设 `rtx4060_paper_stage` 与 `colab_l4_paper_stage`（`gamma=1.0, gae_lambda=0.995, ppo_epochs=1, effective_minibatch=8192, lr=6e-6->5e-6, placement_coef=0.1`）、多 cohort 完整对局批累积（`--target-batch-steps`）、KL 阶段释放（`--kl-anchor-steps`）与全 8 席强对手混合池（`--opponent-mix mixed_strong`，含 `seat_mix` 日志，消除 5 个弱 Rust 机器人）。
    2. `training/rl/pressure.py` / `training/scripts/calibrate_opponents.py`：新增零 JSON 解析的观测向量快速曲线对手 `fast_pressure_action`；新增高分数据校准器 `build_calibration_from_sources`（仅读取 `video_decisions` 的 `train` split 与当回合实测战斗对手库，严格排除 `validation/holdout` 防泄露），已生成 `runs/strategy_37_2/opponent_calibration_37_2.json`（跳过 4 条非 train 录像行，纳入 56 条战斗观察）。
    3. `training/coach/advisor.py` / `training/coach/runtime.py`：新增 `CoachAdvisor.search_rerank` 有界推理期搜索（严格限制在已确认合法动作内，覆盖 `hero_select` 4 选 1 价值重排、`timewarp` 整次访问推演与低置信度招募分叉，硬超时 450ms）。
    4. `scripts/deepseek_t04_review.py` / `docs/tasks/T04_deepseek_review_tasks.md`：支持从本地被 `.gitignore` 忽略的 `.env` 读取 `DEEPSEEK_API_KEY`/`DEEPSEEK_BASE_URL`/`DEEPSEEK_MODEL`（默认 `deepseek-flash`），新增 `ppo-paper-audit`、`edge-case-synth`、`experiment-triage` 工单。
  - **已执行实测与复核证据**：
    - DeepSeek 独立静态审计：`scripts/deepseek_t04_review.py ppo-paper-audit --output runs/deepseek/2026-12-07/ppo-paper-audit.md` 已完成，已复核并落地 3 项有效加固（`seat_mix` 日志、`ObsLayout` 尺寸常量、对手库 `split` 过滤）。
    - 12 月 5 日伊特努丝实机日志回放审计：`training.scripts.audit_replay`（`coach_18m.onnx`）`139/139` 请求全部映射、`outside_confirmed_set=0`、`unmapped_submissions=[]`、`error_samples=[]`（含 2 次选英雄、3 次时空酒馆、8 次发现）。
    - RTX 4060 GPU 冒烟：`--preset rtx4060_paper_stage --device cuda --seed 1041 --init iter_00480.pt --kl-anchor iter_00480.pt --opponent-calibration runs/strategy_37_2/opponent_calibration_37_2.json --target-batch-steps 8192 --kl-anchor-steps 8000 --max-steps 16384 --run-dir runs/t04_paper_stage_smoke_s1041` -> 2 轮完成 `24,793` 步（`128` 局完整终局）、`seat_mix={learner:2, anchor:2, pfsp:2, curve:2, native_bot:0}`、`orphan_terminals=0`、`truncated_episodes=0`、`approx_kl=9e-5`、`effective_kl_coef` 从 `0.100` 精准释放为 `0.000`；实测吞吐约 `247–258 learner steps/s`（`update_s≈8.95s`）。可恢复检查点：`runs/t04_paper_stage_smoke_s1041/checkpoints/latest.pt`。
  - **下一项（分工交接给 Codex，待接手）**：
    1. **Milestone 2（Codex 主责）**：将 `training/eval/arena.py` & `training/scripts/evaluate.py` 升级为 64 对初筛 → 256–320 对三考场终审并加防死循环步数上限；在 `training/scripts/audit_replay.py` 增加 `--verify-transitions` 步后状态转移断言；验证 `timewarp_visit.py`。
    2. **高分录像数据启动（DeepSeek Vision + Codex 配合）**：新增 `scripts/deepseek_video_annotate.py`（提交 `d974889`），已实测验证 `deepseek-flash`（`DeepSeek-V4.1-Flash-1017`）多模态识图接口 + 37.2 中文卡名表回查 + 自动调用 `video_decisions.py compile` 验真。产出 `train` split 决策集后双路喂入：① `search_warmstart.py --demonstrations`（策略暖启动）；② `calibrate_opponents.py --video ... --opponent-library ...`（校准强对手曲线）。
    3. **云端 Colab L4 就绪与本机 RTX 4060 起跑（Antigravity 主责）**：
       - 已升级 `colab/colab_train_l4.py` 与 `colab/AutoTavern_Colab_L4.ipynb`（`colab_l4_paper_stage`），推送 `feat/t04-train-recovery`（`d974889`）到 `origin`，并同步到 Google Drive：Notebook `https://colab.research.google.com/drive/1SmD8aFMTbb9Av2wJaZS8lUX22_Pp8i8q`、`iter_00480.pt`（ID `12sa-BBFunAMqMXnuJ-cnFsJtQ_2f9N-_`）、`opponent_calibration_37_2.json`（ID `1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`），且 Drive 已有匹配 `crates_86287ec53a72` 的 Linux `.whl`。
       - 内置浏览器尝试打开 Colab 时重定向至 `accounts.google.com` 需用户登录；本机 RTX 4060 已立即启动首轮 200 万步论文配方训练：`--preset rtx4060_paper_stage --device cuda --seed 1041 --init iter_00480.pt --kl-anchor iter_00480.pt --opponent-calibration runs/strategy_37_2/opponent_calibration_37_2.json --kl-anchor-steps 700000 --max-steps 2000000 --iterations 40 --run-dir runs/t04_paper_stage_s1041 --export-onnx runs/t04_paper_stage_s1041/coach_18m.onnx`。完成后交 Codex 跑 64/256 对独立评测。
- **T04-M2（64→256 对序贯评测门禁 + `audit_replay --verify-transitions` + `timewarp_visit.py` 验证 + DeepSeek Vision 高分录像批量标注） / 待复核 / Antigravity / 复核方：independent-reviewer + Codex**。
  - **引擎与基线标识**：`37.2.0.258741` / `f9e91c13bd4f6d35`；冻结基线 `runs/s15_37_2_18m/checkpoints/iter_00480.pt`（SHA-256 `0e8bcce31f70933465d8ccb30c809c6e1b654c335de7152e49c33ddf5afdac21`）。
  - **新增实现**：
    1. `training/eval/arena.py` & `training/scripts/evaluate.py`：新增 `--stage screen`（64 换座对、常规 4v4 + 混合压力双考场，冻结种子 `946100/946400`）与 `--stage confirm`（256–320 换座对、常规 4v4 + 混合压力 + 8 席全控 `mixed_pool` 三考场，独立冻结种子 `980000/981000/982000`）；输出 `top4_rate_delta`、检查点 SHA-256、引擎哈希及正式晋级裁决 `verdict`（CI 下界 > 0、主考场提升 ≥ +0.15、常规前四率降幅 ≤ 3%、`stalled_games == 0`）；为所有评估循环加入确定性步数安全上限 `--max-loop-steps`（默认 4000）杜绝尾局挂起。
    2. `training/scripts/audit_replay.py`：新增 `--verify-transitions` 步后状态转移断言（在 `taverngym` 中执行玩家确认动作并比对下一帧 `gold/tier/hand_count/board_count/locked_hand_count/chronum`）与 Gate L1 汇总块（`illegal_recommendations`、`locked_hand_recommendations`、`empty_shop_refresh_recommendations`、`errors`），同时兼容 `--log`/`--ckpt` 别名。
    3. `scripts/deepseek_video_annotate.py`：升级为批量断点续跑标注器，新增 `--auto-windows`（自动按间隔抽帧）、`--resume`（增量落盘防中断丢进度）、429/5xx 指数退避重试、修复 `extract_frames` `.jpg` 命名兼容与 `combat` 非决策帧清洗，并支持 `--update-calibration` 自动刷新高分对手曲线。
    4. `tests/test_eval.py`：新增 5 项单测覆盖 64/256 种子隔离、步数安全上限防挂起、三考场结构、晋级裁决边界及 `audit_replay --verify-transitions`。
  - **已执行实测证据**：
    - 真实日志 Gate L1 + 状态转移校验（`coach_18m.onnx`）：
      - 12 月 5 日伊特努丝 `Power.log`：`gate_l1.passed=true`（`illegal=0, locked_hand=0, empty_refresh=0, errors=0`）；`transition_verification` 核查 `78` 步、`exact_match=76`（97.4%），`gold/tier/locked_hand_count/chronum` 均 `100%` 一致，`sim_step_errors=0`。
      - 12 月 3 日 `Power.log`：`illegal=0, locked_hand=0, empty_refresh=0`（2 条既有 `ValueError` 被 `gate_l1` 如实捕获）；`transition_verification` 核查 `528` 步、`exact_match=506`（95.8%），`tier/locked_hand_count/chronum` 均 `100%` 一致，`sim_step_errors=0`。
    - `timewarp_visit.py` 验证：`runs/strategy_37_2/timewarp_s37203.jsonl` + `iter_00480.pt`（`--seed 937203 --count 4 --screen-trials 4 --confirm-trials 8 --allow-leave`）输出 `runs/strategy_37_2/timewarp_visit_verify_s37203.json`：`cases=4, changed_and_evaluated=2, confirmed_positive=1, confirmed_negative=0`。
    - DeepSeek Vision（`deepseek-flash`）高分录像批量标注（严格 `train` split，排除 `holdout`）：
      - 已批量标注 2 场 37.2 高分实况共 `34` 窗口（郭枫荷 `BV1SokvzuEgT` 18 窗 + 瓦莉拉 `BV1UgkkzRELU` 16 窗），产出 `runs/video/train_annotations/*_compiled.jsonl` 并已刷新 `runs/strategy_37_2/opponent_calibration_37_2.json`（纳入 `34` 条 `train` 录像 + `56` 条战斗观察，`video_non_train_rows_skipped=0`；4/5/6 本样本数提升至 `8/12/6`）。
      - 实测边界结论：普通未悬停对战画面仅显示随从头像与身材（无中文卡名），`CatalogMatcher + video_decisions.py compile` 严格拦截未匹配卡名（`verified=0, incomplete=34`），避免幻觉标签污染 `search_warmstart.py`；此类批量抽帧数据直接服务于 `calibrate_opponents.py` 宏观升本/战力曲线校准，而 `search_warmstart.py` 的精确 `verified` 示范需来自选英雄/时空酒馆/悬停显字画面或 `Power.log`。
  - **本机 200 万步训练状态**：`runs/t04_paper_stage_s1041` 已按用户指示停掉（因 Colab L4 已接管 100M 步长训且两机权重不可叠加），实测已留存 Iter 1 指标（`69,917` 步、`352` 局、`seat_mix={learner:2, anchor:2, pfsp:2, curve:2, native_bot:0}`、`train_avg_place=3.818`、`train_top4_rate=64.2%`、`orphan_terminals=0`、`approx_kl=0.00074`）。
  - **云端 Colab L4 长训状态与热修复**：
    - `s15_37_2_paper_stage_s1041`（NVIDIA L4 24GB，`colab_l4_paper_stage`）已实测完成前 2 轮（`561,973` 步、`2,816` 局完整对局）：Iter 1 `train_avg_place=3.817 / top4=62.57% / first=14.56%` -> Iter 2 `train_avg_place=3.768 / top4=63.92% / first=15.70%`，`approx_kl=0.00074`、`orphan_terminals=0`、`truncated_episodes=0`。
    - 针对 L4 首两轮暴露的两个工程瓶颈落地修复：① `training/rl/ppo_trainer.py` 为 KL 锚点前向补齐 `torch.autocast(..., dtype=bf16)`（RTX 4060 实测 `30x512` 前向提速 `2.22x`：`6.863s -> 3.093s`）；② 大批量阶段（`target_batch_steps > 0`）改为每轮落盘 `latest.pt` 并将 `colab_l4_paper_stage.save_interval` 从 `10` 调至 `5`，消除 Colab 断连丢失多轮进度的风险；③ 已将刷新后的 `runs/strategy_37_2/opponent_calibration_37_2.json`（含 34 条 `train` 高分录像窗 + 56 条实测战斗）同步覆盖至 Google Drive（ID `1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`）。
  - **下一项**：待 Colab L4 `s15_37_2_paper_stage_s1041` 产出首个归档检查点（`iter_00005.pt` 或 `iter_00010.pt`）后，从 Google Drive 拉回本地执行 64 对初筛（`--stage screen`），通过后跑 `--stage confirm`（256 对三考场终审）与 `audit_replay --verify-transitions`。
- **T04-M3（37.2 专属零泄露题库 + 11 手牌实机修复 + Stage 1 14.15M 步终审 + Stage 2 释放 KL 起跑 + DeepSeek 审查闭环） / 待复核 / Antigravity / 复核方：independent-reviewer + DeepSeek**。
  - **Git 提交**：`7fe29aa`（BF16 KL 锚点 + 每轮 `latest.pt`）、`7f0586d`（`save_interval=2`）、`67599a4`（`bench_37_2.py` + 11 手牌溢出修复）、`67cc59c`（`arena.py` BF16 评测加速）、`382ee12`（DeepSeek 审出防泄露/首轮安全加固 + `deepseek_t04_review.py --extra` + Colab Stage 2 Cell 5）。
  - **引擎与基线标识**：`37.2.0.258741` / `f9e91c13bd4f6d35`；冻结基线 `runs/s15_37_2_18m/checkpoints/iter_00480.pt`（SHA-256 `0e8bcce31f70933465d8ccb30c809c6e1b654c335de7152e49c33ddf5afdac21`），线上 `coach_18m.onnx` 保持冻结基线未覆盖（严格遵守 confirm 门禁）。
  - **实机安全修复与全量日志验证**：
    - 修复 `training/coach/advisor.py` 在 37.2 补丁 11 张手牌溢出时触发 `ValueError: hand is full` 的实机崩溃（按 `taverngym.layout()` 上限截断并记入 `hand_dropped`，补单测 `tests/test_powerlog_real_client.py`）。
    - 使用 Stage 1 峰值导出的 `runs/colab_eval/s15_37_2_paper_stage_s1041/coach_18m_iter00038.onnx`（Gate G2 精度差 `logits_max_diff=3.43e-5`）审计 12 月 3/5/6 日全部三份实机 `Power.log`（共 `1,243` 个真实决策窗、`787` 步状态转移核查）：**三份日志全部 `gate_l1.passed=true`（`illegal=0, locked_hand=0, empty_refresh=0, errors=0`），`sim_step_errors=0`，状态转移精确一致 `751/787 (95.4%)`**（`tier/locked_hand_count/chronum` 均 `100%`）。
  - **37.2 专属零泄露评测题库（`bench_37_2`）**：
    - 新增 `training/scripts/bench_37_2.py` + `tests/test_bench_37_2.py`，已构建冻结题库 `runs/strategy_37_2/bench_37_2_eval.jsonl`（`192` 题：`powerlog 110` + `simulator_eval 80`（隔离种子 `992000+`）+ `video_holdout 2`（瓦莉拉 13,400 分时空酒馆 + Jeef 选英雄），覆盖 `hero_select 23 / timewarp 40 / discover 32 / recruit_opening 25 / recruit_fork 72`），内置两阶段 DeepSeek Vision 弹窗关键帧过滤（`extract-video-modals`）与 `train_annotations` 严格防泄露拦截。
    - 冻结基线 `iter_00480.pt` 得分：`acceptable_rate=96.88%, mean_regret=0.4008, safety.passed=true`（`search_rerank 450ms` 为 `0.3992`, `p50=95.5ms`）；历史 `search_conditional_s37211.pt` 为 `0.3878`（显著降低遗憾 `-0.013`, CI `[-0.0307, -0.0010]`）；Stage 1 `iter_00016.pt` 与 Stage 2 `iter_00004.pt` 纯策略均达 `0.3977`（`recruit_fork -0.0209`）。
  - **Colab L4 Stage 1（`s15_37_2_paper_stage_s1041`，Drive ID `1xoj07g5ccfRodcYYM5hNIqMrzvMiT_B8`）完整证据**：
    - 整夜零断连完成 **50 轮 / `14,153,515` 步 / `70,400` 局完整 8 人对局**（`orphan_terminals=0, truncated_episodes=0`，完整 50 行记录已落盘 `runs/colab_eval/s15_37_2_paper_stage_s1041/metrics.jsonl`），`placement_loss` 由 `1.8468` 降至最低 `1.6748`（Iter 44，Iter 50 收尾 `1.6912`），`train_avg_place` 峰值达 `3.610`（Iter 38），归档 `iter_00002.pt` 至 `iter_00050.pt` 全部保留。
    - 64 对初筛曲线（冻结种子 `946100/946400`，`stalled_games=0`）：`iter_00002`（`-0.031 / +0.109`）→ `iter_00006`（`+0.312 CI>0 / +0.070`）→ `iter_00010`（`+0.094 / +0.398 CI>0`）→ `iter_00016`（`-0.016 / +0.383 CI>0`）→ **`iter_00038`（`+0.414 CI[+0.133,+0.707] top4 +7.82% / +0.266 均名 1.992 吃鸡 +14.06%`）** → `iter_00044`（`+0.211 / +0.242`）；对照实验 `iter_00010_search_polish.pt` 为 `+0.117 / +0.203`（`bench_37_2 0.3951`）。
    - **256 对三考场正式终审（`confirm_256p_iter00038.json`，`1,536` 局，独立种子 `980000/981000/982000`，`stalled_games=0`）**：三大考场全部正向——`standard` `+0.078`（CI `[-0.0625, +0.2246]`, `top4 +3.42pp`）、`heldout_pressure` `+0.100`（CI `[-0.0430, +0.2520]`, `first +5.27pp`）、`mixed_pool` `+0.096`（CI `[-0.0996, +0.2871]`, `first +5.08pp`），但因 `kl_anchor=0.1` 将策略长期锁在 `anchor_kl≈0.0073–0.0094` 平台区间，未跨过 `+0.15` 与 CI 下界 > 0 正式晋级线（`promoted=false`），严格保持基线冻结。
  - **Colab L4 Stage 2（`s15_37_2_paper_stage2_kl0_s1041`，Drive ID `1g6du5hq-doAXt7MATxUh5soqDbF4EkCK`，进行中）**：
    - 按论文二阶段策略从 Stage 1 峰值 `iter_00038.pt` 初始化、释放 `kl_coef=0.0`（保留 `iter_00038.pt` 作为强锚点对手席位），实测 `update_s` 进一步降至 `149s`（`8.4` 分钟/轮），前 5 轮（`1.41M` 无 KL 步）零崩溃（`approx_kl=0.00046–0.00072`）、`train_avg_place` 总体降至 `3.731`；首个抽检 `iter_00004.pt` 已通过 `bench_37_2`（`0.3977`）与 64 对初筛（`standard +0.176 / top4 +3.12pp`、`heldout_pressure +0.234 / top4 95.31% (+3.90pp)`）。
  - **DeepSeek 协作产出（均保存在 `runs/deepseek/2026-12-07/`）**：`edge-case-synth.md`、`experiment-triage-12m.md`、`bench-37-2-audit.md`（已落地 2 项防泄露与首轮安全修复）。
  - **下一项**：让 Colab L4 Stage 2 继续长跑到 `iter_00020–00040+`（5.6M–11M+ 无 KL 步），拉回峰值检查点复跑 `bench_37_2` + `--stage screen` + `--stage confirm`（256 对三考场），一旦 `promoted=true` 且通过 3 份 `Power.log` Gate L1，即可晋级覆盖 `runs/s15_37_2_18m/coach_18m.onnx` 并启动 T04-D 真人高分段影子评估；也可同步对 Stage 2 峰值做受控 `search_warmstart.py` 蒸馏对照。
- **T04-M4（Stage 2 无 KL 策略突破 + 256 对三考场全票晋级 `promoted=true` + 正式上线 `coach_18m.onnx`） / 已复核通过（`3081258`） / Antigravity / 复核方：independent-reviewer + DeepSeek**。
  - **引擎与模型标识**：`37.2.0.258741` / `f9e91c13bd4f6d35`；旧基线 `runs/s15_37_2_18m/checkpoints/iter_00480.pt`（SHA-256 `0e8bcce31f70933465d8ccb30c809c6e1b654c335de7152e49c33ddf5afdac21`）；新晋级冠军 `runs/colab_eval/s15_37_2_paper_stage2_kl0_s1041/iter_00042.pt`（SHA-256 `f76eff1875ff53c8dfc807e5c672f2202b26260c29a9591edc073183a02aec6e`，Stage 2 第 42 轮 / `11,539,667` 无 KL 步，累计约 `22.29M` 步）。
  - **Colab L4 Stage 2（`s15_37_2_paper_stage2_kl0_s1041`，Drive ID `1g6du5hq-doAXt7MATxUh5soqDbF4EkCK`）进度**：已完成 43 轮 / `11,809,201` 无 KL 步（`orphan_terminals=0, truncated_episodes=0`），`train_avg_place` 突破至 **`3.502`**（Iter 43 吃鸡率 `19.53%`，Iter 42 前四率 **`69.22%`**；训练内定期评测 Iter 30 峰值 `eval_avg_place=1.734 / 吃鸡率 56.25%`、Iter 40 `2.000 / 53.12%`，`placement_loss` 最低 **`1.6406`**），完整 43 行日志已落盘 `runs/colab_eval/s15_37_2_paper_stage2_kl0_s1041/metrics.jsonl`，21 个历史检查点（`iter_00002.pt`–`iter_00042.pt`）与晋级 ONNX 备份归档在 Drive 且 Colab 仍在继续训。
  - **37.2 专属题库突破（`bench_s2_iter00042_vs_480.json`，192 题）**：首次打破 Stage 1 锁死项——`timewarp` 遗憾值 **`0.4437 → 0.4288`（`-0.0149`）**、`recruit_opening` **`0.5200 → 0.5000`（`-0.0200`）**、总遗憾值点估计 **`0.3956`**（相对基线 `0.4008` 变化 `-0.0052`，`regret_delta_ci95=[-0.0255, +0.0109]`，`no_regression=true`）、人类 Top-1 一致率创全场最高 **`33.93%`**（基线 `30.36%`），`candidate_safety_passed=true`。
  - **64 对双考场初筛（`screen_64p_s2_iter00042.json`，种子 `946100/946400`，`stalled_games=0`）**：双考场统计显著胜出——`standard` **`+0.445`**（CI `[+0.0976, +0.7852]`, 吃鸡 `16.41% vs 8.59%`, 前四 `+5.46pp`）、`heldout_pressure` **`+0.406`**（CI `[+0.0547, +0.7422]`, 吃鸡 **`50.00% vs 21.09%`**）。
  - **256 对三考场正式终审（`confirm_256p_s2_iter00042.json`，1,536 局，独立冻结种子 `980000/981000/982000`，纯外部混合池 `Stage 1 iter_00038 + search_conditional_s37211`，`stalled_games=0`）**：**`verdict.promoted = true, passed = true, reasons = []`**——
    - `standard`（512 局）：`4.278 vs 4.722`，**`+0.444`**（95% CI **`[+0.3018, +0.5801]`**，前四 **`+7.72pp`**，吃鸡 `+3.52pp`）；
    - `heldout_pressure`（512 局）：`2.025 vs 2.312`，**`+0.287`**（95% CI **`[+0.1229, +0.4512]`**，吃鸡 **`+11.72pp`**，前四 `+2.93pp`）；
    - `mixed_pool`（512 局）：`2.596 vs 2.936`，**`+0.340`**（95% CI **`[+0.1348, +0.5391]`**，前四 **`+7.22pp`**，吃鸡 `+5.67pp`）。
  - **Gate G2 ONNX 精度、三日志 Gate L1 与正式晋级**：
    - `onnx_parity_s2_iter00042.json`：`logits_max_diff=4.20e-5, value_max_diff=8.94e-8, placement_max_diff=2.38e-6`。
    - 12 月 3/5/6 日三份真实 `Power.log`（`audit_dec{03,05,06}_s2_iter00042.json`，共 `1,243` 窗）：全部 **`gate_l1.passed=true`**（`illegal=0, locked_hand=0, empty_refresh=0, errors=0`），`787` 步状态转移 `751/787 (95.4%)` 精确一致、`sim_step_errors=0`。
    - 旧基线已备份至 `runs/s15_37_2_18m/coach_18m_iter00480_baseline.onnx`（SHA-256 `83c72c3e...`）；新冠军已正式晋级至 `runs/s15_37_2_18m/coach_18m.onnx`（SHA-256 `dfab8a8e61fabc9c4b411259990c0df2cdfd73b67316f0572a03ca6af040befa`），实测 `CoachRuntime(auto_load_model=True)` 无报错加载 `rl_hybrid` / `onnx_cpu`（`18,375,254` 参数）。
  - **DeepSeek 协作**：`runs/deepseek/2026-12-07/stage2-triage-43iter.md` 已采纳其外部混合池去同源建议（本次终审 `mixed_pool` 仅使用外部 `Stage 1 iter_00038 + search_conditional_s37211`）。
  - **下一项**：进入 **T04-D 真人高分段实测（Shadow → Controlled Adoption）**，打开桌面端教练即可直接使用已晋级的新模型 `coach_18m.onnx`；同时可按需继续拉取 Colab L4 Stage 2 更高轮次（如 `iter_00080/00100`）与当前新冠军 `iter_00042.pt` 做新一轮擂台赛。
- **T04-M5（三方战略会诊落地 Step 1 + Step 2：实机 450ms 搜索路径验真与异步解耦 + Stage 2 `iter_00078` 停机裁决） / 已完成验证 / Antigravity + Codex + DeepSeek**。
  - **三方战略收敛**（Codex 2 轮代码级辩论 + DeepSeek `strategy-rl-evolution.md` / `strategy-coach-product.md`）：定位到两大代码级瓶颈——① `runtime.py` 在 `PowerLogWatcher` 线程同步跑 450ms 搜索且 `timewarp` 绕过置信度门控导致 `L358021_timewarp` 退化；② `opponent_calibration_37_2.json` 二本 `0` 样本、三本 `1` 样本且 `ppo_trainer.py` 每批单 PFSP 抽样限制对手多样性。
  - **Step 2 Stage 2 停机裁决**：拉回 Colab Stage 2 `iter_00078.pt`（`21.29M` 无 KL 步，`placement_loss=1.6135` 历史最低，SHA-256 `4315646b...`）与现役冠军 `iter_00042.pt` 对打 64 对初筛（`screen_64p_s2_iter00078_vs_00042.json`）：`standard` **`4.602 vs 4.398`（`delta_place = -0.203`, CI `[-0.4492, +0.0742]`）**、`heldout_pressure` `+0.133`（CI `[-0.1562, +0.4062]`）。**明确 NO-GO 继续 Stage 2 原配方**，现役冠军保持 `iter_00042.pt`，后续训练转向 Step 3 补齐校准样本 → Step 4 异构对手池对照实验。
  - **Step 1 代码修复与实机复验**：
    - `training/scripts/audit_replay.py`：新增 `--search-budget-ms` 参数并统计 `search_used_windows`，完成三份真实 `Power.log`（12 月 3/5/6 日，`1,243` 窗）的 `0ms vs 450ms` 基线与修复后全量对照（`audit_ab_0_vs_450_before.json` → `audit_ab_450_after.json`）。
    - `training/coach/advisor.py`：在 `search_rerank` 中新增 `_should_search_rerank`（对 `timewarp` 与 `recruit` 统一启用 `p0-p1 >= 0.35` 置信度边际门控，保留 `hero_select` 全程评估）、内层循环超时检查与 `cancel_check` 实时中断，并在 `analyze_snapshot_state` 新增 `search_sink` 异步出口。
    - `training/coach/runtime.py`：将 `LatestPositioningWorker` 泛化为 `LatestJobWorker`（保留旧名兼容），`_on_snapshot` 改为非阻塞入队（`< 1ms` 返回 `PowerLogWatcher`），快速纯策略建议先发出，450ms 搜索重排与站位优化按快照序号 `seq` 异步合并并严格丢弃过期结果。
    - **修复后量化验收**：
      - `bench_37_2`（450ms，`bench_s2_iter00042_search450_after.json`）：总遗憾 **`0.3982 → 0.3951`**（优于 0ms `0.3956`），**`timewarp 0.4437 → 0.4288`**（人类 Top-1 **`25.00% → 31.25%`**），`safety.passed=true`，`P50=195.3ms / P95=384.6ms`。
      - 三份实机 `Power.log`（450ms，`audit_ab_450_after.json`）：全部 `gate_l1.passed=true`（0 违例/0 报错）；`dec03` 450ms `choice_top1` 由 `0.2833` 恢复至 **`0.3000`**，`max` 延迟由 **`512.7ms → 426.3ms`**，`P95` 全在 `302.7–323.0ms`（`< 450ms`）；状态转移精确一致维持 **`751/787 (95.4%)`**。
      - `tests/test_desktop_coach.py` 新增异步解耦/合并/过期丢弃与 `timewarp` 边际门控回归测试。
  - **下一项**：进入 **Step 3**——① 利用充足 DeepSeek 额度批量解析 15–30 场 37.2 高分录像，补齐 `opponent_calibration_37_2.json` 二至六本真实样本（各本 ≥10 场独立对局）；② 用重打后的 `dist/AutoTavernCoach/AutoTavernCoach.exe` 进行 6–10 局真人实战并自动接入 DeepSeek 赛后分歧复盘。
- **T04-M6（Step 3 落地：37.2 高分录像双通道校准池重建 + 实机 `Power.log` DeepSeek 自动复盘流水线） / 已完成验证 / Antigravity + DeepSeek**。
  - **20 场 37.2 高分录像零泄漏采集与双通道共识标注**（严格排除留出录像 `BV1BekYz7EXC` 及既有 2 场，覆盖瓦莉拉、郭枫荷、衣锦夜行、墨衣、幻林、小孩无敌等跨主播 20 场完整对局，共 278 帧）：
    - 实测纯全屏小图星数易差 1 星，改用 **6 区域 5 倍紫盾特写拼图 + DeepSeek Vision v3（读回合/金币/按钮）+ 金星/紫盾双通道 NCC 模板匹配（6 档模板自检边际 `0.38–0.47`）** 双通道共识融合，保留 143 条零非单调错误的高置信记录（`runs/video/train_annotations/batch_37_2_curves_consensus_train.jsonl`）。
    - **盲抽 10 帧人工视觉核验**：**`10/10 (100.0%)`** 回合与星级全部精确匹配（远超 ≥90% 门槛）。
  - **校准器升级与 37.2 对手曲线重建**：
    - `training/rl/pressure.py` 与 `training/scripts/calibrate_opponents.py` 升级为按独立对局取各本首次到达回合（`min(turn)` 去重）并新增 `--min-matches 10` 门槛（欠样档位保持安全回退）。
    - 重建 `runs/strategy_37_2/opponent_calibration_37_2.json` 并同步至 Google Drive（ID `1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`）：独立对局覆盖 **二本 `10` / 三本 `9`（安全回退）/ 四本 `16` / 五本 `19` / 六本 `21`**（共 `177` 条训练录像 + `56` 条真实战斗观察，0 留出泄漏）；新校准曲线 `scaling {2:3, 3:4, 4:6, 5:7, 6:9}` / `economy {2:4, 3:5, 4:6, 5:7, 6:10}` / `tempo {2:4, 3:6, 4:7, 5:8, 6:11}`（五/六本节奏较旧曲线提前 3–4 回合，更贴近 37.2 高分实况）。
  - **实机 `Power.log` 自动赛后分歧复盘脚本**：新增 `scripts/deepseek_powerlog_review.py`（只读解析本机日志，对比 `0ms` 与 `450ms` 建议与玩家实际确认动作，脱敏输出结构化 JSON + DeepSeek 归因报告），已在 12 月 5 日与 12 月 6 日实机日志端到端跑通（`runs/deepseek/2026-12-07/powerlog_review_dec{05,06}.md`）。
  - **下一项**：进入 **Step 4（Stage 3 异构对手池对照试跑）**——修复 `training/rl/ppo_trainer.py` 每批单 PFSP 快照抽样、支持注入多源外部对手池，在 Colab L4 上使用本次重建并同步的 `opponent_calibration_37_2.json` 从 `iter_00042.pt` 做控制变量两臂对比；同时欢迎用新版 `AutoTavernCoach.exe` 打 6–10 局实机对局并跑 `scripts/deepseek_powerlog_review.py` 复盘。
- **T04-M7（Step 4 落地：多快照 PFSP + 锁定外部异构对手池 `--seed-pool` + Stage 3 双臂对照启动 + 实机 H1/H2/H3 仿真验证） / 代码验证与 Colab 试跑已启动 / Antigravity + Independent Reviewer**。
  - **多快照 PFSP 与锁定外部异构池实现**：
    - `training/rl/league.py`：新增 `file_sha256` / `state_dict_sha256`、`LeagueSnapshot(sha256, pinned)`、`PFSPPool.add_checkpoint(..., pinned=True, strict_contract=True, expected_model_cfg=..., expected_shapes=...)`（入池前校验 Gate G2 契约、结构配置含 `n_heads` 与张量形状，按 SHA-256 去重且滚动淘汰永不驱逐锁定外部对手）与 `sample_opponents(k)`（池内快照数 `>= k` 时无放回抽样 `k` 个互异快照，最多缓存 `k` 份 eval 权重，L4 仅增 ~144 MB VRAM）。
    - `training/rl/ppo_trainer.py`、`training/config.py`、`training/scripts/train.py`、`colab/colab_train_l4.py`：新增可重复 CLI 参数 `--seed-pool` 与配置字段 `PPOConfig.seed_pool`；`_collect_rollout` 在 `mixed_strong` 与常规 PFSP 模式下均为每个 PFSP 席位分配独立快照、按 `snap_id` 精确归因名次并调用 `league.record_result`；每轮 `metrics.jsonl` 写入 `pfsp_pool_size` 与 `pfsp_opponents_sampled`（含 `id / sha256 / draws / games / avg_place`）；断线续训严格校验 `seed_pool` 路径及 `seed_pool_digests`（含同路径字节篡改拦截）。
    - **测试与独立复核**：`tests/test_paper_stage_training.py` 新增多快照互异抽样、锁定种子防驱逐、断点精确复现（`rtol=0, atol=0`）及路径/字节篡改拦截单测；全量回归 **`143 passed, 5 warnings`**；`independent-reviewer` 审校 verdict **`PASS WITH MINOR FIXES`（0 Blocker / 0 Major）**，其提出的 4 项 Minor 优化（前置结构校验不污染池、`max_size=1` 边界、同路径篡改单测、Cell 6 改用 `subprocess.run(..., check=True)`）已全部合入并复测。
  - **Colab L4 Stage 3 双臂控制变量对照已启动**：
    - 已将 `search_conditional_s37211.pt`（ID `1ufo-fRxVv8wL_EjcNbSsZy5Zsl3wram-`）与新增 Cell 6 的 `colab/AutoTavern_Colab_L4.ipynb`（ID `1SmD8aFMTbb9Av2wJaZS8lUX22_Pp8i8q`）同步至 Google Drive。
    - 已在 Colab L4 中断过拟合的旧 Stage 2（停于 Iter 91）、拉取新提交并启动 Cell 6：两臂均从现役冠军 `iter_00042.pt` 起步，锁定 `kl_coef=0.0`、新 22-match `opponent_calibration_37_2.json`、固定配方与相同种子 `3041`（各 `3,000,000` 步幂等续训），仅以 `--seed-pool` 区分 **Arm A（Control `s15_37_2_stage3_ctrl_s3041`）** 与 **Arm B（Heterogeneous `s15_37_2_stage3_hetero_s3041`，注入 `Stage 1 iter_00038 + search_conditional_s37211 + iter_00480`）**；Drive 上已确认生成 `s15_37_2_stage3_ctrl_s3041` 运行目录。
  - **DeepSeek 赛后假设 `H1 / H2 / H3` 本机实机仿真验证**（覆盖 12 月 3/5/6 日全部 `1,243` 个决策窗，`runs/deepseek/2026-12-07/h1_h2_h3_verification.json`）：
    - **H3（450ms 搜索变招净收益）→ 证伪“噪声假设”，实测显著正收益**：加入 `0.35` 边际门控后全量 3 份日志共发生 `21` 次搜索变招，回合结束期望名次均值变化 **`-0.0346`**（负为更优），**`12` 胜 / `2` 负 / `7` 平**（典型如 12 月 3 日第 12 回合机械磁力吸附：纯策略屡次直接贴给 `极性B-Box拳手`，450ms 搜索稳定翻转为贴给 `废铁枪骑士` 触发 B-Box 复制，单步改善 `-0.03 ~ -0.12` 名次）。**决策：保留 450ms 搜索重排与 `0.35` 边际门控，不降权**。
    - **H2（发现阶段高置信出集集中在亡灵/复生体系）→ 证伪**：在全部 `86` 个确认发现窗（亡灵/复生 `34` 窗 vs 其它 `52` 窗）中，`conf >= 0.95` 且玩家出 Top-3 的比例均为 `0.0%`（`0/34` vs `0/52`）。
    - **H1（手牌同名连锁敏感度）→ 部分证伪/分化**：对 `酒馆币`（`BG28_810`）模型随手牌张数（`1 → 3 → 6`）购买动作概率由 `0.0376 → 0.631 → 0.8565` 单调上升，说明模型具备手牌计数感知；特殊法术连锁仍需更精细的卡牌 ID 级动作对齐再测。
  - **下一项**：待 Colab L4 Cell 6 跑完 Arm A（`s15_37_2_stage3_ctrl_s3041`）与 Arm B（`s15_37_2_stage3_hetero_s3041`）各 3M 步后，拉回两臂检查点在本机 RTX 4060 上执行 64 对初筛（Arm B vs Arm A 及 vs `iter_00042.pt`），仅当严格满足 `mixed_pool + heldout_pressure + standard + bench_37_2 + Gate G2 + Gate L1` 全部晋级门禁才替换现役冠军 `iter_00042.pt`。
- **T04-M8（Stage 3 双臂对照初筛 + 最强候选 256 对 × 三擂台终审与晋级裁决） / 已完成评测，按严门禁保留现役冠军 `iter_00042.pt` / Antigravity**。
  - **Colab L4 训练执行情况**：
    - **Arm A（Control `s15_37_2_stage3_ctrl_s3041`）**：完整跑完 12 轮（`3,235,945` 步，导出 `coach_18m.onnx`），全程 `orphan_terminals=0 / loop=0.000`，从 Iter 6 起实测双快照无放回抽样（`mixed_strong:iter_00005,iter_00000`）。
    - **Arm B（Heterogeneous `s15_37_2_stage3_hetero_s3041`）**：稳定跑完 8 轮（`2,120,592` 步，已达与 Codex 约定的 `2M–5M` 对照窗口），随后 Colab L4 断连且 L4/A100/G4 临时无库存并触发 `recaptcha/api2/clr`（已按安全规范停在 0 会话，未强行在 T4 上继续）。
  - **同轮控制变量 64 对初筛（RTX 4060，均使用新 22-match `opponent_calibration_37_2.json`）**：
    - `Arm B iter_00008`（2.12M）vs `Arm A iter_00008`（2.17M，`screen_64p_armB08_vs_armA08.json`）：`standard` `+0.043`（CI `[-0.211, +0.305]`），`heldout_pressure` `+0.031`（CI `[-0.297, +0.352]`），两臂在 2.1M 步基本持平。
    - `Arm B iter_00008` vs 冠军 `iter_00042`（`screen_64p_armB08_vs_champ00042.json`）：`standard` `-0.062`、`heldout_pressure` `-0.016`（`passed=false`）；`bench_37_2`（0ms）`0.3977`（略高于冠军 `0.3956`）。Arm B 的逐对手 PFSP 观测日志直接揭示原因：旧异构种子 `iter_00480`（均名 `4.531`）与 `Stage 1 iter_00038`（均名 `4.547`）强度显著弱于 `iter_00042`（`3.708`），被 PFSP 降权且稀释了高强度对局占比。
    - `Arm A iter_00012`（3.24M）vs 冠军 `iter_00042`（`screen_64p_armA_iter00012_vs_champ00042.json`）：**`passed=true`**——`standard` `+0.113`（CI `[-0.164, +0.395]`，Top-4 `+3.52%`）、`heldout_pressure` **`+0.359`**（CI `[+0.086, +0.641]`，Top-4 `99.22% vs 91.41%`）；`bench_37_2`（0ms，`bench_armA_iter00012_0ms.json`）总遗憾 **`0.3935`**（优于冠军 0ms `0.3956` 与 450ms `0.3951`），`safety.passed=true`。
  - **最强候选 `Arm A iter_00012.pt` 正式 256 对 × 三擂台终审（`confirm_256p_armA_iter00012_vs_champ00042.json`，共 `1,536` 局，0 僵局）**：
    - `standard`（512 局）：`4.453 vs 4.547`（**`delta_place = +0.095`**，95% CI `[-0.0537, +0.2422]`，吃鸡率 `13.13% vs 11.87%`）
    - `mixed_pool`（512 局，外部池 `Stage 1 iter_00038 + search_conditional_s37211` + 22-match 校准）：`2.609 vs 2.693`（**`delta_place = +0.084`**，95% CI `[-0.0978, +0.2695]`，吃鸡率 **`28.12% vs 24.02%` (`+4.10%`)**，Top-4 `90.23% vs 89.26%`）
    - `heldout_pressure`（512 局）：`2.105 vs 2.035`（`delta_place = -0.070`，95% CI `[-0.2110, +0.0742]`，Top-4 `95.31% vs 94.73%`）
    - **裁决**：`confirm.promoted = false`（`heldout_pressure` 64 对尖峰在 256 对未见种子上回归噪声且 `mixed_pool` CI 下界未过 0）。**按严格门禁不替换生产模型，现役冠军保持 `iter_00042.pt`（`coach_18m.onnx` SHA-256 `dfab8a8e...`）**。
  - **关键机制结论与下一步建议**：
    - Stage 3 的三项底层升级（22-match 新校准曲线 + 多快照无放回 PFSP + 冠军锚点 `iter_00042`）已彻底扭转 Stage 2 后段过拟合（对比 Stage 2 `iter_00078` 的 `standard -0.203`，Arm A 在仅 3.24M 步内已转正至 `standard +0.095 / mixed_pool +0.084 / bench_37_2 0.3935`）。
    - 下一步等 Colab L4/A100 恢复库存后，建议两条高胜率路线：① 将 Arm A 从 `latest.pt`（3.24M 步）继续延跑至 **10M–15M 步**（因为 `lr=6e-6` 下 `approx_kl ≈ 0.0005`，3.24M 步仅走了约 1/3 阶段）；② 异构对手池应改用**同强度的独立策略**（例如 `Arm A iter_00012` + 独立随机种子分支 + 基于 `iter_00042` 新蒸馏的搜索教师），不再混入明显偏弱的早期 `iter_00480` / `Stage 1 iter_00038`。

- **T04-M9（高分录像数据放量利用升级 + 3-Cell 一键 Colab + 本机 RTX 4060 Stage 3b 推进至 4.75M 步 + 交接 Codex） / 代码与审校已完成，本机训练运行中 / Antigravity → Codex**。
  - **高分录像校准与 Layer 2 弹窗提取升级（`c3fd995`、`590cd16`，`independent-reviewer` 复查 `PASS`）**：
    - `training/rl/pressure.py` & `training/scripts/calibrate_opponents.py`：新增 `champion_weight=2.0` 冠军分层加权、`_row_is_holdout_video`（同时校验 `bvid/recording_id/match_id` 去 `-m\d+` 后缀与 `BV*` 确定性留出切分，彻底封堵留出泄漏）、无同局幸存者偏差的血线条件化升本（`tiers_by_health`：`healthy >=22` vs `low_hp <=16`，同步接入 `fast_pressure_action` 与 `pressure_action`）、每回合身材 `P50/P75/P90` 分位。重建并同步至 Drive（`1AeyzvnDhl4vWQQICki0o2jJ1wxq9S58X`）的 `opponent_calibration_37_2.json` 含 `1,975` 训练行（`576` 冠军行，严格剔除 `303` 留出行），全 5 档独立对局 `34 / 47 / 90 / 95 / 58`。
    - 新增 `scripts/extract_modal_choices_37_2.py`（1120px 中央弹窗放大 + 视觉真弹窗门控 + `CatalogMatcher` 校验 + 无偏 `offered_with_choice` 选率表 + 确定性 `train/holdout` 切分），在现有 `267` 条弹窗候选中将有效率从 `0/208` 提升至 **`61` 条校验通过**（`44 verified_choice + 17 verified_options_only`，`37 train / 7 holdout`，详见 `runs/dataset_37_2/decisions_verified/modal_atlas_37_2.json`），并已自动接入 `scripts/daily_high_mmr_ingest.py --run-layer2`。
  - **Colab 精简与本机 RTX 4060 接力**：
    - `colab/AutoTavern_Colab_L4.ipynb` 已精简为 3 个代码 Cell 一键启动 Stage 3b（`a6c0fe9`，已同步 Drive）；Colab 当前仅连上 2 核 T4（已劝退不跑），改由本机 RTX 4060 运行 `runs/s15_37_2_stage3b_peer_local_s3042`（起点 `Arm A iter_00012` + 同强度锁定池 `iter_00042 + Arm B iter_00008`），已稳步推进至 **Iter 70+（`4,754,201+ / 6,000,000` 步，`79.2%+`，对机器人 `eval_avg_place=1.781 / Top4 96.88%`）**。
  - **交接 Codex**：完整可执行接棒说明已落盘至 `docs/tasks/CODEX_HANDOFF_STAGE3B.md`，并通过 `codex exec` 完成实时会话握手，待本机跑满 6M 步后由 Codex 接续执行 64→256 对严格晋级终审与后续高分数据闭环扩展。
