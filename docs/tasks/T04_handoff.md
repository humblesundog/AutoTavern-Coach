# T04 跨代理交接单

**状态（2026-12-07）**：用户已暂停训练与长评测。本次只修订方案与交接。恢复后先执行 T04-A 与 T04-B 的冒烟测试，再按 [训练优先方案](T04_training_recovery.md#训练优先方案) 继续。读取本文件、根目录 `AGENTS.md` 与当前工作区即可接手。

## 接手顺序

| 任务 | 默认执行与复核 | 实际输入与交付 | 依赖 |
| --- | --- | --- | --- |
| **T04-A 基线与机制** | Codex 执行，Gemini 复核 | 校验引擎与基线标识。跑训练管线、实战日志和录像回归。复现异常后给出可验收用例。 | 无 |
| **T04-B 训练与对手实验** | Gemini 执行，Codex 复核 | 用下列等预算命令生成两组检查点。交付启动命令、配置、模型位置、实际决策数、结果完整率和退出原因。 | 冒烟可并行，长跑等待 T04-A |
| **T04-C 独立评测** | Codex 执行，Gemini 复核 | 冻结评测种子及模型哈希，用隔离初筛和最终确认比较。保留每组配对报告和更换配方的理由。 | T04-B 检查点 |
| **T04-D 真人验收** | 双方配合，独立交叉复核 | 用小样本录像和真人同状态复盘分别核验规则、策略和站位。玩家手动操作。 | 真人验收等待 T04-C，录像抽样可并行 |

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
