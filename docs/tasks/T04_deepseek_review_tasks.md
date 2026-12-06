# DeepSeek 辅助复核工单

Codex 负责录像读写工具、训练方案、代码修改与最终验收。以下工单可独立运行。DeepSeek 只返回复核意见和证据，不负责执行训练、改仓库或接触本机录像与日志。Codex 逐项复现后决定是否采纳。

## 工单 video-qa

- **输入**：录像工具、回归测试。重点核查 `sample → draft → review → compile`。
- 构造首次升五本前后的最小时间轴，覆盖快升、慢升、持续低本、四升五同回合有其它操作、看不清等级、倒转循环跨过升本，以及升五后的决战站位。
- 检查待补项是否保留原始证据，已填字段是否被草稿覆盖。检查局面缺字段、候选不完整、多个动作匹配、版本不符时，结果是否会误入训练。检查同一实局的镜像和同一场次是否会跨训练、验证、留出。
- **验收输出**：最多 5 条问题。每条包含函数或字段名、能触发问题的最小 JSONL、目前结果与预期结果、建议归属。代码不能证明的情况标为待验证。

## 工单 library-audit

- **输入**：Power.log 解析和对手库入库源码。背景为旧导出 98 行、18 局，全部沿用记录方估计的 8,000 分档。
- 追踪阵容从真实观察、快照、数据库到 JSONL 的字段变化，明确观测回合、快照回合、对手身份和分段来源在哪一步丢失。检查战斗临时属性、陈旧阵容和同一已见阵容重复写入是否混淆统计。
- 给出去重键、版本与分段溯源字段、旧数据迁移方案，以及两条带省略信息的合成验收记录。一条是第 6 回合看到对手、第 9 回合仍带着旧观察，另一条是同局多次看到同一个对手。
- **验收输出**：按影响列出可复现的证据与最小修正，注明哪些字段需要从原始记录重新生成。结果不推断玩家实际分数。

## 工单 experiment-review

- **输入**：训练方案和暖启动采样代码。原项目用校准对手、独立考场和终局效用，论文报告约 100 万决策每迭代。两个本地约 10 万次实验没有建立稳定改善。
- 复核 24 局／约 120 窗口试采、120 局／约 800 观察扩采、50／100／200 万模拟决策的各自用途。核对训练、验证与最终留出的使用时机，排查把样本数、优化步数、训练对手同时变更导致的归因混淆。
- 用表格列出最少需要的对照。分别验证录像模仿是否有贡献、校准对手是否有贡献、增加模拟预算是否有贡献。明确每组固定量、变更量、验收指标、停止或回退条件。
- **验收输出**：最多 5 行实验表和 3 个最高优先级变量。指出哪项证据只说明单步行为一致，哪项可支持真人实战表现。

## 工单 eval-review

- **输入**：录像对照代码与训练方案。重点检查时空酒馆、技能时机、五本前经济及决战站位的指标。
- 抽查同一局的连续决策相关性，区分合法性、同状态排序、整回合顺序和名次。给出按整局聚合的口径和分项失败定义。对站位明确下家阵容观测回合及陈旧程度，并给出“已知下家”和“盲站位”两类评测。
- 为 32／128 个换座种子对给出复核办法，指出何时要多加独立训练种子或扩大真人样本。影子评估只衡量建议质量，在真人实际使用建议后才衡量名次变化。
- **验收输出**：指标表、3 个最小验收样例、会导致原有结果被误读的情形。仅依据提供的源码和方案。

## 工单 ppo-paper-audit

- **输入**：`training/config.py`、`training/rl/ppo_trainer.py`、`training/rl/rollout_buffer.py`、`training/rl/pressure.py`。
- 核查论文对齐预设（`rtx4060_paper_stage` / `colab_l4_paper_stage`）的 5 项实现：
  1. `target_batch_steps` 多 cohort 完整对局批累积：是否存在跨 cohort 轨迹污染、优势函数归一化异常、或 `complete_episode_batches` 续跑确定性破坏；
  2. `gamma=1.0, gae_lambda=0.995` 与终局名次奖励的边界计算；
  3. `kl_anchor_steps` 阶段释放逻辑：检查 `total_steps` 更新顺序、首轮与释放边界是否精准、续跑后是否保持一致；
  4. `opponent_mix="mixed_strong"` 席位划分、PFSP 胜率回写以及 `fast_pressure_action` 读取 `obs["features"]` 偏移量是否存在越界或语义错位；
  5. `build_calibration_from_sources` 是否严格排除非 `train` split 防止 holdout 泄露。
- **验收输出**：按严重级别（P0/P1/P2）列出可复现问题与精确行号/函数名，最多 6 条；无明确代码证据的项标为待验证。

## 工单 edge-case-synth

- **输入**：`training/data/powerlog_parser.py`、`training/scripts/calibrate_opponents.py`、`docs/tasks/T04_handoff.md`。
- 针对 37.2 高风险实战边界（伊特努丝 45 币解锁前后、时空币与招募币分离、4 选 1 选英雄、高分录像仅 `train` split 校准防泄露）设计 4 条最小合成验收样例，标注触发条件与预期断言。
- **验收输出**：4 条可直接转写成 pytest 的最小样例，不能声称运行过测试。

## 工单 experiment-triage

- **输入**：`docs/tasks/T04_training_recovery.md`、`docs/tasks/T04_handoff.md`、`training/eval/arena.py`。
- 审查当前 64/256 对评测统计检验力、训练内评估与独立考场的职责隔离，指出仍可能造成误判的 3 个最高风险点及最小修正建议。
- **验收输出**：最多 3 条高优先级诊断，仅基于所提供源码与方案。

## 接入与运行

复核脚本通过 DeepSeek API 发送工单正文和固定的工作区文件清单。它在本地保存回复，实际代码执行与验证由主代理完成。Python 标准库即可运行。密钥按优先级读取：进程环境变量 `DEEPSEEK_API_KEY` → Windows 用户环境变量 → 仓库根目录本地 `.env`（已被 `.gitignore` 严格忽略，严禁提交到 Git）。先用 `--dry-run` 核对文件清单与字节数。

```powershell
.venv/Scripts/python.exe scripts/deepseek_t04_review.py video-qa --dry-run
.venv/Scripts/python.exe scripts/deepseek_t04_review.py video-qa --output runs/deepseek/video-qa.md
```

如果只需要临时在当前 PowerShell 调用，可以无回显地输入密钥。运行结束后可清除该进程变量。

```powershell
$deepseekInput = Read-Host 'DeepSeek API key' -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $deepseekInput).Password
Remove-Variable deepseekInput
```

若希望由当前 Codex 代跑，可在 Windows「编辑帐户的环境变量」里设置同名**用户变量**，只在本机输入。脚本优先读取进程变量，Windows 上也可以读这个用户变量。只需告知 Codex 已配置。API 余额按实际调用消耗，脚本每次运行一单，每单最多 3,500 输出令牌（Token），默认 DeepSeek Flash。模型版本和价格以官方页面为准。[DeepSeek API](https://api-docs.deepseek.com/) · [模型与价格](https://api-docs.deepseek.com/quick_start/pricing)

如果将来要让 DeepSeek 自己读写仓库并运行命令，可复用本机 Codex CLI 作执行框架（Harness），按子进程指定 DeepSeek 模型提供商。API 密钥只提供模型访问，仓库和命令权限由执行框架提供。这批复核使用 API 与限定文件清单，无需下载专用 DeepSeek Harness。[DeepSeek 的 Codex 接入文档](https://api-docs.deepseek.com/quick_start/agent_integrations/codex/)
