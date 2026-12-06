# 37.2 training recovery and live replay

Use the local 8 GiB RTX 4060. Train on the simulator. Real-client coaching reads local Power.log.

## 训练优先方案

目标是在 37.2 可复现地训练出更强的教练策略，并通过独立模拟、关键机制及高分段真人对照。主训练数据由 TavernGym 批量生成，近端策略优化（Proximal Policy Optimization，PPO）使用完整对局的终局名次。原项目的主要收益之一来自校准对手和独立考场。本地约 10 万次决策的恢复实验尚未建立稳定改善。先比较对手构成，再决定增加训练量或改策略。[AutoTavern 论文第 6 节](https://arxiv.org/html/2610.33845v1#S6)

| 阶段 | 操作 | 通过条件 |
| --- | --- | --- |
| T04-A 冻结基线与机制 | 记录旧检查点和引擎哈希，固定训练、开发评测和最终验收的种子。用同一套入口核查英雄选择、技能限制、时空币、五本前发育和对手观测时间。允许与 T04-B 的管线冒烟测试并行。 | 关键回归通过，能分别定位机制、输入和策略错误。正式长跑使用通过核验的引擎与检查点。 |
| T04-B 自动生成与训练 | 两组用同一起点、同一完整对局配方和相同预算。对照组用现有联赛采样（PFSP），实验组用现有前期压力和经济型对手。先各跑短程冒烟，再用同种子各跑 50 万次学习决策。每组保留末端检查点与实际步数。 | 两组都收集到有效的终局结果，记录实际对手席位、步数、训练中断与恢复。开发考场若方向反复或机制退步，先查对手质量、奖励和策略输入。 |
| T04-C 独立评测与追加预算 | 先用 32 对换座种子做开发初筛。领先配方用另一个训练种子复跑，并在 128 对新种子上独立确认。只有出现稳定方向才把该配方按 100 万、200 万档继续训练。必要时另开等预算对照测试目标或模型输入。 | 最终考场平均名次较冻结模型改善，配对置信区间下界为正，且前四率、关键机制和五本前行动无实质退步。单次训练种子和单一对手考场的结果用于筛选。 |
| T04-D 高分段真人验收 | 玩家手动操作，教练用只读 Power.log 做影子评估（Shadow Evaluation）。同状态记录旧模型和候选的合法率、覆盖率和玩家复核。首批约 30 局作为起点，受控采用建议后再统计名次。 | 把模拟排名、真人建议质量及真人名次分别报告。经对照验证才认定可以用于高分段。 |

高分录像采取定向抽样。首轮跨至少两名主播，挑约 12–20 个关键窗口用于训练前后的诊断和验收，优先选英雄、五本前、时空商店与决战站位。已有提取工具负责筛时间点、取帧、检查缺项与模型对照。其他代理可给待人工复核的候选字段。资料缺失时标未知，玩家选择本身保留为观察。录像收集量不阻塞模拟训练冒烟和等预算实验。当前方案移除原来的 800 条录像模仿前置条件。必要的策略督导样本用模拟搜索批量生成，并单独留出评测。

对手池先用可验证的模拟策略和冻结检查点组成。后续把经验证的高分段统计用于校准升本节奏、分阶段战力和阵容构成。只有确认强对手进入训练轨迹才把结果归因于对手校准。关键机制问题沿正常测试入口修复。策略分歧用跨种子和对手的反事实对照检验。录像仅对照分类、缺项和观测年龄，个人分数与对局平均分分别记录。

首轮预先约定混合压力考场为主要考场。开发初筛若平均名次改善约 0.15 位且常规考场方向一致，进入第二训练种子验证。最终确认要求主要考场改善至少 0.15 位且配对区间下界大于零，常规考场前四率点估计下降不超过 3 个百分点，并通过 T04-A 的关键机制回归。区间跨零或两次训练方向不一致时保留基线。0.15 位和 3 个百分点是候选晋级阈值，真人可用性另由 T04-D 验收。

跨代理任务、接手状态和可重复命令集中记录在 [T04 交接单](T04_handoff.md)。后文的旧实验及诊断记录作为历史证据使用。

现有 `data/opponent_library_real.jsonl` 有 18 局的 98 行，标注全部落在 8,000 分档。入库代码把玩家分档估计附给所有对手，并用快照回合写入阵容记录。对手可能在更早回合才被看到。校准前先按真实观测回合和对手身份去重，记录分档来源，累积有分段证据的独立实战，避免把旧阵容当成当回合数据。[入库实现](../../training/data/match_store.py)

DeepSeek 复核后用临时数据库复现：同一对手第 6 回合被观察的阵容同时出现在第 6、9 回合快照，旧导出写成两条，并丢失对手身份和实际观测回合。现在按同局、同一对手、实际观测回合去重，只用当回合直接记录的非空阵容更新库。第 9 回合仍能在复盘中看到那份旧阵容，阵容年龄为 3 回合。旧库保留，真人阵容评测会检验对战日志来源与精确版本，缺失回合不借用邻近回合。

本地旧数据库的 98 条非空阵容快照都缺实际观测回合。改用 12 月 3–6 日三份日志重解析，得到 14 局、56 条确认观察，其中 13 局有阵容覆盖。分段信息全部未知。此数据覆盖第 1–14 回合，每回合仅 1–5 条，只用于流程和普通对照验证。用 `training.scripts.finetune_real_meta --logs` 传入明确属于目标补丁的文件，Power.log 本身未提供可核验的版本标签，无选择地扫描旧日志会混入上一补丁。新产物在 `runs/strategy_37_2/opponents_observed_v3.jsonl`。

真人阵容对打目前用于诊断。一次战斗的胜负概率与整局名次的价值目标不同，因此继续训练入口已停止用单战斗胜率更新 PPO 的整局价值头。正式的校准对手实验仍需把经证实的对手强度接入训练轨迹。

旧检查点 `iter_00480.pt` 完成了 12 个同回合阵容对打样本，候选回合为第 3–9 回合，平均模拟单战斗胜率为 55.6%。对手分段未知。该结果用于确认新库到评测的链路可以运行，不能给模型定段位。结果在 `runs/strategy_37_2/observed_v3_original_same_round.json`。

复核配方时分开归因。录像贡献固定起点、优化步数和模拟样本池；对手贡献固定起点、训练决策数和种子，只换对手；训练量贡献固定配方和对手，只比较沿同一训练轨迹保存的预算档。32 对属于初筛，区间跨零记为未决；结论使用独立种子和放大评估。站位按已见下家、仅有旧观察、无下家观察分别统计，避免把陈旧数据造成的覆盖不足当成排序失败。

## 录像决策提取模块

`training.scripts.video_decisions` 使用标注的稀疏时间点。`frames` 对本地录像只输出指定帧，重复时间点只解码一次，默认宽度上限为 1080 像素。公网直播直接填写来源链接和时间点。每个标注用一行 JSON（JSON Lines，JSONL）。至少记录 `source`、`match_id`、`patch`、`split`、`before_ms`、`after_ms` 和 `before`。牌面采用项目卡牌 ID。`after` 是操作后的可见变化；逐帧确认两个画面只差一个操作时，可加 `adjacent_action: true`。明显的选英雄、使用技能打开菜单、发现入手及购买可从两帧标注推断。其它操作用 `decision` 直接标记，比如 `{"kind":"refresh"}` 或 `{"kind":"buy","slot":0,"card_id":"BG35_814"}`，位置从 0 开始。缺字段记在 `missing`。本模块不做通用自动识别画面文字（Optical Character Recognition，OCR）。

候选时间轴每行先填 `match_id`、`turn`、`kind`、`before_ms`、`after_ms`。`sample` 每局默认最多保留 18 个窗口，可用 `--max-per-match` 调整。常规发育填写 `tier_before`，升本另填 `tier_after`，也可直接使用 `before.tier` 和 `after.tier`。在首次升五本前，每回合最多保留一处发育决策（`opening`、`upgrade`、`buy`、`refresh`、`freeze`）。四本升五本优先占用该回合的发育名额。从未升到五本的对局，常规决策到出局或结束前仍可按优先级入选。常规窗口的酒馆等级看不清时留待补录。

选英雄（`hero_select`）、第 6／9 回合与英雄触发的时空酒馆（`timewarp`）在整个对局都可入选。技能只选早按或晚按会改变收益的时点（`hero_power_timing`），每局最多两处。保留转阵（`pivot`）、改变路线的发现（`key_choice`）、根据已见下家调整站位（`positioning`）和决战调整（`final_adjustment`）。电表倒转只留启动（`combo_start`）、一次代表循环（`combo_loop`）和停止时选择（`combo_exit`），其余标为 `combo_active` 的重复买卖跳过。最终站位的记录要带上当时看见的敌方阵容及其回合，后续交给独立站位评估。

```powershell
uv pip install --python .venv/Scripts/python.exe imageio-ffmpeg
.venv/Scripts/python.exe -m training.scripts.video_decisions sample timeline.jsonl runs/video/selected.jsonl
.venv/Scripts/python.exe -m training.scripts.video_decisions frames local.mp4 runs/video/sampleframes --annotations runs/video/selected.jsonl
.venv/Scripts/python.exe -m training.scripts.video_decisions draft runs/video/selected.jsonl runs/video/annotations.jsonl --source local.mp4 --recording-id session-01 --split train
.venv/Scripts/python.exe -m training.scripts.video_decisions review runs/video/annotations.jsonl
.venv/Scripts/python.exe -m training.scripts.video_decisions compile docs/tasks/T04_guo_video_example.jsonl runs/video/guo.jsonl
.venv/Scripts/python.exe -m training.scripts.video_decisions review runs/video/guo.jsonl --output runs/video/guo_review.json
.venv/Scripts/python.exe -m training.scripts.video_decisions compare runs/video/guo.jsonl runs/s15_37_2_18m/checkpoints/iter_00480.pt
```

`draft` 写出待补证据的标注草稿，`review` 在编译前检查缺项，编译后按决策类型报告训练可用、只用于评估、站位专项和待补样本。`compile` 用当前模拟器检查版本、动作的唯一性和合法性，保存引擎哈希。不完整行保留来源和观测。`compare` 默认用 `holdout` 和画面确认的候选，调参用 `--split validation`。`--mask simulator` 是使用模拟器合法动作的单独诊断。统一标注清单给同一实局的片段和镜像分配同一个 `match_id`，同一录制场次填写同一个 `recording_id`。训练、迭代验证和最终验收用统一清单核对重复身份。暖启动可加 `--demonstrations 已编译的.jsonl`，只纳入可核验的 `train` 项和画面确认的候选（`visible_alternatives`，完整菜单可自动得到选择集）。受控混合实验的两组同时设置 `--samples-per-epoch`，日志记录实际抽到的录像样本数。站位保留作独立评估。示例两行因第五种族未确认，均为不完整记录。

[DeepSeek 辅助工单与接入说明](T04_deepseek_review_tasks.md)

郭枫荷的梵妮莎首回合在约 03:25 花 2 金币使用战术利刃，选择无害的骨颅，首战画面中的骨颅是 3/3，与剩余 1 金币买香蕉果盘后加成一致。把未知种族逐一替换为七种合法候选时，四个模型都把英雄技能排第四、把骨颅排在发现选项的第三位。这是对未知种族的敏感性核查，两个动作均合法。另用本地 Power.log 确认梵妮莎的技能实体随购随从更新发现等级。录像规则检查与策略检查采用独立记录。[郭枫荷回放](https://www.bilibili.com/video/BV1kZCczeEjG/?t=180)

瓦莉拉 13,400 分回放第 6 回合确认五张选项，费用为 2、2、1、1、1 枚时空币。他用 2 枚时空币拿了时空扭曲摧心怪和时空扭曲侍战者，返回普通酒馆时有 9 金币，购买先后仍未知。回放接口现可用 `recruit_gold` 保存独立确认的普通金币，显式零时空币时不能把普通金币用于购买。两种购买顺序都通过机制测试。第 9 回合只能确认菜单和中途一次拖牌，继续作为未完成观察。[第 6 回合录像](https://www.bilibili.com/video/BV1BekYz7EXC/?p=1&t=374) · [第 9 回合录像](https://www.bilibili.com/video/BV1BekYz7EXC/?p=1&t=755) · [留出标注](T04_valeera_timewarp_holdout.jsonl)

对第 6 回合只使用画面上的购买选项，按剩余预算逐步重算合法动作。三种气泡枪手额外关键词假设与 28 个种族补全组合得到 84 个重建变体。旧检查点、搜索暖启动和标准续训均在 84 个变体中首选两费扣子之力。完整回报训练模型有 34 个变体首选侍战者，其余 50 个首选扣子之力。四个模型均未复现主播的购买组合。84 是同一局面的敏感性范围，购买排序差异需在更多独立对局复查。两条录像均以不完整留出记录保存，不进入训练。[原始诊断](../../runs/video/valeera_timewarp_model_sensitivity_20261205.json)

## Reference implementations

- [PrentendYan 7b3efd2](https://github.com/PrentendYan/taverngym-37.2/tree/7b3efd2e14477cafb0bd9f6f998cc45d6c7928b4) provides an independent Eternus implementation and a battle-regression gate. Compare when offers enter play, whether a purchase casts, and when its lock clears against real replays. Its preset includes custom matchmaking and hero weights, so keep this project's engine as the baseline until each rule is verified.
- [KoroLiu 3dba81d](https://github.com/KoroLiu/autoHeartStoneTavern/tree/3dba81d4b0e02f3be2ee8b3075d1df2be9da185e) demonstrates fixed-policy full-episode sampling, skipped restarted trajectories and reuse of the upstream scorer. Implement those ideas in this repo using the dynamic action layout and source-hash checks.
- [GeminiMay21 84c3f4e](https://github.com/GeminiMay21/AutoTavern/tree/84c3f4ed185d092243b175c40a66b6d922a5a41d) treats known-board positioning as a separate simulation problem. Use candidate screening followed by independent-seed paired confirmation. Its report is for fixed old-patch candidates.

## Earlier local sequence

1. Run the replay and training regression tests. Verify the live action intersection, opponent observation age, and that not-ready terminal outcomes reach a complete-episode batch. Verify pinned opponent weights after eviction and across restart.
2. Run the recovery baseline from iter_00480 as a weights-only initialization on seeds 101, 202 and 303, collecting 500,000 learner decisions per run up to a full-batch boundary. With the same seed and initialization, compare the two pressure seats using --pressure-opponents. Log any overshoot. At this stage record simulated opponent quality separately from human matchmaking strength.
3. Build independent 37.2 strategy and replay fixtures under the same patch, record allowed alternatives, and hold out a pressure profile and seed schedule. Label search demonstrations from independently reseeded, whole-turn or match rollouts. Compare search warm-start at the same learner budget.
4. Evaluate same-recipe checkpoints at 0.5M, 1M and 2M decisions. Use paired seeds and swapped seats. Report mean placement, first, top four, and late-game strategy results. Keep the old checkpoint as a reference. Export a candidate for Shadow-mode use only after it passes replay and held-out tests, then measure decisions and placement in human-operated high-rated matches.

Use a new run directory for each seed and arm. Resume an existing recovery run with the same recipe. The complete-episode training flag caps simulated episodes by the existing engine protections and reports invalid placements separately. The old checkpoints and the real client are read-only inputs to this workflow.

## Seed 101 results and next comparison

With 16 paired seeds and swapped seats, the 500,847-decision recovery baseline lost 0.672 mean placement positions to the original checkpoint (95% interval for improvement −1.109 to −0.250). At 500,246 decisions, the pressure-only arm lost 0.047 positions (−0.578 to +0.516). The first search warm start gained 0.375 positions (−0.282 to +1.047). Keep the original checkpoint as the reference for each comparison.

The revised warm start compares only actions that the teacher simulated. It uses KL divergence from the initial policy over all legal actions to retain support for untested choices. The revised warm start and the original checkpoint both passed 53 of 60 held-out strategy cases and 34 of 40 held-out Timewarp cases. The strategy teacher, evaluation cases, and Timewarp cases use separate game seeds. On a fresh set of 32 paired seeds, the revised warm start averaged 4.336 and the original checkpoint averaged 4.664. The 95% interval for improvement in mean placement was −0.148 to +0.797.

Across the 60 strategy cases, the original model's first choice fell outside the prelabelled subset 57 times. The revised warm start's first choice fell outside it 59 times. Use the 53 of 60 scores only as rankings within the tested subset. Include each compared model's preferred legal action and alternate recruit lines in the next search evaluation. The 40 Timewarp cases already compared every legal choice in each offered menu.

The next 24 strategy cases included each checkpoint's actual first choice. Both chose the same action in every case and passed 22 of 24 on these simulator labels. Separate opening cases compare all legal first decisions with native and tempo/economy continuations. The opening check keeps cases where several actions remain acceptable and verifies that the player has taken no recruit actions. Of the first 24 native cases, two had already acted under the original selection check and were excluded. All three tested checkpoints bought a minion in each of the remaining 22 cases. Native continuations rated the best available purchase above refresh in 20 of those cases.

Run `s15_37_2_recovery_anchor_s202` for approximately 100,000 learner decisions with one fixed original-model opponent and one tempo pressure opponent. Initialize from `search_conditional_s37211.pt`. Apply KL regularization against the original checkpoint with coefficient 0.1. Compare the final checkpoint against both the revised warm start and the original checkpoint on a shared new seat-swapped schedule to isolate the contribution of PPO. Expand to additional seeds and the held-out opponent profile before increasing the training budget. Repeat the Timewarp and strategy suites before any upgrade. Use human-operated high-rated matches to validate transfer to live play.

The 28,060-decision checkpoint was −0.031 places versus the revised warm start (95% interval −0.406 to +0.344) and +0.156 versus the original checkpoint (−0.438 to +0.719). Each comparison used 16 paired seeds. This early diagnostic did not establish a gain from the additional PPO training.

On 12 additional paired seeds, the same checkpoint gained 0.042 places versus the warm start when each lobby had one seat per model, two scaling opponents, and four native bots. The 95% interval was −0.667 to +0.750. The checkpoint passed 35 of 40 Timewarp cases versus 34 for the warm start. Of the 24 open strategy cases, its first choice was acceptable in 18, labelled unfavourably in one, and untested in five.

The 57,220-decision checkpoint gained 0.234 places versus the warm start in 16 pairs of all-model lobbies and 0.094 in 16 mixed pairs. Both intervals included zero. In a separate comparison with the original policy, the same checkpoint lost 0.453 places (−1.000 to +0.156). Allowing or masking board moves yielded identical measurements on that comparison's seeds. The recruit-only comparison omits the separate positioning search and applies the same move mask to both models.

The standard recovery experiment stopped at 101,153 decisions. Against the original model it gained 0.039 places in all-model lobbies (95% interval −0.367 to +0.406) and lost 0.109 in mixed lobbies (−0.563 to +0.329). Against its own warm start it lost 0.062 places in all-model lobbies and 0.484 in mixed lobbies. Each comparison used 32 paired seeds. The final checkpoint passed 34 of 40 Timewarp cases and chose an acceptable action in 21 of 24 open strategy cases (two untested actions and one unfavourable action).

The full-return arm starts from the same warm start and uses the same seed, budget, fixed opponent and pressure seat. `--undiscounted-episode-returns` sets both gamma and GAE lambda to 1 for full-episode batches. The actor then uses the terminal return minus its previous value estimate, with PPO normalization. The two arms collected 1,530 decisions and eight complete games on their common first rollout. The full-return arm stopped at 100,958 decisions. Its independent comparisons use fresh paired seeds. Loss magnitudes between the arms are measured against different value targets.

The full-return arm led the standard arm by 0.203 mean places in a 32-seed mixed-lobby test (95% interval −0.250 to +0.656) and by 0.289 in 32 eight-model pairs (−0.149 to +0.727). It trailed the original model by 0.062 places in mixed lobbies (−0.469 to +0.328) and by 0.250 in all-model lobbies (−0.586 to +0.063). It trailed the warm start by 0.141 in mixed lobbies (−0.625 to +0.359) and by 0.250 in all-model lobbies (−0.555 to +0.094). These comparisons each used 32 swapped-seat pairs with board moves masked. The full-return checkpoint scored 33 of 40 on Timewarp and selected an acceptable action in 17 of 24 open strategy cases (six untested actions and one unfavourable action). It selected the confirmed alternative in one of the nine correction holdout cases. Keep the original checkpoint as the deployment reference while expanding the replay comparison.

## 37.2 中国主播录像候选

- 瓦莉拉 12 月 5 日回放，第 1 段约 07:00 的对局画面显示个人分数 13,400。可从这一段顺序抽取完整天梯对局，包括较早出局的场次。[B 站回放](https://www.bilibili.com/video/BV1BekYz7EXC/)
- Lighting 12 月 5 日约六小时的回放。黄金棋坛两连冠可用于核验选手履历。优先抽取连续天梯局，并记录画面可见的个人分数。[B 站回放](https://www.bilibili.com/video/BV1TMCAz2ErQ/) · [赛事专访](https://news.17173.com/content/01042026/163923565.shtml)
- 郭枫荷 12 月 5 日完整教学回放。约 02:59 可见空场、3 金币和完整可见的首轮商店区域，需进一步确认候选卡牌身份与实际第一步。另有新英雄伊特努丝的讲解片段可用于复查英雄能力与时空酒馆。[B 站完整回放](https://www.bilibili.com/video/BV1kZCczeEjG/) · [伊特努丝讲解](https://www.bilibili.com/video/BV1mbCwzVEuD/) · [虎牙直播间](https://www.huya.com/139473)

同一决策只录入行动前可确认的公共信息。记录录像时间、回合、金币与时空币、英雄和技能状态、可选项、己方站位，以及玩家已经看到的下家阵容和观测回合。对比第一步与整回合的实际行动。英雄技能限制和时空酒馆的货币与合法目标按规则核对。买卖、升本、转阵和站位另记主播选择及可接受的替代操作。把完整场次按主播和日期划分，留出独立验收组。录像未展示的状态记为缺失。国内候选目前已定位，尚无可确认的同状态模型推理结果。[暴雪 37.2 版本公告](https://hearthstone.blizzard.com/en-us/news/24315645/patch-372-is-now-live-battlegrounds-season-15-new-event-and-more)

## Correction training pilot

Mine the frozen model's first recruit choice against alternatives on the same simulated snapshot. Use a new seed draw to confirm the screened alternative before keeping a two-action label. The pilot mixed seven confirmed corrections with the 180 general cases and used a disjoint nine-case verification set. Neither the initial nor the pilot policy preferred the confirmed alternative in any of those nine model-specific cases. The pilot also chose actions outside the compared shortlist in nine of the 24 strategy cases, versus zero before the pilot. Timewarp held at 34 of 40. Retain the existing checkpoint and do not infer a deployment gain from this pilot.

Eight fresh paired replays per holdout case with tempo and economy opponents retained the direction of the native-bot result in four cases, reversed it in four, and tied in one. The new correction dataset verifies every label against those opponents using a fresh 12-pair batch, rejecting the correction on a missing outcome or a nonpositive gain bound. Continue to keep independent game seeds for training and evaluation.

A second diagnostic used the frozen policy for the rest of the current recruit turn in both branches. With 12 fresh paired replays per case, four of the nine alternatives retained a positive observed mean gain, three reversed, and two tied. Only three had a positive observed mean in both this diagnostic and the pressure-opponent diagnostic. `--confirm-own-turn` uses an independent 16-pair test and rejects candidates without a positive confidence bound. It keeps the native policy in subsequent turns and does not narrow the deployed action mask beyond the coach's recruit-only mask.

The December 3 client replay covered 250 decision windows and confirmed all 207 translated action submissions, including Sprightly Scarab's Choose One and target. Six position submissions were no-ops. It also covered the temporary-gold upgrade, Holmes power, both types of board activation, and the Unmasked Identity choice. In ten Holmes choice windows, the next opponent's last warband was unavailable, so the coach withheld a recommendation.

Consult `audit_replay --compare-player` for behavioural agreement with confirmed submissions. Of the 197 confirmed recruit submissions covered in the first 250 windows, the original checkpoint agreed on 15 first and 60 top-five suggestions. The 57,220-decision checkpoint agreed on 14 and 62. This describes the moves in a single recorded session. It does not adjudicate decision quality or identify the player's skill bracket.

The replay audit also ties each logged single-choice submission to its original menu by choice and entity IDs. Across the full December 3 file, all three checked policies agreed with the player's first choice in one of the three hero menus and one of the nine Timewarp menus. The engine's allowed choices covered all twelve submitted selections. This agreement result describes the logged decisions; the held-out strategy suite separately scores simulated outcomes.

Across the full December 3 log, 31 distinct recruit rounds contained a known opponent ID and at least two friendly minions. No observed opponent board was available in 25 of those rounds. Six used observations from two to seven rounds earlier. The live positioning heading identifies the opponent's observation round directly next to the simulated result.

In those six rounds, the positioning search found no confirmed change with the available stale boards. An offline rerun using the subsequently observed combat boards found two orders that reduced simulated damage without raising win probability. The live display now reports damage reduction for this case. Reorder probability and damage estimates are drawn from the very same complete, paired combat trials used for confirmation.

The TavernBench B5 solver now counts lethal outcomes from one batched simulation, with a different combat seed for each trial. The prior implementation repeatedly simulated the same first seed. Across the eight bundled B5 cases, the mean absolute error versus the released labels dropped from 0.3191 to 0.0259 with 512 trials per case. This check verifies the score calculation against the fixed cases.
