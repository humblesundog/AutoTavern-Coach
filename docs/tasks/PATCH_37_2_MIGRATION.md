# 任务书：TavernGym 自行升级至酒馆战棋 Patch 37.2（第 15 赛季：扭曲帝国）

> **给新窗口 Antigravity 的执行说明**：
> 你接手的是同一项目仓库（`C:\Users\iris\.gemini\antigravity\scratch\AutoTavern-Coach`）。先阅读根目录 [AGENTS.md](../../AGENTS.md) 与 [docs/PATCH_37.0.2.md](../PATCH_37.0.2.md) 了解规范和上游上次升级方式，再按本文档的 **M1 → M4** 分阶段推进。
> **分支与权限覆盖**：本任务属于 `AGENTS.md` 第 1 条允许的 **patch-update task**，**已授权在独立分支 `feat/patch-37.2` 上修改 `crates/taverngym/`**；严禁直接向 `main` 推送，以保留 `main` 与上游 `MCG-NJU/AutoTavern` 同步的能力。

---

## 一、项目现状与已有资产（无需重做）

1. **训练、教练与 UI 底座已全部就绪并验证通过**：
   - 本地 Python 3.12 虚拟环境 `.venv`（含 `torch 2.6.0+cu124`、`onnx`、`onnxruntime`、`maturin`）、Rust `1.98.1`、RTX 4060 8GB 均已就绪，全套 18 项 `pytest` 与前端构建均通过。
   - 已有 **18M 预训练底模（37.0.2，50 轮 / 734k 步）**：`runs/base_18m_37_0_2/checkpoints/latest.pt` 及 0 显存模型 `runs/base_18m_37_0_2/coach_18m.onnx`。
   - 已有跨版本权重热迁移工具：[training/scripts/transfer_weights.py](../../training/scripts/transfer_weights.py)（按 `CardID` 对齐老卡 Embedding，复用 8 层 Transformer 主干与动作头）。
2. **37.2 客户端数据与卡图已部分落地**：
   - HearthstoneJSON 最新客户端 Build 为 **`258741`**（Patch `37.2`）。
   - 已拉取 `351` 条 `BG37_*` 中英文结构化数据至 `data/patch_37_2_cards.json`（含 `66` 张新酒馆随从、`9` 张新酒馆法术、`2` 位新英雄及技能、`51` 条附魔），并已下载全部 `300/300` 张新卡图至 `data/art_cache/art/`。
   - **注意**：如需对比老卡改动与退环境名单，需从 `https://api.hearthstonejson.com/v1/258741/{zhCN,enUS}/cards.json` 拉取全量表（`data/patch_37_2_cards.json` 目前只含 `BG37_*` 前缀）。
3. **引擎里已内置时空酒馆代码**：
   - `crates/taverngym/src/content/tw_*.rs`（8 个时空模块）与 `crates/taverngym/tests/tw_engine.rs` 已存在，可直接复用并按 37.2 规则微调。

---

## 二、核心目标与硬约束

### 目标
将 `crates/taverngym/` 模拟器从 `37.0.2.256589` 升级至 `37.2.258741`（Season 15: Warped Empire），保持下游训练框架、教练后端和前端 UI **零破坏性改动**，最终完成 18M 底模热迁移并验证可开训。

### 硬约束（必须遵守）
1. **保持老卡 `cid` 顺序不变**：`crates/taverngym/data/cards.json` 原有的 `3,983` 条记录按原顺序保留，只在末尾追加 `BG37_*` 新卡。这样既不破坏既有测试，也能让 `transfer_weights.py` 无损对齐老卡向量。
2. **保持公共 Python 接口与观测/动作契约兼容**：尽量保持 `N_ACTIONS=245` 及 `taverngym.layout()` 导出结构稳定（`Resilient` 可评估复用退场的 `Stealth` 关键词位，避免无谓改动外部结构）。
3. **增量可编译、增量可测**：未实现规则的新卡先标 `implemented: false`（引擎自动过滤不出池），确保每个里程碑与每个种族批次结束后 `cargo test` 均全绿。
4. **规则来源需核对官方依据**：服务端规则（退环境清单、时空酒馆第 6/9 回合机制、`Resilient` 受伤减半向上取整、`Mission` 一次性目标、`Elemental Invocation` 临时关键词）须结合暴雪官方 37.2 补丁日志核对，不臆造数值。

---

## 三、分阶段执行计划（M1–M4）

### M1：全量卡表差异分析与 `cards.json` 更新
1. 从 `main` 切出新分支：`git checkout -b feat/patch-37.2`。
2. 编写脚本对比 `crates/taverngym/data/cards.json` 与 HearthstoneJSON `Build 258741`（`zhCN` + `enUS`），输出一份清晰的 **37.2 差异报告**（新增卡、退环境卡、回归卡、数值/星级/描述变更卡），先供用户确认范围。
3. 参照 `tools/gen_carddb.py` 与 `tools/overlays/37.0.2.json` 的格式，生成 `tools/overlays/37.2.json` 并更新 `crates/taverngym/data/cards.json`（保留原 3,983 顺序 + 末尾追加新卡），同步更新版本号常量。
4. **验收**：`cargo check` 通过，差异清单清晰可读。

### M2：赛季机制切换与 3 个新关键词内核实现
1. 在 `crates/taverngym/src/{config,flow,state,recruit}.rs` 中关闭饰品（Trinkets）与黑暗赠礼（Dark Gifts）赛季开关，启用内置的 **时空酒馆（Timewarped Tavern，第 6、9 回合）**流程。
2. 在 `types.rs` / `combat.rs` / `spells.rs` 中实现：
   - **`Resilient`（强韧）**：受到攻击伤害减半向上取整（`(dmg + 1) / 2`）；
   - **`Mission`（使命）**：随从一次性目标计数与完成奖励触发框架；
   - **`Elemental Invocation`（元素祈愿）**：酒馆法术对元素附加临时关键词至下回合。
3. **验收**：新增机制单元测试并跑通 `cargo test`。

### M3：按种族分批实现 77 张新卡与回归测试
1. 将 66 张新随从按种族拆批（恶魔、机械、野兽、龙、鱼人、海盗、野猪人、元素、亡灵、娜迦、中立），外加 9 张酒馆法术、2 位新英雄（`Eternus`、`Vanessa the Ringleader`）和 1 位新神明（`N'Zoth`）。
2. 每批写完后将对应卡置为 `implemented: true`，参照 `crates/taverngym/tests/patch_3702.rs` 编写 `tests/patch_3720.rs` 单元测试。
3. **验收**：每批提交前 `cargo test` 全绿；全部完成后跑随机并发压力局（`BatchEnv` 多局跑满无 panic）。

### M4：重编扩展、热迁移 18M 底模并验证开训
1. 编译安装新扩展：`.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e ".[test]"`。
2. 刷新卡表特征缓存：`python -X utf8 -m training.scripts.prepare_cards --force`。
3. 热迁移 18M 底模：
   ```bash
   python -X utf8 -m training.scripts.transfer_weights \
     --src runs/base_18m_37_0_2/checkpoints/latest.pt \
     --out runs/s15_37_2_18m/checkpoints/latest.pt
   ```
4. 跑全量 Python 测试：`python -X utf8 -m pytest tests/test_smoke.py tests/test_batch.py tests/test_training_pipeline.py -v`。
5. 跑 3 轮 `smoke` 冒烟 + 1 轮 `rtx4060_18m` 验证显存、Gate G2 与 ONNX 导出全通，汇报就绪状态。
