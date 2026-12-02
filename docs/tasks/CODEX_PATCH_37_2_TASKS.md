# Codex 协同任务书：酒馆战棋 Patch 37.2（第 15 赛季：扭曲帝国）并行模块与验收标准

> **工作目录**：`C:\Users\iris\.gemini\antigravity\scratch\AutoTavern-Coach`
> **协同角色**：Antigravity 负责 Rust 模拟器内核（M1 卡表、`CardId` 扩容、M2 机制内核、M3a 常规酒馆池、M4 编译与 18M 底模迁移）；**你（OpenAI Codex）负责本文档中的 Stage 1（可立即并行，零文件冲突）以及 M1+M2 合入后的 Stage 2**。
> **先读仓库规范**：动手前务必先阅读根目录 [AGENTS.md](../../AGENTS.md) 与 [docs/api_contract.md](../api_contract.md)。

---

## 0. 全局硬约束与分支策略（验收必查）

1. **严禁直接向 `main` 提交或推送**。
   - **Stage 1（立即可做）**：请从当前 `main` 切出独立分支 `feat/patch-37.2-codex-stage1`。
   - **Stage 2（等 Antigravity 在 `feat/patch-37.2` 完成 M1+M2 后再启动）**：从 `feat/patch-37.2` 最新提交切出 `feat/patch-37.2-codex-tw`。
2. **严格遵守文件所有权边界（防止合并冲突）**：
   - **Stage 1 绝对禁止修改 `crates/` 目录下的任何文件**（包括 `crates/taverngym/` 与 `crates/taverngym-py/`）。
   - Stage 1 允许修改/新增的文件范围严格限定为：
     - `training/scripts/transfer_weights.py`
     - `training/data/powerlog_parser.py`、`training/data/sample_power.log`
     - `frontend/src/components/CardTile.tsx`、`frontend/src/App.tsx`、`frontend/src/api.ts`（仅当必要）
     - `scripts/prefetch_card_assets.py`（仅当发现兼容缺口）与 `data/art_cache/art/`（补图）
     - 新增测试文件：`tests/test_weight_transfer_37_2.py`、`tests/test_powerlog_37_2.py`
3. **合规红线（AGENTS.md §1.3）**：`powerlog_parser.py` 仅允许对本地 `Power.log` 做只读解析，严禁任何内存读写、DLL 注入或键鼠自动化。
4. **Windows / Python 环境命令约定**：
   - 本机 Python 虚拟环境路径为 `.\.venv\Scripts\python.exe`（已装好 `torch 2.6.0+cu124`、`pytest`、`httpx`、`onnx`、`onnxruntime`）。
   - 运行 Python 时始终带 `-X utf8`（例如 `.\.venv\Scripts\python.exe -X utf8 -m pytest ...`）。

---

## 1. Patch 37.2 核心背景（Codex 必须理解的业务与数据契约）

Patch `37.2.0.258741`（第 15 赛季：扭曲帝国 / Warped Empire）对 `AutoTavern-Coach` 下游链路带来 4 处实质变化：

1. **新关键词 `Resilient`（坚韧）独立加入观测与卡表特征（方案 A）**：
   - 引擎内部 `Kw::NAMES` 从 12 位扩为 13 位（末尾新增 `"RESILIENT"`，`Kw(1 << 12)`），原 `"STEALTH"`（潜行，第 6 位）保留给 3 张残存潜行卡（`BG34_604`、`BG34_Giant_039`、`BG34_PreMadeChamp_004`）。
   - **极关键：新增的 `RESILIENT` 列位于 `Kw` 末尾、`Races` / `Mech` 之前，导致后续列整体右移 `+1`！** 详见任务 C1 的精确列索引映射表。
2. **新关键词 `Mission`（使命，XML `tag 4607 = BACON_MISSION`）**：随从自带一次性目标与进度计数器，完成后获得一次性奖励。
3. **时空扭曲酒馆（Timewarped Tavern）回归**：第 6 回合（小型）与第 9 回合（大型）开放，使用临时货币**时光标记（Chronum）**购买时空扭曲卡牌；全局饰品与黑暗赠礼按钮退场（仅玛林/扣子/少数时空卡保留局部调用）。
4. **新古神神明恩佐斯（`BGFYM_009`）与新入池非 `BG37_*` 卡**：除 300 张 `BG37_*` 卡图已缓存外，`BGFYM_009`（恩佐斯）、`BG28_590`（翡翠始祖雏龙）、`BG36_305`（成长软泥怪）也将加入 37.2 单人卡表（总卡数从 `3,983` 增至 `4,288`，`N_CARDS = 4,289`）。

---

## 2. Stage 1 任务清单（可立即并行执行，零阻塞）

### 任务 C1：`training/scripts/transfer_weights.py` 跨版本精确列分割重映射升级

#### 背景与致命坑点
当前 `training/scripts/transfer_weights.py:113` 仅在 `src_tensor.shape == target_tensor.shape` 时拷贝线性层权重，否则直接 `skipped.append(key)` 导致 6 个输入投影层权重全部丢失重初始化。
另一方面，如果简单地把旧矩阵前 `old_cols` 列直接拷到新矩阵 `[:, :old_cols]`，会造成**灾难性静默特征错位**——因为 `Kw::RESILIENT` 插入在 `Kw` 末尾、`Races` / `Mech` 之前！

#### 精确列布局与必须实现的重映射表（已核对 `obs.rs` 与 `taverngym-py/src/lib.rs`）

1. **`board_proj.weight`、`opp_minion_proj.weight`**（`MINION_F`: `31 → 32`，来源 `crates/taverngym/src/obs.rs:61-80`）：
   - 旧布局 `[31]`：`[0..8 标量(8) | 8..20 Kw(12) | 20..31 Races(11)]`
   - 新布局 `[32]`：`[0..8 标量(8) | 8..20 Kw(12) | 20 RESILIENT(1) | 21..32 Races(11)]`
   - 精确重映射：
     ```python
     dst[:, :20] = src[:, :20]
     dst[:, 20] = 0.0
     dst[:, 21:32] = src[:, 20:31]
     ```
2. **`hand_proj.weight`、`shop_proj.weight`、`choice_proj.weight`**（`ITEM_F = 9 + MINION_F`: `40 → 41`，来源 `crates/taverngym/src/obs.rs:82-113`）：
   - 旧布局 `[40]`：`[0..9 ItemHeader(9) | 9..17 标量(8) | 17..29 Kw(12) | 29..40 Races(11)]`
   - 新布局 `[41]`：`[0..9 ItemHeader(9) | 9..17 标量(8) | 17..29 Kw(12) | 29 RESILIENT(1) | 30..41 Races(11)]`
   - 精确重映射：
     ```python
     dst[:, :29] = src[:, :29]
     dst[:, 29] = 0.0
     dst[:, 30:41] = src[:, 29:40]
     ```
3. **`card_enc.static_proj.weight`**（`card_static`: `66 → 67`，同时兼容可选 `66 → 68`，来源 `crates/taverngym-py/src/lib.rs:475-520`）：
   - 旧布局 `[66]`：`[0..10 kind(10) | 10..15 stats(5) | 15..26 races(11) | 26..37 assoc(11) | 37..49 kw(12) | 49..60 mech(11) | 60..65 golden+pools(5) | 65 quest_goal(1)]`
   - 新布局 `[67]`（仅加 `RESILIENT`）：在列 `49` 插入 `0.0`，旧 `49..66` 平移至 `50..67`：
     ```python
     dst[:, :49] = src[:, :49]
     dst[:, 49] = 0.0
     dst[:, 50:67] = src[:, 49:66]
     ```
   - 新布局 `[68]`（若同时暴露 `Mech::MISSION`）：在列 `49` 与列 `61` 均插入 `0.0`，旧 `0..49 -> 0..49`，旧 `49..60 -> 50..61`，旧 `60..66 -> 62..68`。

#### 实现要求
1. 在 `training/scripts/transfer_weights.py` 中抽离纯函数 `_remap_projection_weight(key: str, src: torch.Tensor, dst_shape: tuple[int, ...]) -> torch.Tensor | None`：
   - 明确识别上述 6 个 key（支持带或不带模块前缀，例如 `board_proj.weight`、`card_enc.static_proj.weight`），且**严格校验 `(src.shape[1], dst_shape[1])` 属于已知的精确迁移对**（`(31, 32)`, `(40, 41)`, `(66, 67)`, `(66, 68)`）及 `src.shape[0] == dst_shape[0]`；
   - **禁止**对未知形状变化做静默前缀拷贝（未知形状变化必须保持进入 `skipped`，避免静默污染！）；
   - 在返回值 JSON 中新增 `"remapped_tensors": list[str]` 记录哪些层走了列分割重映射，便于人工审计。
2. 保持与当前 `37.0.2` 引擎的 100% 向后兼容（同维度迁移行为完全不变）。
3. **新增单元测试 `tests/test_weight_transfer_37_2.py`**：
   - 测试 1：逐一验证 6 个权重 key 的 `(31->32)`, `(40->41)`, `(66->67)`, `(66->68)` 重映射：新增列严格全为 `0.0`，平移后的 `Races` / `Mech` / `pools` / `quest_goal` 列与原张量逐元素相等；
   - 测试 2：构造两个真实 `EntityTransformer` 实例——`old_model`（模拟 `37.0.2`：`minion_f=31, item_f=40, static_dim=66, n_cards=100`）与 `new_model`（模拟 `37.2`：`minion_f=32, item_f=41, static_dim=67, n_cards=120`），调用重映射迁移函数后，构造一组新列全为 `0` 的对应输入张量，断言 `torch.allclose(old_logits, new_logits, atol=1e-6)` 且 `torch.allclose(old_value, new_value, atol=1e-6)`，且 `skipped == []`！
   - 测试 3：验证未知的非法维度变化（如 `31 -> 35`）返回 `None` 并进入 `skipped`，不会静默截断或错位。

---

### 任务 C2：`training/data/powerlog_parser.py` 37.2 日志协议升级

#### 背景与需求
检查 `training/data/powerlog_parser.py`（当前仅包含 12 个 `KEYWORD_TAGS`，无 `RESILIENT`/`MISSION`/`Chronum`，且默认 `patch_version = "37.0.2"`）。

#### 实现要求
1. **关键词与机制标签扩展**：
   - 在 `KEYWORD_TAGS`（或规范化映射表）支持 37.2 客户端日志可能出现的坚韧标签 `RESILIENT` 与 `KEYWORD_RESILIENT`（解析输出统一归一化为 `"RESILIENT"`），以及使命标签 `BACON_MISSION`（归一化为 `"MISSION"`）。
   - 若实体的 `TAG_CHANGE` / `FULL_ENTITY` 中出现使命进度相关标签（如 `TAG_SCRIPT_DATA_NUM_1` / `BACON_MISSION`），不破坏现有字段并可保留在 `MinionSnapshot`（如新增可选默认值字段 `mission_progress: int | None = None`，保证向后兼容 `asdict` / JSON 序列化）。
2. **古神与时空扭曲酒馆状态提取**：
   - `TurnSnapshot`（或对应回合快照数据类）新增可选默认值字段：
     - `chronum: int = 0`（从玩家实体标签 `BACON_CHRONUM` / `CHRONUM` 解析，若不存在默认为 `0`）；
     - `in_timewarp: bool = False`（从玩家或 `GameEntity` 时空扭曲阶段标签如 `BACON_TIMEWARP_ACTIVE` / `BACON_IN_TIMEWARP` 或时空商店实体出现时判定）。
   - `RACE_ID_MAP` 补充 `"126": "ABERRATION"`（核对 `CardDefs.Bacon.xml`：`CARDRACE = 126` 为畸变体，当前 `powerlog_parser.py:51-63` 遗漏了畸变体枚举！）。
3. **默认版本号升级**：将 `powerlog_parser.py` 中默认参数 `patch_version: str = "37.0.2"` 更新为 `"37.2"`（不影响显式传参的旧测试）。
4. **夹具与单元测试**：
   - 在 `tests/test_powerlog_37_2.py` 编写独立测试（同时确保 `tests/test_training_pipeline.py` 全部既有测试继续 PASS）：
     - 验证含 `KEYWORD_RESILIENT=1`、`RESILIENT=1`、`BACON_MISSION=1`、`CARDRACE=126`（畸变体）、`BACON_AVAILABLE_RACES` 含 `126`、以及 `BACON_CHRONUM=2` 的合成 `Power.log` 片段能被准确解析；
     - 验证现有 `training/data/sample_power.log` 向后兼容无回归。

---

### 任务 C3：前端 37.2 徽章/时空信息适配与缺失卡图补齐

#### 实现要求
1. **`frontend/src/components/CardTile.tsx`**：
   - 在 `KW_LABELS` 中补充：
     ```ts
     RESILIENT: '坚韧',
     KEYWORD_RESILIENT: '坚韧',
     MISSION: '使命',
     BACON_MISSION: '使命',
     ```
   - 保持现有克制的极简黑白卡片风格，不改动卡片宽度与整体布局。
2. **`frontend/src/App.tsx`（及 `frontend/src/api.ts` 若有类型定义）**：
   - 检查局内/沙盘视图中玩家资源栏（目前显示铸币、星级、血量、护甲等）：当后端返回数据包含 `chronum`（> 0）或当前处于 `Timewarp` 待选状态时，优雅展示一枚「时光标记（Chronum）」胶囊徽章；当该字段不存在或为 `0` 时完全不渲染，不破坏现有视图与 `docs/api_contract.md`。
   - 检查页面上是否有写死的 `37.0.2` 文案（如副标题或默认值），若有则改为动态读取 `/api/status` 返回的 `engine.game_version` / `server_rules_version`。
3. **卡图缓存核查与补齐（`data/art_cache/art/`）**：
   - 检查 `BGFYM_009.webp`（恩佐斯）、`BG28_590.webp`（翡翠始祖雏龙）、`BG36_305.webp`（成长软泥怪）是否已在 `data/art_cache/art/` 中；若缺失，从 `https://art.hearthstonejson.com/v1/256x/{card_id}.webp` 补齐下载（网络不可达时明确汇报即可，不伪造图片）。
   - 检查 `scripts/prefetch_card_assets.py` 是否存在版本硬编码或兼容问题。
4. **构建验收**：在 `frontend/` 下运行 `npm run build` 必须 0 TypeScript 错误、0 Vite 构建错误。

---

## 3. Stage 2 任务预告（等 Antigravity 在 `feat/patch-37.2` 落地 M1+M2 后启动）

> **注意**：在 Antigravity 通知 M1+M2 已提交至 `feat/patch-37.2` 之前，**请勿开始 Stage 2**。

### 任务 C4：M3b 时空扭曲酒馆 37.2 新卡模块实现（81 新 `BG37_*` + 4 回归 `BG34_*`）
- **文件所有权（与 Antigravity 的 M3a 完全零冲突）**：
  - `[NEW]` `crates/taverngym/src/content/tw_37_2.rs`：实现全部 81 张 `BG37_*` 时空扭曲卡（70 随从 + 6 法术 `BG37_Giant_880/882/885/886/887/889` + 5 张第二英雄技能 `BG37_HeroPowerSpell_000/001/003/004/005`）与 4 张无脚本回归时空卡（`BG34_Giant_324`, `BG34_Giant_362`, `BG34_Giant_585`, `BG34_Treasure_610`），导出 `pub fn scripts() -> Vec<(&'static str, Script)>`。
  - `[NEW]` `crates/taverngym/tests/tw_3720.rs`：覆盖每类新时空卡（含坚韧时空卡、使命时空卡、元素祈咒时空卡、新第二英雄技能、黑暗赠礼时空卡、畸变体时空卡、Activate 时空卡）的单元测试，验证普通版与金色版（`_G`）数值倍率均严格匹配卡面描述。
  - `[MODIFY]` `crates/taverngym/src/content/mod.rs`（仅 2 行：`mod tw_37_2;` 与注册调用）及 `crates/taverngym/src/content/timewarp.rs`（补充必要的 `card_ok` 准入条件）。
- **必须复用的 M2 内核原语**（Antigravity 在 M2 提交中提供）：
  - `Kw::RESILIENT`、`Kw::BONUS`、`Event::BonusKeywordGained`、`Event::ExcessSummon`、`Event::ShieldBlocked`
  - `Ctx::advance_mission` / `Ctx::complete_mission`
  - `CardDef::gives_stats`（用于 `BG37_Giant_231` 时空扭曲前台礼宾、`BG34_Giant_603` 等）
  - `ShopSlot::discount`（用于酒馆减费）
  - `BG37_890..893`（4 大元素祈咒常量数组）与 `BG36_305`（成长软泥怪）

---

## 4. Antigravity 验收检查清单（Codex 交付前必须逐条自检并附输出）

Codex 完成 Stage 1 后，请在最终汇报中逐项提供以下实测证据，Antigravity 将逐条复核：

1. **分支与文件范围门控**：
   - 运行 `git status -sb` 与 `git diff --name-only main`：
     - 确认当前不在 `main` 分支；
     - 确认 Stage 1 **零修改 `crates/` 下任何文件**。
2. **任务 C1 验收**：
   - 运行 `.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_weight_transfer_37_2.py -v` 全绿；
   - 代码复核 `transfer_weights.py`：确认采用**精确列分割重映射**（col 20 / col 29 / col 49，而非 `[:, :old_cols]` 前缀拷贝），且 `EntityTransformer` 端到端 logits/value 等价断言 `atol=1e-6` 通过。
3. **任务 C2 验收**：
   - 运行 `.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_powerlog_37_2.py tests/test_training_pipeline.py -v` 全绿；
   - 代码复核 `powerlog_parser.py`：确认 `RESILIENT`/`KEYWORD_RESILIENT`/`BACON_MISSION`/`CARDRACE=126`/`Chronum` 解析正确，且仍为纯只读日志解析。
4. **任务 C3 验收**：
   - 运行 `cd frontend && npm run build` 退出码 `0` 且无 TS/Vite 报错；
   - 核查 `CardTile.tsx` 含 `RESILIENT: '坚韧'` 与 `MISSION: '使命'`；
   - 汇报 `BGFYM_009.webp`、`BG28_590.webp`、`BG36_305.webp` 补图结果。
5. **无回归门控**：
   - 运行 `.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_smoke.py tests/test_batch.py tests/test_training_pipeline.py -v` 全部 PASS。
