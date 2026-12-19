# Gitee / GitHub 仓库盘点与开发真源方案

- 盘点时间：2026-12-19（Asia/Shanghai）
- 盘点范围：Gitee `dunimd`、`dunimd-experimental` 两个组织 + 本次任务关联的 11 个 GitHub 仓库
- 口径：标注 **【事实】**=本次实测结果；**【推断】**=由实测数据推导；**【待验证】**=当前条件无法确认
- 复现命令见文末附录 A

---

## 0. 结论摘要

1. **【事实】两个 Gitee 组织共 12 个仓库，全部为公开仓，匿名 HTTPS 可读**：`dunimd` 10 个，`dunimd-experimental` 2 个；`git ls-remote` 12/12 通过，其中 9 个已实测完整 clone 成功。无私有仓被枚举到；但**未鉴权时 API 只返回公开仓，不能据此断定不存在私有仓**（见 §1.3）。
2. **【事实】11 个 GitHub 仓库里，5 个与 Gitee 逐位一致（同一 commit SHA）**：`Encre-Agent-Harness`、`Encre-Agent-Plugins`、`Ri`、`Zi`、`Dunimd-Experimental/encre-agent`。
3. **【事实】3 个 GitHub 仓库是纯旧快照（Gitee 严格领先，GitHub 无任何独有提交）**：
   - `PiscesL1` 落后 **397 个提交**（507 → 655 文件）
   - `Dunimd-Experimental/PiscesLx` 落后 **647 个提交**（507 → 781 文件）
   - `stadionos` 落后 **1 个提交但差 94,911 个文件**（141 → 95,049 文件，内核源码树整批缺失）
4. **【事实】1 个仓库是真正的双向分叉：`Dunimd/encre-agent`**。Gitee 与 GitHub 各有一个对方没有的提交，**GitHub 侧那个提交（打包/构建加固）Gitee 没有**，直接 merge 会 **28 个文件冲突**。这是本次盘点唯一需要人工收敛的仓库。
5. **【事实】2 个 GitHub 仓库在 Gitee 上没有对应仓**：`ea-cwh`、`ea-plugin-cli`；**3 个 Gitee 仓库在 GitHub 上没有对应仓**：`diaf`、`ti`、`xi`。
6. **【事实】Gitee 侧 12 个仓中 11 个只有一条主干分支**（`master` 或 `main`），没有特性分支；唯一例外是 `ti`（`main` 与 `master` 指向同一提交 `e617ced`）。GitHub 侧多出 `trae/*` 分支（含本次任务正在写的一个）。
7. **【事实】本沙箱没有任何 Gitee 凭证**（无 `~/.git-credentials`、无 Gitee token 环境变量），因此**只能读、不能推**。工作区里的 11 个本地副本也都只有 1 个 remote（`origin`=GitHub），`AGENTS.md` §13 声称的四个 remote 与 `pushdefault=gitee-exp` **在实际环境中并不存在**。
8. **【事实】Gitee 侧没有任何 CI 配置**（已核对 11 个仓，0 个含 `.gitee/` 或 Gitee Go）；**有构建流水线的 3 个仓（`encre-agent`、`ri`、`zi`）都只在 GitHub Actions 上**。**推 Gitee 不会触发构建** —— 这是"Gitee 真源"方案必须补的一环（§4.5）。

**一句话方案**：真源 = Gitee；GitHub 降级为**只读镜像 + CI/Release 执行面**；同步只能 **Gitee → GitHub 单向**；`ea-harness`/`ea-plugins` 是 `build.py mirror` 的产物仓，禁止手改；`ea-cwh`/`ea-plugin-cli` 先补建 Gitee 仓再纳入镜像；`encre-agent` 的分叉按"以 Gitee 为基线、手工移植 GitHub 的构建修复"收敛。

---

## 1. 访问条件与卡点（先讲清楚哪些结论是实测出来的）

### 1.1 实测可用 / 不可用

| 项目 | 结果 | 说明 |
|---|---|---|
| `https://gitee.com/dunimd` 网页 | 【事实】HTTP 200 | 可抓，页面列出 piscesl1 / ea-harness / encre-agent / ea-plugins / ri / stadionos / xi / zi / ti / diaf |
| Gitee API v5 `/orgs/{org}/repos` | 【事实】匿名可用，但**高概率 429** | 需要 8s 起步的指数退避重试；成功一次可拿全量字段（private / default_branch / pushed_at / description） |
| 匿名 `git ls-remote` / `git clone` | 【事实】12 个仓全部成功 | piscesl1、pisceslx、encre-agent、stadionos、ea-harness、ri、diaf、ti、xi 已实际 clone；余下走同一入口 ls-remote 成功 |
| 匿名 clone 稳定性 | 【事实】**不稳定** | 连续操作会返回 `HTTP 429`；本次每个仓平均触发 1–2 次 429，退避 15–25s 后成功 |
| Gitee raw 文件直链 | 【事实】`/raw/master/README.md` 返回 302/404/429 | 不可靠，已改用 clone 取文件 |
| Gitee 写操作（push） | 【事实】**不可用** | 无凭证；`gh auth status` 也未登录 GitHub |
| GitHub API 匿名 | 【事实】HTTP 403 | 无法通过 API 枚举，改用 `git ls-remote` 逐个确认（全部可达） |

### 1.2 本次用到的判断依据

- 仓库级差异全部基于 **commit / tree 级对比**（`git rev-list --count`、`git ls-tree -r` 后按路径比对 blob hash），不是看 README 推断。
- 「落后多少」用三个独立维度：**独占提交数**、**文件集合差（新增/删除/内容变更）**、**关键功能文件的语义差异**。

### 1.3 明确的卡点（不猜）

| 卡点 | 具体表现 | 需要什么 |
|---|---|---|
| 私有仓不可见 | 未鉴权 API 只列 public；`private=false` 仅对已列出仓库成立 | 一个有 `projects` 读权限的 Gitee 私人令牌，才能确认是否存在私有仓 |
| 无法写入 / 无法建立同步 | 沙箱内无 Gitee 凭证、无 SSH key | 由持有 Gitee 写权限的机器或 CI 执行同步，本环境不承担推送 |
| 组织设置不可见 | 成员、分支保护、仓库可见性策略均需登录 | 组织管理员账号 |
| Gitee CI 现状不可见/几乎为空 | 已核对的 11 个仓**全部没有** `.gitee/` 或 Gitee Go 配置；有 GitHub Actions 的是 `encre-agent`（2 个）、`ri`（2 个）、`zi`（2 个） | 若曾配置 Gitee Go，需登录后台确认 |
| GitHub 完整仓库列表 | GitHub API 403；本次只按任务给定的 11 个核对 | 登录态或 PAT 才能确认 GitHub 侧是否还有第 12 个仓 |

---

## 2. Gitee 仓库清单（两个组织，共 12 个）

### 2.1 `https://gitee.com/dunimd`（10 个，全部 public）

| 仓库 | 可见性 | 默认分支 | 最近推送 | HEAD | 语言 | 规模（代码仓） | 能否直接 clone |
|---|---|---|---|---|---|---|---|
| `dunimd/encre-agent` | public | `master` | 2026-12-19 13:12 | `1bdedf6` | Python | 5,007 文件 / ~56 MB | ✅ 匿名成功 |
| `dunimd/ea-harness` | public | `main` | 2026-12-13 20:11 | `9cf54e6` | Python+Rust | 611 文件 | ✅ 匿名成功 |
| `dunimd/ea-plugins` | public | `main` | 2026-12-13 20:12 | `d56e2db` | Python | 3,455 文件 / ~69 MB | ✅ 匿名成功 |
| `dunimd/piscesl1` | public | `master` | 2026-11-10 05:34 | `730ebb3` | Python | 655 文件 / ~1.6 MB | ✅ 匿名成功 |
| `dunimd/ri` | public | `master` | 2026-09-13 14:40 | `b80fdb9` | Rust | 493 文件 | ✅ 匿名成功 |
| `dunimd/stadionos` | public | `master` | 2026-05-16 13:31 | `73e63e9` | C | 95,049 文件 / **~477 MB** | ✅ 匿名成功（体积大） |
| `dunimd/zi` | public | `master` | 2026-04-25 14:16 | `d43f7fd` | Rust | 83 文件 / ~1.8 MB | ✅ 匿名成功 |
| `dunimd/xi` | public | `master` | 2026-05-10 19:49 | `3b81a3d` | Python | 385 文件 | ✅ 匿名成功 |
| `dunimd/ti` | public | `master` | 2026-02-27 17:26 | `e617ced` | Rust | 140 文件 | ✅ 匿名成功（`main` 与 `master` 指向同一提交） |
| `dunimd/diaf` | public | `master` | 2026-01-03 00:08 | `39ec13e` | Python | 86 文件 | ✅ 匿名成功 |

> 【事实】star/fork：`piscesl1` 19★/6⑂ 为最高，`ri` 11★，`stadionos` 8★，其余 0–1★。仓龄最老的是 `stadionos`（建于 2024-09-25），`piscesl1` 建于 2025-07-14。
> 【事实】表内「最近推送」取 Gitee API `pushed_at`；各仓 HEAD 的实际提交时间为：`ea-harness`/`ea-plugins` 2026-12-13 20:11、`ri` 2026-09-13 14:39、`zi` 2026-04-25 14:16、`diaf` 2026-01-03 00:02、`ti` 2026-02-27 17:23、`xi` 2026-05-10 19:48、`piscesl1` 2026-11-10 05:18、`encre-agent` 2026-12-19 13:11、`stadionos` 2026-05-16 13:19、`pisceslx` 2026-12-19 15:56（均按 +08:00 折算）。

### 2.2 `https://gitee.com/dunimd-experimental`（2 个，全部 public）

| 仓库 | 可见性 | 默认分支 | 最近推送 | HEAD | 规模 | 能否直接 clone |
|---|---|---|---|---|---|---|
| `dunimd-experimental/pisceslx` | public | `master` | **2026-12-19 15:56** | `09c5ad3` | 781 文件 / ~40 MB | ✅ 匿名成功 |
| `dunimd-experimental/encre-agent` | public | `master` | 2026-12-06 22:42 | `811c82d` | 未单独统计（与主仓同源） | ✅ ls-remote 成功 |

> 【事实】`dunimd-experimental/pisceslx` 是**全组织最近一次推送**（比 `dunimd/encre-agent` 还晚 2 小时 44 分），说明真正在写的仓是它。
> 【事实】`dunimd-experimental/pisceslx` 在 Gitee 上显示为 **Forked from Dunimd / PiscesL1**，即以 `dunimd/piscesl1` 为上游的派生关系。

### 2.3 Gitee 独有仓库是什么（GitHub 没有对应）

| 仓库 | 自述 | 规模 | 最近提交 | 备注 |
|---|---|---|---|---|
| `dunimd/diaf` | DIAF — Dunimd Intelligent Agent Framework（`pyproject` 描述：Enterprise-grade AI Agent Development Framework） | 86 文件，`src/ docs/ examples/ tests/` | 2026-01-03 | 早于 Encre 链，**【推断】**属被 encre-agent 取代的前代 Agent 框架 |
| `dunimd/ti` | Rust 工程，`crates/ include/ src/ TSCSC/`，包名 `ti` v0.1.0 | 140 文件 | 2026-02-27 | 无 README；**【待验证】**用途 |
| `dunimd/xi` | Xi Studio — LLM one-stop workstation（`pyproject` 描述），`xi/{sdk,xis,xsc}` | 385 文件 | 2026-05-10 | 无 README；**【待验证】**用途 |

---

## 3. 11 个 GitHub 仓库 ↔ Gitee 逐一对应

| # | GitHub 仓库 | GitHub HEAD / 时间 | Gitee 对应 | Gitee HEAD / 时间 | 判定 | 差距量化 |
|---|---|---|---|---|---|---|
| 1 | `Dunimd/ea-cwh` | `4be4982` 2026-12-06 | **无** | — | 🟥 仅 GitHub | 索引数据包；Gitee 未建仓，但被 `encre-agent` 的 `build.py`/测试引用 |
| 2 | `Dunimd/ea-plugin-cli` | `b0ffabd` 2026-12-13 | **无** | — | 🟥 仅 GitHub | 插件 CLI；同样被 `encre-agent` 引用 |
| 3 | `Dunimd/encre-agent` | `99a6575` 2026-12-13 | `dunimd/encre-agent` | `1bdedf6` **2026-12-19** | 🟨 **双向分叉** | 各 1 个独有提交；5,002↔5,007 文件；新增 74 / 删除 69 / **内容变更 783**；merge 冲突 **28 文件** |
| 4 | `Dunimd/Encre-Agent-Harness` | `9cf54e6` 2026-12-13 | `dunimd/ea-harness` | `9cf54e6` | 🟩 完全一致 | 同一 commit SHA |
| 5 | `Dunimd/Encre-Agent-Plugins` | `d56e2db` 2026-12-13 | `dunimd/ea-plugins` | `d56e2db` | 🟩 完全一致 | 同一 commit SHA |
| 6 | `Dunimd/PiscesL1` | `437e996` 2026-10-18 | `dunimd/piscesl1` | `730ebb3` **2026-11-10** | 🟧 纯旧快照（快进可追） | Gitee 领先 **397 提交**，落后 0；507→655 文件；新增 158 / 删除 10 / 变更 117 |
| 7 | `Dunimd/Ri` | `b80fdb9` 2026-09-13 | `dunimd/ri` | `b80fdb9` | 🟩 完全一致 | 同一 commit SHA |
| 8 | `Dunimd/stadionos` | `1e8b6b6` **2025-08-21** | `dunimd/stadionos` | `73e63e9` 2026-05-16 | 🟧 纯旧快照，但**量级差异** | 领先 1 提交；**141 → 95,049 文件**（新增 94,911，删除 3 个预编译镜像）；共 150 提交 |
| 9 | `mf2023/Zi` | `d43f7fd` 2026-04-25 | `dunimd/zi` | `d43f7fd` | 🟩 完全一致 | 同一 commit SHA；注意 GitHub 在个人号 `mf2023` 下，不在 `Dunimd` 组织 |
| 10 | `Dunimd-Experimental/encre-agent` | `811c82d` 2026-12-06 | `dunimd-experimental/encre-agent` | `811c82d` | 🟩 完全一致 | 同一 commit SHA（但两边都停在 12-06，落后主仓 12-19 的 `1bdedf6`） |
| 11 | `Dunimd-Experimental/PiscesLx` | `437e996` 2026-10-18 | `dunimd-experimental/pisceslx` | `09c5ad3` **2026-12-19** | 🟧 纯旧快照（快进可追） | Gitee 领先 **647 提交**，落后 0；507→781 文件；新增 290 / 删除 16 / 变更 146 |

图例：🟩 一致 · 🟧 落后但可快进（GitHub 无独有提交）· 🟨 双向分叉（需人工收敛）· 🟥 单边存在

### 3.1 关键功能层面的差距（不只是文件数）

**`PiscesL1` / `PiscesLx`（落后 397 / 647 提交）**
- 【事实】Gitee 侧多出 `tools/test/` 大量契约测试（`pisceslx` 侧新增 150 个测试文件，`piscesl1` 侧新增 158 个文件含 `tools/test/test_*_contract.py`）、`docs/proofs/`（20 篇）、`docs/design/`（25 篇）、`docs/derivations/`、`docs/iterations/`（41 个目录，最新到 `2026-12-18-t4-v157-evidence`）。
- 【事实】Gitee 侧**删除**了 `model/agentic/`、`model/multimodal/{agentic,enhanced_agentic,react_agentic,mcp,memory,semantic_encoder,state_machine,tool_executor}.py`、`model/core/memory_attention.py`、`configs/model/0.01B.yaml`、`configs/model/0.1B.yaml` —— 与 `AGENTS.md` §3「agent/document 不再是独立模态」的整改方向一致；GitHub 快照仍保留这些旧编码器。
- 【事实】`pisceslx` 最新提交是训练侧修复：`fix(train): sync GradScaler found_inf with one fixed collective`（2026-12-19 15:56），说明 T4 训练调试在 Gitee 上进行。
- 【推断】GitHub 上的 PiscesL1/PiscesLx **不是"略旧"，而是缺整个阶段 6–9 的产物**（证明、迭代留痕、契约测试、模态整改），拿它当基线会把项目拉回 10 月状态。
- 【事实】GitHub 侧另有一条进行中的分支 `trae/agent-482ea8c5b57cb358`（`d3715468`，2026-12-19 20:12），只比 GitHub 主干多 1 个提交，内容是新增 `docs/research/TEAM_REPOS_OVERVIEW_2026-12.md`（494 行）——即仓库调研文档，尚未进入任何主干。它同样基于旧快照，合回时要注意基线是 10-18 的 `437e996`。

**`encre-agent`（双向分叉，唯一真问题）**
- 【事实】分叉点 `811c82d`（2026-12-06），此后：
  - GitHub 独有 `99a6575`：`fix(build): require ENCRE_EA_SECRET and repair Linux/macOS packaging`，改动含 `.github/workflows/build-binary.yml`、`build.py`（+9/−105）、`backend/benchmarks/runner.py` 等。
  - Gitee 独有 `1bdedf6`（2026-12-19，提交信息仅日期）：大快照提交，新增 `backend/tests/test_api_session_manager_contract.py`（1520 行）、`test_api_sdk_runtime_bridge.py`（755 行）、`test_atomic_write_convergence.py` 等，`harness/encre/improve/**` 多数文件改写。
- 【事实】Gitee 的 `build.py` 里 **`ENCRE_EA_SECRET` 出现 0 次**，GitHub 侧 6 次；`fpm` 0 次 vs 1 次；安装包命名 Gitee 用 `*Setup*`，GitHub 用 `EA-<version>-<arch>`。
- 【事实】两边合并冲突 28 个文件，集中在 `core/encre/{iclaw,protocol/handlers,server,transport}`、`harness/encre/{loop,improve,memdir}`、`desktop/renderer/src/settings/hooks-panel.ts`、`backend/tests/test_scheduler.py`。
- 【事实】**产物仓是从 GitHub 那个提交生成的**：`ea-harness` 与 `ea-plugins` 的 HEAD 提交信息是 `sync: encre-agent-harness from 99a6575` / `sync: encre-agent-plugins from 99a6575`（2026-12-13 20:11）。也就是说当前 `harness`/`plugins` 两份产物反映的是 **GitHub 分支 `99a6575` 的状态，而 Gitee 主干 `1bdedf6` 上并没有它**。这使 `encre-agent` 收敛从"清理历史"升级为"必须做"——否则产物仓与真源永久不自洽。
- **结论【推断】**：Gitee 是功能主线，GitHub 那个提交是"打包链路修复"，属于**必须回收的独有资产**，但不能靠 merge 一把梭（28 处冲突会把 Gitee 的新代码回退）。正确做法见 §4.3。

**`stadionos`（差 94,911 文件）**
- 【事实】GitHub 只有 141 个文件（含 3 个预编译 `bzImage`/`Image` 二进制），Gitee 有 95,049 个文件：整棵 `kernel/`（drivers 37,144、arch 18,254、Documentation 11,070、tools 8,869、include 6,585…），并删除了那 3 个预编译镜像。
- 【事实】Gitee 最近提交 2026-05-16（"2026.05.16"），GitHub 停在 2025-08-21。
- 【推断】GitHub 那份是**连内核源码都没进仓**的阶段快照，clone 下来无法构建。

---

## 4. 开发真源方案（可执行）

### 4.1 真源归属表

| 仓库 | 真源（唯一可写） | GitHub 角色 | 备注 |
|---|---|---|---|
| `encre-agent` | **Gitee `dunimd/encre-agent`** | 镜像 + CI/Release | 先回收 GitHub 的 `99a6575`（§4.3） |
| `ea-harness` | Gitee `dunimd/ea-harness` | 镜像 | **产物仓**：由 `encre-agent/build.py mirror` 生成，禁止手改 |
| `ea-plugins` | Gitee `dunimd/ea-plugins` | 镜像 | 同上，256 个插件包产物 |
| `ea-cwh` | Gitee **待建** `dunimd/ea-cwh` | 迁移源 | 当前只存在于 GitHub；`encre-agent` 已引用 |
| `ea-plugin-cli` | Gitee **待建** `dunimd/ea-plugin-cli` | 迁移源 | 同上 |
| `piscesl1`（主） | Gitee `dunimd/piscesl1` | 镜像 | 按 `AGENTS.md`，只在验收后推 |
| `pisceslx`（实验） | **Gitee `dunimd-experimental/pisceslx`** | 镜像 | **日常唯一活跃真源**（领先主仓 250 提交，主仓 0 独有提交） |
| `ri` / `zi` | Gitee `dunimd/ri` / `dunimd/zi` | 镜像 | 已一致，无争议 |
| `stadionos` | Gitee `dunimd/stadionos` | 镜像 | 体积问题需单独取舍（§5） |
| `diaf` / `ti` / `xi` | Gitee | 无（可选建镜像） | GitHub 无对应，是否补建由团队定 |
| 模型权重 | **HuggingFace + ModelScope** | 不放 GitHub | Gitee 侧代码仓 1.6 MB、无 LFS 配置，不适合放权重 |

【事实】`dunimd/piscesl1` 与 `dunimd-experimental/pisceslx` 的关系已量化：`pisceslx` 领先 **250 提交**、`piscesl1` 有 **0 个独有提交**，分叉点就是 `piscesl1` 当前 HEAD。也就是说**主仓是实验仓的干净祖先**，验收时一次 fast-forward 即可，不存在历史冲突。

### 4.2 分支与合并策略

现状【事实】：Gitee 12 个仓中 11 个**只有一条 `master`/`main`**，无特性分支（`ti` 的 `main` 与 `master` 同 SHA，属冗余指针）；GitHub 上另有 `trae/*` 分支，其中 `solo-agent-QSUJxa`、`solo-agent-hAxGHr` 两条是 2026-04 的废弃实验（在 `PiscesL1` 与 `PiscesLx` 两个仓各出现一次，SHA 相同）。

建议（单人/小团队 + Agent 混合场景，走"主干 + 短分支"）：

| 类型 | 命名 | 生命周期 | 规则 |
|---|---|---|---|
| 主干 | `master`（PiscesL1/Encre/StadionOS）、`main`（harness/plugins） | 永久 | 保持可构建；Gitee 侧开启分支保护（禁止 force push） |
| 特性 | `feat/<issue>-<slug>` | ≤ 3 天 | 合回主干后删除 |
| Agent 任务 | `agent/<task>-<yyyymmdd>` | ≤ 1 天 | **必须**基于 Gitee 主干拉出；合并前 squash，禁止把 `trae/*` 直接当长期分支 |
| 发布 | tag `v<major>.<minor>.<patch>` | 永久 | 只在主干打 tag，tag 由镜像脚本同步到 GitHub |
| 实验 | `exp/<slug>`（如 pisceslx 本身） | 可长期 | 只存在于 `dunimd-experimental`，不进主仓 |

合并策略：单人仓用 **squash merge**（历史可读、便于镜像）；`piscesl1` ← `pisceslx` 用 **fast-forward only**（`git merge --ff-only`），确保主仓永不产生 merge 提交，验收时一条命令推进。

### 4.3 `encre-agent` 分叉收敛（本次唯一必须动手的事）

顺序不能颠倒：

1. **先把 GitHub 的独有提交抓下来**（不合并，只取文件级改动）：
   ```bash
   git clone --filter=blob:none git@github.com:Dunimd/encre-agent.git /tmp/gh-encre
   cd /tmp/gh-encre && git show 99a6575 -- build.py .github/workflows/build-binary.yml README.md README.zh.md > /tmp/gh-build-fix.patch
   ```
2. **在 Gitee 主干上起一个回收分支**：
   ```bash
   git clone git@gitee.com:dunimd/encre-agent.git && cd encre-agent
   git switch -c feat/port-gh-build-fix
   ```
3. **只移植"构建/打包"这一层**，不整commit cherry-pick：
   - `build.py`：补回 `ENCRE_EA_SECRET` 门控、`fpm` Linux C.UTF-8、`TARGET_ARCH` 默认宿主架构、`_native` 原子同步、安装包命名规则；
   - `.github/workflows/build-binary.yml`：产物名与 `build.py` 的命名保持一致（当前两侧一个用 `*Setup*`、一个用 `EA-*`，**必须先定一个**）；
   - `backend/benchmarks/runner.py` 等 340 行改动：**不要**直接套用，先判断这些改动是否已包含在 Gitee 侧；实测这 28 处冲突正来自两侧对同一批文件的并行改写。
4. **验收**：`python build.py version-check` + 在 Linux 上跑一次 `python build.py`，确认安装包命名与 workflow 的 `path:` 匹配。
5. 合入主干、推送 Gitee、再走 §4.4 镜像。
6. 收尾：在 GitHub 侧给 `99a6575` 打归档 tag（如 `archive/gh-only-99a6575`）后删除该分支关系；下一次镜像推送以 Gitee 为准覆盖主干，**避免以后再被判成"GitHub 有新提交"**。

> 若判定 GitHub 侧那批 `runner.py`/测试改动属于"已被 Gitee 覆盖"，则本次移植范围就只有 `build.py` + workflow 两个文件；这需要一次人工比对确认（**【待验证】**，属取舍项 §5-2）。

### 4.4 GitHub 镜像：单向同步（推荐实现）

原则：**只有 Gitee 能写；GitHub 只接收 `--force-with-lease` 的单向推送**。绝不做双向同步（`encre-agent` 的 28 处冲突就是双向写出来的）。

在**持有 Gitee 读权限 + GitHub 写权限**的机器/CI 上跑（幂等，可 cron 每 15 分钟）：

```bash
#!/usr/bin/env bash
set -euo pipefail
MIRROR_ROOT=/srv/mirror          # 放在有凭证的机器上，不要放进任何仓库
sync_one() {                     # $1=Gitee 路径  $2=GitHub 路径
  local dst="$MIRROR_ROOT/${1//\//__}.git"
  [ -d "$dst" ] || git clone --mirror "git@gitee.com/$1.git" "$dst"
  cd "$dst"
  git remote get-url github >/dev/null 2>&1 || git remote add github "git@github.com:$2.git"
  git fetch -q --prune origin '+refs/heads/*:refs/heads/*' '+refs/tags/*:refs/tags/*'
  git push -q --force-with-lease github 'refs/heads/*:refs/heads/*' 'refs/tags/*:refs/tags/*'
}
sync_one dunimd/encre-agent                    Dunimd/encre-agent
sync_one dunimd/ea-harness                     Dunimd/Encre-Agent-Harness
sync_one dunimd/ea-plugins                     Dunimd/Encre-Agent-Plugins
sync_one dunimd/piscesl1                       Dunimd/PiscesL1
sync_one dunimd-experimental/pisceslx           Dunimd-Experimental/PiscesLx
sync_one dunimd/ri                             Dunimd/Ri
sync_one dunimd/zi                             Dunimd/Zi   # 建议迁到组织号，见 §5.2 第 5 项
sync_one dunimd/stadionos                      Dunimd/stadionos
```

配套约束（缺一条就会退回到当前状态）：
- **GitHub 侧开启分支保护**：禁止直接 push `master`/`main`（只允许镜像机器人），否则又会出现 `99a6575` 这类只在 GitHub 的提交。
- 镜像脚本**放在仓库之外**，不进任何被镜像的仓（避免自引用）。
- 每次镜像后记录 `Gitee SHA → GitHub SHA` 到日志，便于审计"哪次同步丢了"。
- 【事实】Gitee 匿名访问会 429，脚本必须用 **SSH 或带 token 的 HTTPS**，不要用匿名 URL。
- 【推断】不建议用 GitHub Actions 反向拉 Gitee（Actions 里没有 Gitee 凭证，且 Gitee 429 会让 job 随机失败）。

### 4.5 CI / 构建 / 发布怎么走

【事实】已核对的 11 个 Gitee 仓**全部没有** `.gitee/` 或 Gitee Go 配置；含 GitHub Actions 的是 `encre-agent`（`build-binary.yml` 等 2 个）、`ri` 与 `zi`（各 `build-wheels.yml` + `docs.yml`）。**GitHub Actions 只在 GitHub 触发**，推 Gitee 不会自动构建 —— 这是"Gitee 真源 + GitHub 镜像"方案里唯一的结构性缺口。

三个可选方案（按推荐度）：

| 方案 | 做法 | 代价 | 适用 |
|---|---|---|---|
| **A（推荐）镜像仓跑 CI** | Gitee 主干 push → §4.4 镜像 → GitHub 收到 push 自动跑 `build-binary.yml` → 产物发 GitHub Release | 发布延迟 = 镜像间隔；GitHub 成发布出口 | Encre 桌面安装包（多平台矩阵） |
| **B Gitee Go** | 在 Gitee 侧配流水线，push 即构建，产物存 Gitee 附件/Release | 需登录后台配置；Gitee 构建机能力未验证【待验证】 | 需要"构建即发布、不经 GitHub"时 |
| **C 全本地/自建 runner** | 打包在开发机或自建 runner 完成，只把产物上传到 HF/ModelScope/Gitee Release | 维护成本高 | 模型权重发布（本来就不走 GitHub） |

发布口径建议：
- **源码 tag**：Gitee 打 tag → 镜像同步到 GitHub（脚本已含 `refs/tags/*`）。
- **桌面产物**：走方案 A，GitHub Release 作为分发面；安装包命名在 `build.py` 与 workflow 里统一。
- **模型权重**：继续 HF + ModelScope（`AGENTS.md` §13），Gitee/GitHub 只放代码与校验脚本。
- **校验**：`build.py version-check` 已在仓内，作为发布前门禁；镜像脚本再加一条 "tag 必须存在于 Gitee" 的前置检查。

### 4.6 成员与 Agent 拉代码该用哪个地址

| 角色 | 用途 | 地址 | 说明 |
|---|---|---|---|
| 人类开发者 | 日常开发、提交 | `git@gitee.com:dunimd/<repo>.git`（或 `:dunimd-experimental/pisceslx.git`） | SSH，免密、不受匿名 429 影响 |
| CI / 机器人 | 读写 | `https://<bot>:$GITEE_TOKEN@gitee.com/dunimd/<repo>.git` | token 走环境变量，不落盘 |
| Agent（只读盘点/审计） | clone、比对 | `https://gitee.com/dunimd/<repo>.git` | **必须带退避重试**（本次实测 429 概率高）；大仓（stadionos 477MB）要先确认磁盘 |
| Agent（提交任务） | 需要写 | 由平台/父任务注入 token；否则**只产出 patch，不直接推** | 本环境无凭证，属硬限制 |
| 任何人 | **不要**用 GitHub 作为开发入口 | `https://github.com/Dunimd/...` | 只用于读镜像、看 Actions 结果、下载 Release |

建议写进 `AGENTS.md` §13 的纠偏（【事实】现文与实况不符）：
1. 现文声称"四个 remote 已写入本地 `.git/config`、`pushdefault=gitee-exp`"——**实测 11 个工作区全部只有 1 个 `origin`，且指向 GitHub**。要么补配置，要么改文档，别让 Agent 按不存在的 remote 操作。
2. 现文说"日常迭代只推实验性仓库"——但 `encre-agent` 只有主仓（没有 experimental 对应仓），`EA-Harness/Plugins` 也没有实验仓。规则需要按仓细化，否则 Agent 无址可推。

---

## 5. 风险与待团队确认的取舍

### 5.1 风险清单

| 级别 | 风险 | 依据 | 缓解 |
|---|---|---|---|
| 高 | `encre-agent` 双向分叉继续扩大 | 【事实】两侧各有独有提交，28 文件冲突 | §4.3 收敛 + GitHub 分支保护 |
| 高 | 镜像产物仓被手改后被下一次 `mirror` 覆盖 | 【事实】`ea-harness`/`ea-plugins` 与 `encre-agent` 同 SHA，说明是同步产物；`build.py` 有 `mirror` 子命令（28 处引用） | 产物仓 README 标注"只读"，并在 CI 加 "产物仓禁止直接提交" 检查 |
| 高 | `ea-cwh` / `ea-plugin-cli` 无 Gitee 真源 | 【事实】两组织 API 均无此仓，但被 `encre-agent` 的 `build.py`、`backend/tests/test_plugin_cli.py`、`test_ea_cwh.py` 引用 | 先在 Gitee 建仓并迁移，再纳入镜像 |
| 中 | Gitee 匿名 429 导致 Agent/CI 拉取失败 | 【事实】本次每个仓平均 1–2 次 429 | 统一改用 SSH/token；脚本内置指数退避 |
| 中 | Gitee 单点（服务、限流、账号） | 【推断】唯一真源 + 无第二写副本 | GitHub 镜像即热备；建议每日 `git bundle` 或 `--mirror` 快照留存 |
| 中 | `stadionos` 体积 | 【事实】clone 477 MB / 95,049 文件 | 见 §5.2 第 6 项 |
| 低 | GitHub 上残留废弃分支 | 【事实】`trae/solo-agent-QSUJxa`、`trae/solo-agent-hAxGHr`（2026-04，各 1 提交，在 PiscesL1/PiscesLx 各出现一次，SHA 相同） | 归档或删除，避免误判"GitHub 有新工作" |
| 低 | 文档与实况不符 | 【事实】`piscesl1` README 仍写 "Six-modality"；`pisceslx` README 头部是 **Encre Agent** 的 badge（复制残留）；`AGENTS.md` 的 remote 描述不成立 | 随下次推送修正 |
| 低 | `Zi` 挂在个人号 `mf2023` 下 | 【事实】GitHub 11 个仓里唯一个人号 | 见 §5.2 第 5 项 |

### 5.2 待团队确认（我只给选项和代价，不替团队拍板）

1. **GitHub 是否接受"只读镜像"定位？** 一旦开启分支保护，GitHub 上的 PR/直接提交通道关闭（Issue 仍可用）。
   - 代价：外部贡献者只能通过 Gitee 或邮件 patch；收益：彻底消灭双向分叉。
2. **`encre-agent` 移植范围**：只搬 `build.py` + `build-binary.yml`（最小），还是连 `backend/benchmarks/runner.py`（340 行）一起评估？
   - 代价：前者可能漏掉构建相关修复；后者需要逐文件确认 Gitee 侧是否已覆盖。
3. **`ea-cwh` / `ea-plugin-cli` 是否在 Gitee 建仓**？不建则 Encre 链的"真源在 Gitee"永远有缺口。
4. **`diaf` / `ti` / `xi` 的归属**：归档、继续、还是补建 GitHub 镜像？三个仓合计 611 文件，成本很低，但需要有人负责。
5. **`Zi` 是否迁移到 `Dunimd` 组织**（当前 `mf2023/Zi`）？迁移会改 URL，需同步更新下游引用。
6. **`stadionos` 的 95,049 文件内核树是否该整体进 Git**？
   - 选项 A：维持现状（clone 477 MB，简单）；
   - 选项 B：内核源码改 submodule / 只保留补丁（clone 变小，构建脚本要改）；
   - 选项 C：内核树移出仓，用发布包分发（最省，但不可 `git bisect` 内核改动）。
7. **是否需要给 Agent 配只读 Gitee token**？不配则任何"自动盘点/自动镜像"都只能靠有凭证的人手动跑。

---

## 附录 A：复现命令（本次实际使用）

```bash
# 1) 组织仓库清单（匿名 API + 指数退避，务必重试）
curl -s "https://gitee.com/api/v5/orgs/dunimd/repos?per_page=100&page=1" -o repos.json
curl -s "https://gitee.com/api/v5/orgs/dunimd-experimental/repos?per_page=100&page=1" -o repos_exp.json

# 2) 单仓 HEAD / 默认分支（匿名可读，遇 429 退避 15-25s 重试）
git ls-remote --symref https://gitee.com/dunimd/encre-agent.git HEAD

# 3) 双向对比（同一 bare 仓挂两个 remote）
git init --bare cmp.git && cd cmp.git
git remote add gitee https://gitee.com/dunimd/piscesl1.git
git remote add gh    https://github.com/Dunimd/PiscesL1.git
git fetch gitee '+refs/heads/*:refs/remotes/gitee/*'
git fetch gh    '+refs/heads/*:refs/remotes/gh/*'
git rev-list --count refs/remotes/gitee/master          # 943
git rev-list --count refs/remotes/gh/master             # 546
git rev-list --count refs/remotes/gh/master..refs/remotes/gitee/master   # 397（Gitee 领先）
git rev-list --count refs/remotes/gitee/master..refs/remotes/gh/master   # 0（GitHub 无独有提交）

# 4) 文件集合差（不拉 blob，避免 lazy-fetch 报错）
git ls-tree -r refs/remotes/gitee/master | awk '{print $3" "$4}' | sort -k2 > g.ls
git ls-tree -r refs/remotes/gh/master    | awk '{print $3" "$4}' | sort -k2 > h.ls
join -j2 -o 1.2,1.1,2.1 g.ls h.ls | awk '$2!=$3' | wc -l    # 内容变更数

# 5) 合并冲突预演（不落地工作区）
git merge-tree --write-tree refs/remotes/gitee/master refs/remotes/gh/master  # exit=1 表示有冲突
```

## 附录 B：本次未能确认的事项

1. 是否存在 **私有 Gitee 仓库**（未鉴权 API 不可见）。
2. 组织成员、分支保护、仓库可见性策略的实际配置（需登录）。
3. Gitee Go / Gitee 流水线是否曾启用（仓内无配置文件，但配置可能只在后台）。
4. GitHub 侧是否存在除这 11 个之外的 Dunimd 仓库（API 403）。
5. `encre-agent` GitHub 那条提交里 `backend/benchmarks/runner.py` 等 340 行改动的**语义归属**（哪些已被 Gitee 覆盖）——需人工逐文件比对。
6. `ti` / `xi` / `diaf` 三个 Gitee 独有仓的**当前用途与存续决定**（`ti`、`xi` 无 README，`diaf` 仅有模板 README，无法判断是否仍在维护）。
7. Gitee 是否支持 partial clone（本次全部使用完整 clone，未做验证）。
