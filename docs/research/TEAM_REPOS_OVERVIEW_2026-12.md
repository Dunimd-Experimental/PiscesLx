# 团队仓库合并概览（2026-12）

> 范围：本次关联到环境的 11 个仓库工作副本。
> 方法：直接读取各仓库工作树中的 README、`pyproject.toml` / `Cargo.toml`、`build.py`、`manage.py`、CI 配置与目录结构；数字均为实测（文件计数、`diff -rq`、`git rev-list --count`）。
> 前提说明：**11 个副本全部是单提交快照**（`git rev-list --count HEAD` = 1），看不到真实提交历史、分支与 merge 关系。因此“谁先谁后”“是否落后”一类判断只能靠内容差异推断，文中会明确标注。

---

## 一、总览

| # | 仓库（remote） | 一句话定位 | 主语言 | 关键版本 | 代码规模（实测） |
|---|---|---|---|---|---|
| 1 | `Dunimd/encre-agent` | Encre Agent 旗舰仓：Rust 原生引擎 + Python harness + Python 运行时 + Electron 桌面 + 内置插件 | Python / Rust / TypeScript | 0.5.1 | 1380 `.py`、25 `.rs`、205 `.ts/tsx`，约 101 MB |
| 2 | `Dunimd-Experimental/encre-agent` | 同名实验仓，主仓的较早快照（内容有 660 处文件差异） | 同上 | 0.5.1 | 结构同上 |
| 3 | `Dunimd/Encre-Agent-Harness` | 可嵌入的 agent 运行时库（turn loop / 后端适配 / 工具 / 权限 / 记忆 / 委派 / 插件契约） | Python + Rust | 0.5.1 | 429 `.py`、60 个测试文件 |
| 4 | `Dunimd/Encre-Agent-Plugins` | 官方插件集：256 个独立 Python 包（47 工具 / 185 技能 / 24 连接器） | Python | 0.5.1 | 256 个包目录 |
| 5 | `Dunimd/ea-plugin-cli` | 插件市场统一 CLI `encre-plugin`（脚手架/构建/校验/发布） | Python | 0.5.1 | 5 个 `.py` |
| 6 | `Dunimd/ea-cwh` | 插件市场中心索引数据包（`catalog.json` + 校验/发布 CI） | Python（纯数据） | 0.20261001.5 | 2 个 `.py` |
| 7 | `Dunimd/PiscesL1` | 多模态 MoE 大模型框架（Yv Architecture，0.5B–1T，查算分离） | Python (PyTorch) | 仓库无版本号文件 | 374 `.py`，约 81 MB，**无权重** |
| 8 | `Dunimd-Experimental/PiscesLx` | 与 #7 **工作树逐字节相同**的实验性远端 | Python (PyTorch) | 同上 | 同上（`diff -rq` = 0 处差异） |
| 9 | `Dunimd/Ri` | 高性能 Rust 中台/中间件框架（原 DMSC），多语言绑定 | Rust（+ Python/Java 绑定） | 0.1.9 | 228 `.rs`，25 个 fuzz target |
| 10 | `mf2023/Zi` | LLM 数据集处理引擎（质量评估/清洗/转换/采样/增强） | Rust（+ PyO3） | 0.1.0 | 64 `.rs` |
| 11 | `Dunimd/stadionos` | 基于 Linux 内核、C + Rust 从零构建的操作系统 | C + Rust | 系统 0.12 | 11 `.c` / 8 `.h`；Rust 库约 4.0 万行 |

两个“同名不同主”的仓库：

- **encre-agent**：`Dunimd/encre-agent`（主）与 `Dunimd-Experimental/encre-agent`（实验）。两者版本号都写 0.5.1，但工作树有 **660 处文件差异**，且实验仓仍是旧命名（`EOK_SESSION_ID`），主仓已改为 `EMBER_SESSION_ID`。实验仓 `git log` 只有一个 seed 提交（“fix(mirror): clone full history so empty remotes can be seeded”），**不是主仓的 git 镜像**，只能视为较早的快照。以主仓为准。
- **PiscesL1 / PiscesLx**：`diff -rq --exclude=.git` 结果为 **0 处差异**，且两边最新提交哈希相同（`437e996`，提交信息说明是“按用户指示提前同步主仓库”）。同一套代码、两个远端：`PiscesLx` = 实验/日常迭代远端，`PiscesL1` = 主远端。

---

## 二、生态分层

这批仓库实际分成两个互不共用代码的生态，外加一个独立 OS 项目。

```
① Encre Agent 生态（Agent 产品线，四层，依赖只向下）
   ┌──────────────────────────────────────────────────────────────┐
   │ Encre Agent Desktop   Electron + TypeScript   encre-agent/desktop │
   ├──────────────────────────────────────────────────────────────┤
   │ Encre Agent 运行时     Python 3.14+           encre-agent/core/encre │
   │  WS/HTTP :7110、28 平台网关、设置、市场目录、soul/spec          │
   ├──────────────────────────────────────────────────────────────┤
   │ Encre Agent Harness    Python 3.14+           Encre-Agent-Harness │
   │  7 阶段 turn loop、22 个后端适配、工具、记忆、委派、插件 API     │
   ├──────────────────────────────────────────────────────────────┤
   │ Encre Agent Core       Rust (PyO3 `_native`)  encre-agent/native │
   └──────────────────────────────────────────────────────────────┘
        横向：Encre-Agent-Plugins（256 包）→ 经 encre.pluginapi 依赖 Harness
              ea-plugin-cli → 写 ea-cwh 索引 → 运行时读取索引渲染市场

② Dunimd 基础设施 / 模型生态
   Ri (0.1.9, 原 DMSC)  ←──更名──  dmsc 0.1.8  ──→ PiscesL1 (requirements.txt)
                                              └──→ Zi (Cargo.toml, 0.1.8-beta.3)
   PiscesL1 ⇄ PiscesLx（同一代码，实验/主双远端）
   PiscesL1 ←(历史) EnTA = Encre Train Agent，正在按指令书物理删除

③ StadionOS（独立 OS 项目，不依赖上述任何仓库）
   kernel 镜像 + no_std Rust 系统库 + Wayland 合成器(onatu) + suroot + usr
```

关键结论：**Encre 生态与 PiscesL1/Ri/Zi 生态之间目前没有代码级依赖**。两侧唯一的历史耦合是 PiscesL1 曾用 Encre 的 Agent 做训练驱动（EnTA），该机制正在被移除（见 §4.4）。

---

## 三、Encre Agent 族

### 3.1 `Dunimd/encre-agent`（主仓，唯一的“单一真源”）

**做什么**：跨平台 agentic AI 客户端/平台。一个 Rust 原生引擎、一个 Python agent 库、一个带 28 个聊天平台适配与 53 个 LLM provider 的 Python 运行时、一个 Electron 桌面端、256 个插件包。同时它是 harness 与 plugins 两个分仓的**上游真源**（`.github/workflows/mirror.yml`）。

**技术栈**：Python ≥ 3.14（1380 文件）、Rust（PyO3 扩展 `_native`）、TypeScript/Electron 42（205 文件）、esbuild、CodeMirror/Monaco 类编辑器组件、SQLite（会话库）。

**目录与核心模块**：

| 路径 | 作用 |
|---|---|
| `native/crates/encre-core` | Rust 引擎：文件 IO、搜索、diff、token 计数、权限判决、沙箱 shell、LSP framing |
| `native/crates/encre-py` | PyO3 绑定，产出 `_native` 扩展 |
| `harness/encre` | Agent 库（与 #3 仓库内容一致，见下） |
| `core/encre` | 运行时：`server/`（WS+HTTP 同端口）、`transport/`、`protocol/`、`gateway/`（28 平台、`platforms/`、`relay`、`ws_bridge`）、`channels/`、`soul/`、`profile/`、`settings_manager/`、`provider_catalog.py`（53 provider）、`market_catalog.py`（读 ea-cwh）、`session_db.py`、`crypto.py` |
| `core/ea_tools` | 256 个内置插件包（与 #4 仓库集合**完全一致**） |
| `core/cron`、`core/tools` | 定时任务与运行时工具 |
| `desktop/` | Electron 主进程（`main.ts`、`preload.ts`）+ `renderer/`（HTML/CSS/JS、i18n）+ `scripts/`；`package.json` 提供 `build/start/dist/typecheck/i18n-audit` |
| `sdk/` | `@encre/plugin-ui-sdk`（插件前端 SDK：契约、组件、RPC、slot） |
| `backend/tests` | 107 个测试文件；`backend/benchmarks`（`flagship_agent_tasks.json` 等） |
| `docs/` | CHANGELOG、SECURITY、CONTRIBUTING、help、多地区法律条款 |
| `build.py` | 构建总编排：`full / plugins / cli / vendor / sign / clean / version-check / mirror` |
| `version.json` | 0.5.1（`build.py version-check` 守护全仓版本一致） |

**入口与运行**：

```bash
# 服务端（WS 与 HTTP 共用 7110）
python -m encre.server.app --port 7110     # 桌面端连 ws://127.0.0.1:7110/ws
# 桌面端
cd desktop && npm install && npm start     # 或 npm run dist 打包
# 全量构建（Rust 扩展 + wheel + server + CLI + 桌面）
python build.py
# 测试 / 静态检查（根 pyproject：testpaths=backend/tests，asyncio_mode=auto）
python -m pytest
```

**与其他仓库的关系**：

- 依赖 `encre-harness==0.5.1`（`core/pyproject.toml`）与 `ea-cwh`（市场索引，`INDEX_PACKAGE_DIST = "ea-cwh"`）。
- `harness/` 内容与 `Encre-Agent-Harness` 仓**逐文件相同**（`diff -rq` 仅差一个 `.gitignore` 与 `native/` 目录的位置：主仓把 Rust 放在根 `native/`，harness 仓把 `native/` 也收进去）。
- `core/ea_tools/` 与 `Encre-Agent-Plugins` 的 256 个包**同名同集合**。
- 通过 `mirror.yml` 用 `python build.py mirror` 把 `harness/**`、`native/**`、`core/ea_tools/**` 推到 `Dunimd/Encre-Agent-Harness` + `dunimd/ea-harness`（Gitee）与 `Dunimd/Encre-Agent-Plugins` + `dunimd/ea-plugins`。分仓是**只读镜像**，不回流修改。

**注意（代码为准）**：README 的 “Repository Layout” 表还列了 `cli/ea_plugin_cli` 与 `ea-cwh` 两个路径，但本副本根目录只有 `backend/ core/ desktop/ docs/ harness/ native/ sdk/` 与 `build.py`、`version.json`，**不存在 `cli/`、`ea-cwh/` 目录**。README 与代码树不一致（分仓后未更新，或该两目录另有来源）。

### 3.2 `Dunimd-Experimental/encre-agent`（同名实验仓）

**做什么**：与 3.1 同一产品的快照副本，用于实验性推送。

**判定依据**：

- 版本号同为 0.5.1，目录结构完全一致（`backend/ core/ desktop/ docs/ harness/ native/ sdk/`）。
- 与主仓工作树 **660 个文件不同**，差异集中在：`backend/tests/*`（尤其 `test_eok_surface.py` ↔ 主仓 `test_ember_surface.py`，`EOK_SESSION_ID` ↔ `EMBER_SESSION_ID`）、`core/ea_tools/ea-connector-*/adapter.py`、`build.py`、`core/encre` 多处。
- 只有一个提交，提交信息是镜像种子修复，**没有可追溯的历史**。

**结论**：命名已发生 `EOK → Ember` 演进，实验仓停留在旧命名，属于**落后快照**。任何“以哪个为准”的判断都应以 `Dunimd/encre-agent` 为源；实验仓只适合做破坏性试验。**不确定性**：无法从 git 历史确认两者的时间先后，只能从命名与文件差异推断。

### 3.3 `Dunimd/Encre-Agent-Harness`

**做什么**：可嵌入的 Python agent 运行时（内部代号 **Firmiana**）。给定 session + prompt，它规划一轮、调用工具、流式发事件、按权限规则放行、记录过程。**不带 UI、不带 HTTP 服务、不带 IM 适配**。

**技术栈**：Python ≥ 3.14（429 文件）；Rust workspace `native/`（`encre-core` + `encre-py`，预编译扩展通过 `native` extra 安装）；核心依赖 `httpx / httpx-ws / websockets / tomli / pyyaml / cryptography / beautifulsoup4 / tiktoken / loguru / psutil / watchfiles`。

**核心模块**：

| 模块 | 内容 |
|---|---|
| `encre/loop/` | `EncreLoop.run()`；7 个阶段 `prompt / model / tools / execute / compact / recovery / end_of_turn`，注册表 `phase_registry.py`，状态机 `state.py`、`turn_state/`，`stability.py`、`commands.py`、`skills.py`、`sub_agent.py`、`control.py`、`hot_reload.py` |
| `encre/backends/` | 22 个模块：OpenAI / Anthropic / Google / OpenAI-compatible / 路由 / 故障转移 / 重试 / 健康检查 / 流式适配 / 多模态 / MCP 目录 |
| `encre/contracts/` | 11 个 `Protocol` 端口（`ports.py`、`events.py`、`tools.py`、`gateway.py`、`delegation.py`、`storage.py`、`evolution.py`、`decisions.py` 等） |
| `encre/pluginapi` | 15 个冻结门面：`EncrePlugin`、`PluginManifest`、`PluginSource` 等 |
| `encre/{execution,kernel,services}` | 执行内核、服务接缝（`ServiceRegistry` 5 个可替换 provider） |
| `encre/{memory,storage,search,device,git,notebook,computer}` | 加权记忆图、存储、搜索、设备上下文（显示/GPU/电池/网络/传感器）、git、notebook |
| `encre/{safety,sandbox,network_policy_proxy,ssrf,ratelimit}` | 9 档权限模式、沙箱、SSRF 防护、限流 |
| `encre/{dag,delegation,agents}` | DAG 执行器、子 agent、worktree 隔离 |
| `encre/builtin_plugins/` | 8 个内置插件（file_read/file_write/file_edit/terminal/web_search/memory/manage/plugin_api） |
| `encre/skills/`、`encre/prompts/` | 技能与提示词资产 |
| `evals/` | `tasks.jsonl` + `run_evals.py`：用“脚本化后端”离线跑真实 loop，确定性回归基线 |
| `tests/` | 60 个测试文件（含 `test_architecture.py`） |
| `tools/` | `arch_check.py`（分层/棘轮/债务门禁）、`api_snapshot.py`（公共 API 快照门禁） |

**入口与运行**：

```bash
python -m pip install -e .            # 或 pip install -e ".[pdf,ocr,desktop]"
python -m pytest -q                   # 从 harness/ 或 python -m pytest harness/tests -q
python tools/arch_check.py            # 架构门禁（CI 阻塞项）
python tools/api_snapshot.py          # 公共 API 门禁
python -m ruff check encre/
python evals/run_evals.py             # 行为评测
```

对外入口是 `EncreSDK`（拥有完整装配的运行时，暴露一条异步事件流）与 `AgentEvent`（`TextDelta`、`ThinkingDelta`、`ToolCallStart`、`Finish`）。

**关系**：被 `encre-agent` 以 `==0.5.1` 精确依赖；被 256 个插件包以 `encre-harness>=0.5.1` 依赖；本身不 import 运行时或桌面（依赖箭头只向下）。本仓由主仓 `build.py mirror` 生成。

### 3.4 `Dunimd/Encre-Agent-Plugins`

**做什么**：官方插件集。**256 个独立 Python 包**：47 个 `ea-tool-*`（可调用工具）、185 个 `ea-skill-*`（`SKILL.md` 指令型技能）、24 个 `ea-connector-*`（聊天平台适配器）。零注册：放进插件目录，下次启动时被扫描、导入、注册、激活。

**技术栈**：Python ≥ 3.11；每包自带 `pyproject.toml` + `LICENSE` + `README.md`；统一声明 `[project.entry-points."ea.plugins"]` 与 `[tool.ea]`（`tier` = `mandatory` / `system-default` / `user`、`engines.encre`、`icon`、`activation`、`danger_levels`）；依赖 `encre-harness>=0.5.1`；契约全部来自 `encre.pluginapi`。

**目录结构**：根目录平铺 256 个包目录 + `assets/`。示例：

```
ea-tool-grep/
  pyproject.toml        # name=ea-tool-grep, entry: grep = "ea_tool_grep.plugin:create_plugin"
  ea_tool_grep/plugin.py# create_plugin() → EncrePlugin，manifest + get_tools()/get_skills()
  ea_tool_grep/skills/tool-grep.md
  README.md  LICENSE
ea-skill-pdf/           # SKILL.md + assets + 少量 python
ea-connector-telegram/  # ea_connector_telegram/adapter.py，向 PlatformRegistry 自注册
```

**入口与运行**：没有统一入口。运行时侧由 `core/ea_tools` 目录扫描激活；用户侧 `pip install ea-tool-grep`（或任意 `ea-plugin-*`）。构建/校验用 `encre-plugin build` / `encre-plugin verify`（来自 #5），官方批量构建是主仓的 `python build.py vendor`。

**关系**：上游真源是 `encre-agent/core/ea_tools`（集合完全一致）；被 `encre-agent` 通过内置副本直接使用，不强制单独安装。

**注意（代码为准）**：README 声称每个包都附带 `encre-plugin.sig` 签名边车文件、`encre-plugin build` 会产出 sha256 摘要，但本副本 `find . -name '*.sig'` 结果为 **0**。签名产物不在快照内（要么未生成，要么被 `.gitignore` 排除）。

### 3.5 `Dunimd/ea-plugin-cli`

**做什么**：插件市场统一工具链 `encre-plugin`，覆盖插件全生命周期：脚手架 → 构建（含策略校验）→ 隔离 venv 校验 → 发布 PyPI 并自动开中心仓 PR → 索引再生成/校验。

**技术栈**：Python ≥ 3.11；5 个 `.py`；依赖 `build>=1.0`、`twine>=5.0`、`ea-cwh`；打包入口 `encre-plugin = ea_plugin_cli.__main__:main`；内嵌前端 SDK 分发物（`sdk_dist/`：`index.js`、`index.d.ts`、`contract.json`、`contract.d.ts`、`backend/pluginapi.pyi`）；`pyi_entry.py` 是 PyInstaller 单文件入口。

**命令面**：

| 命令 | 作用 |
|---|---|
| `encre-plugin init <name>` | 生成 `ea-plugin-<name>` 骨架（pyproject + entry point + `create_plugin` + `ui/src/index.ts` + vendored UI SDK） |
| `encre-plugin build [pkg_dir]` | 编译 UI、校验 `ea-ui-*` / RPC / slot 契约、跑中心仓策略、`python -m build`、逐产物 sha256、写 `dist/ea-build-info.json` |
| `encre-plugin sdk` / `vendor` | 物化 `@encre/plugin-ui-sdk` / 官方批量构建 `core/ea_tools/*` 到 `dist/vendor/` |
| `encre-plugin verify` | 一次性 venv 里安装 wheel、导入 entry point、探测 manifest |
| `encre-plugin publish` | `twine upload` → 克隆/同步中心仓 → 分支只含 `catalog.d/<name>.json` → push → `gh pr create` |
| `encre-plugin catalog regen` / `catalog check` | 合并 `catalog.d/*.json` → 校验 → 写 `ea-cwh` 的 `catalog.json` |

**构建/运行**：`pip install ea-plugin-cli` 或 `pip install -e .`；`python -m ea_plugin_cli`；单文件可执行用主仓 `python build.py cli`；CI 见 `.github/workflows/publish-cli.yml`。

**关系**：`publish` 直接操作 #6（`ea-cwh`）仓的 `catalog.d/` 并开 PR；`verify` 需要探测环境里能 import `encre-harness`；`init` 生成的骨架以 #3 的 `encre.pluginapi` 为契约。

### 3.6 `Dunimd/ea-cwh`

**做什么**：插件市场的**中心索引**，以纯数据包形式发布到 PyPI（`pip install -U ea-cwh`）。市场后端不联网渲染，只按日升级这个包并读本地 `catalog.json`；安装走“锁定版本 + sha256 校验”。

**技术栈**：Python ≥ 3.11，**零运行时依赖**（刻意只用标准库，避免市场后端被拖依赖）；2 个 `.py`：`ea_cwh/__init__.py`（只读 API + `validate_catalog`）、`tools/regen_catalog.py`（合并/校验/可选 PyPI 摘要交叉核对）。

**目录**：`ea_cwh/catalog.json`、`ea_cwh/py.typed`、`catalog.d/`（每插件一个 `<name>.json`，由 `encre-plugin publish` 的 PR 落盘）、`.github/workflows/validate-catalog.yml`（PR 门禁）、`publish-index.yml`（合并后重新生成并发布）。

**字段契约**（`__init__.py` docstring）：`name`、`display_name`、`pypi_package`（必须带 `ea-plugin-` / `ea-tool-` / `ea-skill-` 前缀）、`version`（锁定）、`artifacts`（文件名→sha256）、`tier`、`min_encre_version`、`icon`、`readme`、`releases`、`skill_details`、`published_at`、`yanked`。

**运行**：

```bash
python tools/regen_catalog.py                  # 合并 + 校验（PR 门禁）
python tools/regen_catalog.py --check-pypi a b # 额外核对指定条目在 PyPI 的产物
python tools/regen_catalog.py --out F          # 指定输出
```

**关系**：被 `encre-agent/core/encre/market_catalog.py` 读取（`INDEX_PACKAGE_DIST = "ea-cwh"`，失败时回落到本地缓存 `<data>/market_catalog.json`，再失败则空目录）；被 `ea-plugin-cli` 依赖并写入。

**注意（代码为准）**：本副本 `catalog.json` 是 `{"generated_at": "2026-10-01...", "plugins": [], ...}`，`catalog.d/` 只有 `.gitkeep`。也就是说**当前索引为空**。无法判断这是仓库真实状态还是快照裁剪，使用前应确认。

---

## 四、PiscesL1 / PiscesLx

### 4.1 定位

多模态 MoE 稀疏专家大模型**框架**（Yv Architecture），Dunimd Team 出品。目标规模 0.5B / 1.5B / 7B / 32B / 64B / 70B / 128B / 314B / 671B / 1T；核心卖点是**查算分离**（7B 主参数 + 314B 知识块池 = 628 × 0.5B，每次稀疏激活约 0.5B）、混合 Attention-SSM、多路径推理、1M 上下文、T4（16GB）上的全精度训练。

`AGENTS.md` 明确的对外口径：模态只有 **text / image / audio / video 四种**，document 与 agent 不再是模态；查算分离的知识块是**模型自身权重**，不是向量库/FAISS/文件索引。

### 4.2 技术栈

Python + PyTorch（374 个 `.py`，约 81 MB）。`requirements.txt` 分 20 段编排安装顺序，关键钉死项：`dmsc==0.1.8`、`transformers>=4.45.0,<4.46`、`tokenizers>=0.20,<1.0`、`modelscope==1.27.0`、`datasets>=3.0,<4.0`、`accelerate==1.3.0`、`peft==0.14.0`、`trl==0.14.0`、`deepspeed==0.16.5`、`flash-attn>=2.5`、`mamba-ssm`、`causal-conv1d`、`fastapi/uvicorn`、`gradio/streamlit/textual`、`evalscope/lm-eval`。

### 4.3 目录与核心模块

| 路径 | 内容 |
|---|---|
| `model/core/`（21 文件） | attention、blocks、model、mamba3、hybrid、subconscious、knowledge_experts、dual_injector 等 |
| `model/moe/`（9） | gate（LSTM 负载预测）、layer、expert、diversity、hicl_router、path_moe、mega_kernel、online_router |
| `model/multimodal/`（23） | `vision.py`（`YvVisionEncoder`、`YvSigLIPVisionEncoder`、`YvMoVEVisionEncoder`）、`audio.py`（`YvAudioEncoder`）、`video.py`（`YvVideoEncoder`）、`semantic_encoder.py`、`fusion.py`、`enhanced_fusion.py`、`rca_fusion.py`、`agentic*.py`、`tool_executor.py`、`mcp*.py`、`react_agentic.py`、`seer_executor.py`、`state_machine.py` 等 |
| `model/reasoning/`（13） | reasoner（CoT memory、multipath、recursive depth、unified、enhanced）、self_evolution、ttt_e2e、vericot、verification |
| `model/generation/`（3） | 投机解码 |
| `model/agentic/`（1） | 只剩 `__init__.py` 的转发（指向 `multimodal.agentic`），没有独立编码器 |
| `model/config.py` | `YvConfig`（数百字段），含 `block_count = 628`、`KNOWLEDGE_POOL_BILLIONS = 314.0`，以及 `get_small/base/large/xl/hybrid/jamba/extreme_vram/compute_split/lookup_split` 等 preset |
| `opss/` | `train`、`infer`、`optim`、`quantize`、`quantization`、`kernels`、`scaling`、`knowledge`、`concurrency`、`validation`、`core`、`run`、`am`、`opd.py`、`subconscious_trainer.py` |
| `configs/` | `model/` 12 个规模 YAML（0.01B、0.1B、0.5B、1.5B、7B、32B、64B、70B、128B、314B、671B、1T）、`train/`、`dataset.yaml`、`settings.yaml`、`version.py` |
| `tools/` | `data`(42)、`test`(34)、`benchmark`(14)、`infer`(11)、`check`(10)、`monitor`(10)、`publish`(9)、`dev`(7)、`train`(7)、`cache`(2) |
| `docs/` | `prompts/`（14 份升级指令书，事实上的需求来源）、`research/`、`audit/`、`design/`、`derivations/`、`proofs/`、`iterations/`（共 37 份 md） |
| `third_party/` | `mcp_service/`、`watermark/`（按清理指令迁出的服务层/水印） |
| `manage.py` | 唯一 CLI 入口 |
| `AGENTS.md` | 工程守则（类命名 `Yv*` / `PiscesLx*`、禁止顶层裸函数、禁 stdlib logging、版权头逐字、24 条禁令、T4 指标） |

### 4.4 入口、构建、测试、运行

**入口**：`python manage.py <command>`，命令注册表在 `manage.py:195`：

```
setup train serve test monitor download benchmark help action dev cache plxs publish
```

示例（README 与 `manage.py` 自述）：

```bash
python manage.py setup
python manage.py download --max_samples 50000
python manage.py train --model_size 0.5B --dataset Chinese2
python manage.py train --model_size 7B --force_quant --quant_bits 4 --force_lora
python manage.py serve --model_size 7B --port 8000
python manage.py benchmark --list
python manage.py test --stage 10      # 逐个子进程跑 tools/test/test_*.py
python -m tools.check                 # 编码规范/禁令机检（--quiet / --json）
python manage.py plxs                 # Xi Studio 图形工作站
```

依赖安装（requirements 头部注释给的顺序）：先装 torch 三件套（同索引同版本）→ `pip install -r requirements.txt --no-deps` → 再补依赖。`flash-attn`/`triton`/`mamba-ssm` 在 Windows 上按平台条件跳过或降级为原生 attention。

**测试**：`tools/test/` 有 34 个契约测试（SBF 常量重算、SBF 机制断言、注意力掩码广播、MoE 路由契约、FiLM 契约、量化/优化器契约、resume 契约等），由 `python manage.py test --stage 10` 逐个子进程执行；另有 `python -m tools.check` 做命名/拼写/裸函数/`import logging`/版权头/硬编码/残留标识/断裂导入/导出真实性/未完成标记等机检。

### 4.5 状态与观察（以代码为准）

- **仓库不含任何权重**：`find` 无 `.pt/.safetensors/.bin/.ckpt`，总体积 81 MB，最大的受跟踪文件是分词器词表。README 自己也写明“trained model weights are not included”。`docs/prompts/HANDOFF_AGENT.md` 说权重产物在训练机的 `PISCESLX_HOME`（仓库外），**是否已产出无法从代码判断**。
- **README 与 `AGENTS.md` 口径不一致**：README 仍写“支持 text, image, audio, video, document, agent 六种模态”，但 `model/` 中已检索不到 `YvDocEncoder` / `YvAgenticEncoder`；实际编码器只有 vision/audio/video/semantic 系列 + 文本主干。README 属于**滞后文档**，`AGENTS.md` 与 `docs/prompts/UPGRADE_02_MISSION.md` 才是当前口径。
- **清理任务部分落地**：`docs/prompts/UPGRADE_05_CLEANUP.md` 要求删除 EnTA（= Encre Train Agent）、水印、MCP 服务层。现状是 `opss/` 下已无 `agents/`、`mcp/`、`watermark/`，水印与 MCP 服务被移到 `third_party/`；但 `model/agentic/` 与 `model/multimodal/agentic*.py` 仍在。
- **与 Encre 的历史关系**：EnTA 全称 Encre Train Agent，即“用 Encre Agent 驱动 PiscesL1 训练”的旧机制，现按指令书物理删除。这是两个生态之间唯一的实质耦合点。

### 4.6 PiscesLx 与 PiscesL1 的关系

- 工作树 `diff -rq --exclude=.git` = **0 处差异**；两边 HEAD 同为 `437e996`。
- 远端不同：`PiscesLx` → `Dunimd-Experimental/PiscesLx`，`PiscesL1` → `Dunimd/PiscesL1`。
- 按 `AGENTS.md` §13 与 `HANDOFF_AGENT.md`：日常迭代只推实验仓（`gitee-exp`/`github-exp`），主仓须全部验收通过后才推；源码全量、权重零提交。

---

## 五、`Dunimd/Ri`（原 DMSC）

**做什么**：高性能 Rust 中台/中间件框架，把后端基础设施统一成一套可组合模块。README 首行有醒目迁移提示：**DMSC 自 v0.1.9 起更名为 Ri**。

**技术栈**：Rust 2021（228 个 `.rs`），crate 名 **`rih`**（0.1.9），库名 `ri`；PyO3 绑定 → Python 包 **`ri`**；JNI → Java `com.dunimd.ri:ri:0.1.9`；CLI 二进制 **`ric`**；`Makefile` 统一多平台/多语言构建；25 个 fuzz target、7 个 benchmark。

**模块（`src/`）**：`core`（runtime / app builder / service context）、`auth`、`cache`、`config`（多源 + 热重载）、`database`（PostgreSQL/MySQL/SQLite + ORM）、`device`、`fs`、`gateway`（负载均衡/限流/熔断）、`grpc`、`hooks`、`log`（结构化日志 + tracing 上下文）、`module_rpc`、`observability`（Prometheus 指标、W3C Trace Context）、`protocol`、`queue`（Kafka/RabbitMQ/Redis/Memory）、`service_mesh`、`validation`、`ws`、`java`、`py_runtime.rs`。

**目录**：`src/`、`cli/`（`ric`：`config/`、`generator/`、`templates/`，模板有 `api / microservice / minimal / web / worker`）、`python/ri/`、`java/`（Maven）、`tests/{Rust,Python,Java}`、`examples/{Rust,Python,Java}`、`benches/`、`fuzz/`、`scripts/`、`.dms/observability/`。

**入口与构建**：

```bash
make build            # Rust 库（默认目标）
make build-cli        # ric
make build-python     # maturin 打 wheel
make build-java       # Maven JAR
make test             # cargo test --all-features
make lint             # cargo clippy -D warnings
cargo test --all-features
maturin develop       # pyproject: python-source = "python"
ric new <name>        # CLI 脚手架
```

特性开关很多（`default` 打开 grpc/websocket/rabbitmq/cache/queue/gateway/service_mesh/auth/observability/postgres/mysql/sqlite/http_client/system_info/config_hot_reload/protocol），`bindings = ["pyo3", "java"]`。

**关系**：Ri 是 DMSC 的继任者。团队内另外两个仓库依赖的是**更名前的 DMSC 0.1.8**：PiscesL1 `requirements.txt` 钉 `dmsc==0.1.8`；Zi `Cargo.toml` 依赖 `dmsc = "0.1.8-beta.3"`。Ri 本身不 import 任何其他团队仓库。

**注意（文档与代码不一致）**：

- README 写 `cargo add ri`，但 crates.io 包名是 `rih`，正确写法是 `ri = { package = "rih", version = "0.1" }`（该写法在 `python/CHANGELOG.md` 里有）。
- README 写 `cd python && pip install -e .`，但 `pyproject.toml` 在**仓库根**，`[tool.maturin] python-source = "python"`，因此应在根目录执行。
- 与 PiscesL1/Zi 的“能否直接换用 Ri 0.1.9”未做验证：Python 包名已由 `dmsc` 改为 `ri`，`import dmsc` 的代码会断裂。

---

## 六、`mf2023/Zi`

**做什么**：统一 LLM 数据集处理引擎——质量评估、清洗、转换、采样、增强。配置驱动（YAML/JSON DSL），DAG 调度，插件化算子。

**技术栈**：Rust 2021（64 个 `.rs`），crate 名 **`Zix`**、库名 **`zix`**、版本 0.1.0；features：`full`（默认，含 parquet/csv/parallel/domain/distributed/plugin/compression）、`pyo3`、`embedding`（FastEmbed）；插件系统用 **wasmtime 15** 加载 WASM 算子；Python 绑定走 PyO3（`python/zix`）；依赖 `dmsc = "0.1.8-beta.3"`（cache + observability）。

**核心模块（`src/`）**：`pipeline`（顺序/并行/条件）、`dag`（拓扑排序并行）、`operator` + `operators`（17 个算子模块：`quality`、`filter`、`dedup`（SimHash/MinHash）、`lang`、`token`、`transform`、`field`、`pii`、`sample`、`split`、`merge`、`metadata`、`shuffle`、`limit`、`llm`、`augment`）、`ingest`（JSONL/JSON/CSV/Parquet 流式读）、`export`（压缩/分片/Manifest）、`inspect`（Profile/Diff/统计）、`enrich`、`dsl`（`parser`、`ir`、`compiler`）、`version`（三重哈希：data/code/env）、`orbit`（动态插件加载）、`distributed`、`context`/`metrics`（DMSC 集成）、`domain`（text/image/audio/video）。

**目录**：`src/`、`python/zix/`、`tests/rust/{core,operators,orbit}`、`tests/python/{test_core,test_operators}.py`。

**构建/测试**：

```bash
cargo build --release                    # 默认 full
cargo build --release --features pyo3    # 带 Python 绑定
cargo test
cargo bench
```

**关系**：只依赖 `dmsc`（Ri 更名前的 crate），不依赖其他团队仓库。与 PiscesL1 的 `tools/data` 在职责上重叠（都做数据清洗/打包），但**代码层面互不引用**——若要复用需显式接入。

**注意**：仓库内没有 `pyproject.toml` / `maturin` 配置，Python 绑定的实际打包发布方式从代码看不出来（**标注为不确定**）。

---

## 七、`Dunimd/stadionos`

**做什么**：基于 Linux 内核、用 C 与 Rust 混合从零构建的操作系统（内部代号 **Utopia**，系统版本 0.12）。自述三大特性：统一 OS 弹性部署（耳机/车机/手机）、多设备“超级终端”硬件互助与资源共享、一次开发多端部署。

**技术栈**：C（11 个 `.c`、8 个 `.h`）+ Rust（`libs/` 约 4.0 万行，`no_std` 风格）；Wayland/wlroots 0.18（合成器）；SQLite（用户库）；编译器 `gcc`/`cargo`。

**目录与模块**：

| 路径 | 内容 | 语言 |
|---|---|---|
| `kernel/` | 预编译内核镜像：`bzImage-x86-64-linux-6.10`、`bzImage-x86-linux-6.10`、`Image-arm64-linux-6.10` | 二进制 |
| `libs/` | `no_std` 系统库：`alloc`、`sys`、`fs`、`net`、`graphics`、`display`、`audio`、`input`、`security`、`thread`、`process`、`package`（含 `polaris-pkg` 二进制）、`i18n`、`wayland`、`wlroots`、`platform/linux`、`event`、`math`、`utils`、`docs` | Rust |
| `onatu/server/` | `OnatuServer`：基于 wlroots 的 Wayland 合成器（`main.c`、`server.c`、`output.c`、`input.c`、`toplevel.c`、`popup.c`），支持多桌面、`-s` 启动命令 | C |
| `suroot/` | 特权/隔离工具：namespace + mount 隔离（`clone/unshare`）、cgroup v2、按位定义的 syscall 白/黑名单（`SYS_REBOOT` 等）、`logger.c` | C |
| `usr/` | 用户账户管理 CLI（`create` 等，`usr_db.c` + SQLite，`uid_generate`、`sha256_hash_c_string`、`physics.c`） | C |
| `welcome/` | 展示素材（`qq.jpg`） | 资源 |

**构建/运行**（无顶层构建脚本，逐子项目构建）：

```bash
cd onatu/server && make     # 需 pkg-config 找 wlroots-0.18 / wayland-server / xkbcommon / libdisplay-info
cd suroot && make           # gcc -lsqlite3
cd libs && cargo build      # no_std 系统库 + polaris-pkg
```

**注意（代码为准，影响可构建性）**：

- `suroot/Makefile` 的 `SRCS` 引用了 `../sys_api/GError.c`，但仓库里**没有 `sys_api/` 目录**，`usr/` 也**没有 Makefile**。因此 `suroot` 与 `usr` 在当前快照下**无法直接编译**。
- README 写“内核版本 Aurora(0.12)[Linux 6.13]”，但 `kernel/` 里实际是 **6.10** 镜像（6.13 的说法无法从产物印证）。
- 许可证双重声明：`LICENSE` 是 GPLv2，另有 `LICENSE.Dynlic.md`（自定义 Dynlic 1.0），源码头注释写 GPL v2.0。**两者关系未在任何文档说明**（标注为不确定）。
- 无任何测试、CI 或构建流水线文件。

---

## 八、仓库关系与依赖矩阵

### 8.1 依赖方向（“A → B” 表示 A 依赖 B）

| 依赖方 | 被依赖 | 形式 | 证据 |
|---|---|---|---|
| `encre-agent` | `Encre-Agent-Harness` | Python 精确版本 `encre-harness==0.5.1` | `core/pyproject.toml` |
| `encre-agent` | `ea-cwh` | 运行时读取索引包 | `core/encre/market_catalog.py`（`INDEX_PACKAGE_DIST = "ea-cwh"`） |
| `encre-agent` | 256 个插件包 | 目录扫描 `core/ea_tools` | `core/encre/bundled_plugins.py` |
| 256 个插件包 | `Encre-Agent-Harness` | `encre-harness>=0.5.1` + `encre.pluginapi` 契约 | 各包 `pyproject.toml` |
| `ea-plugin-cli` | `ea-cwh` | `publish` 写 `catalog.d/` 并开 PR；`catalog regen/check` 校验 | `ea_plugin_cli/__main__.py`、`rules.py` |
| `ea-plugin-cli` | `Encre-Agent-Harness` | `verify` 需在探测 venv 里 import | README「Transition note」 |
| `Encre-Agent-Harness` | （无团队内依赖） | 自身只依赖第三方库 + Rust workspace | `pyproject.toml` |
| `PiscesL1` | `dmsc==0.1.8`（Ri 前身） | Python 依赖 | `requirements.txt` |
| `Zi` | `dmsc 0.1.8-beta.3`（Ri 前身） | Cargo 依赖 | `Cargo.toml:87` |
| `Ri` | （无团队内依赖） | — | `Cargo.toml` |
| `stadionos` | （无团队内依赖） | — | 各 `Makefile` / `Cargo.toml` |

### 8.2 源码镜像关系（非依赖，但决定“改哪里”）

| 上游（唯一真源） | 下游（只读镜像） | 生成方式 | 覆盖范围 |
|---|---|---|---|
| `encre-agent` 的 `harness/` + `native/` | `Dunimd/Encre-Agent-Harness`（GitHub）、`dunimd/ea-harness`（Gitee） | `python build.py mirror`，CI `.github/workflows/mirror.yml` | 内容逐文件一致（实测仅差 `.gitignore` 与 `native/` 位置） |
| `encre-agent` 的 `core/ea_tools/` | `Dunimd/Encre-Agent-Plugins`、`dunimd/ea-plugins` | 同上 | 256 个包名集合完全一致 |
| `PiscesL1` ⇄ `PiscesLx` | 两个远端同一内容 | 人工/脚本同步（同一 commit 哈希） | 工作树 0 差异 |

### 8.3 同一作者、不同产品线的两条链

- **Encre 链**：`encre-agent` → 拆出 Harness / Plugins → 用 `ea-plugin-cli` + `ea-cwh` 做插件市场。语言组合 Rust + Python + TS，运行形态是**桌面客户端 + 服务端 + IM 网关**。
- **模型链**：`PiscesL1`（模型）↔ `PiscesLx`（实验远端），底座来自 `Ri`（原 DMSC）的日志/指标/缓存/配置能力；`Zi` 是独立的数据处理引擎，同样建立在 DMSC 之上。两条链**当前无代码耦合**，此前的耦合点 EnTA 正在被删除。

---

## 九、不确定项与需确认清单

| # | 事项 | 现状证据 | 建议确认方式 |
|---|---|---|---|
| 1 | 所有 11 个副本只有 1 个提交 | `git rev-list --count HEAD` = 1 | 拉取真实远端历史后再判断演进关系 |
| 2 | 两个 encre-agent 的先后顺序 | 内容差 660 文件；实验仓仍是 `EOK_*` 旧命名 | 在主仓查 `EOK → Ember` 的重命名提交 |
| 3 | `ea-cwh` 索引为空 | `catalog.json` 的 `plugins: []`，`catalog.d/` 仅 `.gitkeep` | 看 PyPI 上 `ea-cwh` 实际发布内容 |
| 4 | 插件签名缺失 | `find -name '*.sig'` = 0，但 README 声称有 `encre-plugin.sig` | 跑 `python build.py sign` 或看发布产物 |
| 5 | `encre-agent` README 列出但仓库不存在的目录 | 无 `cli/`、`ea-cwh/` | 确认是否已完全拆到分仓 |
| 6 | PiscesL1 权重是否已产出 | 仓库内无权重；HANDOFF 说在训练机 `PISCESLX_HOME` | 用 `tools/dev/verify_checkpoint.py` 三项机检 |
| 7 | PiscesL1 README 仍写 6 模态 | README 文本 vs `model/` 实际编码器 | 以 `AGENTS.md` / `UPGRADE_02_MISSION.md` 为准并修 README |
| 8 | Ri README 的两处命令与实际不符 | `cargo add ri`（实为 `rih`）；`cd python && pip install -e .`（pyproject 在根） | 实测 `maturin develop` |
| 9 | PiscesL1 / Zi 能否换用 Ri 0.1.9 | 二者仍钉 `dmsc` 0.1.8 系；Ri 已改名 `ri` | 先做 import 兼容层评估再升级 |
| 10 | StadionOS 可构建性 | `suroot` 缺 `sys_api/`，`usr` 缺 Makefile，内核镜像 6.10 与 README 的 6.13 不符 | 补齐缺失目录后实编 |
| 11 | StadionOS 许可证 | GPLv2 正文 + 自定义 Dynlic 1.0 并存 | 向作者确认授权组合 |
| 12 | Zi 的 Python 绑定发布方式 | 无 `pyproject.toml` / maturin 配置 | 看 CI 或发布记录 |
| 13 | 各仓库 CI 所需 secrets | `MIRROR_GITHUB_TOKEN`、`MIRROR_GITEE_TOKEN`、`ENCRE_EA_SECRET`、PyPI trusted publishing | 在组织设置中核对 |

---

## 十、命令速查

```bash
# ── Encre Agent 主仓 ───────────────────────────────────────────
python -m encre.server.app --port 7110     # 运行时（WS/HTTP 同端口）
cd desktop && npm start                    # 桌面端
python build.py                            # 全量构建
python build.py mirror                     # 同步 Harness / Plugins 分仓
python build.py vendor                     # 批量构建官方插件
python -m pytest                           # backend/tests

# ── Harness ───────────────────────────────────────────────────
python -m pip install -e .                 # Python 3.14+
python -m pytest -q
python tools/arch_check.py                 # 架构门禁
python tools/api_snapshot.py               # 公共 API 门禁
python evals/run_evals.py                  # 离线行为评测

# ── 插件与市场 ────────────────────────────────────────────────
encre-plugin init/build/verify/publish     # ea-plugin-cli
python tools/regen_catalog.py              # ea-cwh 索引合并与校验
python -m ea_plugin_cli                    # 模块方式运行 CLI

# ── PiscesL1 ─────────────────────────────────────────────────
python manage.py setup|download|train|serve|benchmark|test|plxs
python manage.py test --stage 10           # 契约测试
python -m tools.check                      # 规范/禁令机检

# ── Ri ───────────────────────────────────────────────────────
make build|build-cli|build-python|build-java|test|lint
cargo test --all-features
maturin develop                            # Python 绑定（仓库根）

# ── Zi ───────────────────────────────────────────────────────
cargo build --release [--features pyo3]
cargo test && cargo bench

# ── StadionOS ────────────────────────────────────────────────
cd onatu/server && make                    # Wayland 合成器
cd suroot && make                          # 需先补齐 ../sys_api/
cd libs && cargo build                     # no_std 系统库
```
