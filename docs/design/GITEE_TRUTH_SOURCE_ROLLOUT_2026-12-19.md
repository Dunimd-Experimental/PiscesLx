# Gitee 真源落地执行清单（2026-12-19）

- 状态：**待团队确认的草案**。本文件只做规划与取证，**没有修改任何仓库代码，也没有执行任何 push**。
- 依据：[GITEE_TRUTH_SOURCE_2026-12-19.md](../research/GITEE_TRUTH_SOURCE_2026-12-19.md) 的实测盘点，以及本清单撰写前补充核对的 5 项事实（见 §0.2）。
- 已确认主方向：**Gitee 唯一真源；GitHub 只读镜像 + CI/Release 执行面；同步只允许 Gitee → GitHub 单向**。

---

## 0. 执行顺序总览

### 0.1 三阶段

| 阶段 | 编号 | 动作 | 依赖 | 完成判据 |
|---|---|---|---|---|
| **A 立即（无写凭证）** | A1 | 口径冻结 + 文档纠偏草案 | 无 | 草案文本就绪，等有权限者提交 |
| | A2 | 同步脚本 + 只读巡检脚本定稿 | 无 | 脚本通过 `bash -n`；巡检脚本可匿名跑 |
| | A3 | 8 仓映射表（+1 待定对象） | 无 | 团队确认映射与分支名 |
| | A4 | 分支 / 标签规范定稿 | 无 | 写入 `AGENTS.md` 草案 |
| | A5 | 只读仓标注（文案 + 落点） | 无 | 文案与落点路径确认 |
| **B 需写凭证** | B1 | 建 Gitee `ea-cwh` / `ea-plugin-cli` 并迁移 | Gitee 建仓权限 | 两仓 Gitee 有完整历史 |
| | B2 | `encre-agent` 分叉收敛（先移植 build 层） | Gitee 写 + GitHub 读 | 补丁合入 + 构建验证通过 |
| | B3 | GitHub 只读化加固（保护、描述、清理分支） | GitHub admin | 保护生效、废弃分支清理 |
| | B4 | 首次镜像（8 仓）与校验 | 运维机凭证（§2） | 巡检 8/8 `OK` |
| | B5 | `mirror.yml` / `build.py mirror` 方向对齐 | GitHub Actions secrets | 单一写者成立 |
| **C 按默认值推进** | C1 | `ea-cwh`/`ea-plugin-cli` 纳入镜像 | B1 | 映射扩到 10 条 |
| | C2 | `Zi` 镜像目标定为 `Dunimd/Zi` | GitHub org 建仓权限 | GitHub 侧 `Dunimd/Zi` 存在 |
| | C3 | `diaf`/`ti`/`xi` 标 archived | Gitee 写 | README/仓库状态标注 |
| | C4 | Agent 只读 token 到位 | 团队发 token | 巡检脚本可带 token 运行 |
| | C5 | `stadionos` 浅克隆约定落地 | 无 | 文档/脚本注明 `--depth 1` |

**硬顺序约束**：`B2` 必须先于 `B4` 中的 `encre-agent` 镜像。否则首次同步会用 Gitee `1bdedf6` 覆盖 GitHub `99a6575`，把仅存在于 GitHub 的构建修复冲掉（GitHub 侧既没有 tag，也没有别的备份）。

### 0.2 本次补充核对的事实（支撑后面的建议）

1. GitHub 独有提交 `99a6575` **不是 340 行的小补丁**：它改动 **709 个文件（+53,473 / −45,254）**。提交信息只写了 8 条构建/打包修复，但实际内容还包含 `harness/encre/task/*` 整体删除、`core/encre/protocol/handlers/ember.py` 新增、`backend/tests/test_ember_surface.py` 新增等 **task→ember 重命名**。Gitee 侧此时仍是 `handlers/eok.py` + `harness/encre/task/*` + `test_eok_surface.py`。
2. Gitee 独有提交 `1bdedf6` 改动 **281 个文件（+31,248 / −12,184）**。两侧自 `811c82d` 分叉后各自大改，这是 28 个冲突文件的来源。
3. Gitee 相对分叉点只改了 `build.py` 的 2 行（`tiktoken_ext` hidden imports），**没碰** `.github/workflows/build-binary.yml`、`backend/benchmarks/runner.py`、`backend/tests/test_benchmark_suite.py`。
4. GitHub 的 build 层补丁（`build.py` + `build-binary.yml`）**用 `git apply --check` 在 Gitee 树上验证通过**（仅 1 个 hunk 偏移 −2 行）。
5. `ENCRE_EA_SECRET` 在 Gitee 的 `native/crates/encre-py/src/lib.rs:157-162` 已存在 `option_env!("ENCRE_EA_SECRET")`，因此在 Gitee 侧给 `build.py` 加 `require_build_secret()` 与环境自洽。

> 附带发现：`encre-agent/.github/workflows/mirror.yml` 已在 GitHub Actions 侧运行，用 `MIRROR_GITHUB_TOKEN` + `MIRROR_GITEE_TOKEN` **同时推送 GitHub 与 Gitee 的 `ea-harness`/`ea-plugins`**；`MIRROR_GITEE_USER` 默认 `dunimd`。这是目前唯一一处"从 GitHub 侧写 Gitee"的路径，需要在 B5 明确处置（见 §1.7）。

---

## 1. 可立即做（不依赖任何写凭证）

这一节的动作只产出：文本草案、脚本、映射表、规范。真正落库需要 §2 的权限。

### 1.1 A1：口径冻结与文档纠偏草案

**冻结规则（先通知，不动代码）**

- 从即日起，任何业务改动不再直接推 GitHub；GitHub 只接收镜像机器人的单向推送。
- Agent 任务一律基于 Gitee 主干拉分支（地址见 §1.4）。
- 任何需要写 GitHub 的一次性操作（保护设置、删分支、改描述）统一由持有 admin 权限的人执行，并记录时间。

**已确认与实况不符、需修正的 3 处（只列补丁草案，本次不提交）**

| 位置 | 现状（实测） | 建议改法 |
|---|---|---|
| `AGENTS.md` §13 | 声称"四个 remote 已写入本地 `.git/config`、`pushdefault=gitee-exp`"；实测 11 个工作区全部只有 1 个 `origin` 且指向 GitHub | 改为按仓列出真源地址：主仓用 `gitee` remote 指向 `https://gitee.com/dunimd/<repo>.git`，实验仓指向 `dunimd-experimental/pisceslx`；删除不存在的 `pushdefault` 描述；注明"GitHub 只读，不推送" |
| `piscesl1` 的 `README.md` | 仍写 `Six-modality processing architecture` | 改为 4 模态口径（`text / image / audio / video`），与 `AGENTS.md` §3 一致 |
| `pisceslx` 的 `README.md` | 头部挂着 **Encre Agent** 的 badge（`https://github.com/Dunimd/encre-agent.git`），属复制残留 | 换成 PiscesLx/PiscesL1 的链接与 badge |

> 这三项都是文档改动，需 Gitee 写权限；建议合并成一笔 `docs: align truth-source and modality wording` 提交。

### 1.2 A2：两个脚本（同步 + 只读巡检）

**存放原则**：脚本放在**运维机**（如 `/srv/mirror/bin/`）或一个**不参与镜像的私有仓库**（建议新建 Gitee 私有仓 `dunimd/repo-ops`）。**不得**放进 8 个被镜像仓库中的任何一个（避免自引用，也避免凭证被镜像出去）。

#### S1：`gitee_mirror_sync.sh`（Gitee 真源 → GitHub 镜像，单向）

运行位置：持有 Gitee 读权限 + GitHub 写权限的运维机（或定时任务）。默认只同步**默认分支 + tags**；特性分支不离开 Gitee。

```bash
#!/usr/bin/env bash
# gitee_mirror_sync.sh — Gitee 真源 → GitHub 只读镜像（单向）
# 环境：GITEE_BASE / GITHUB_BASE 可按需覆盖；DRY_RUN=1 只比对不推送。
set -euo pipefail

MIRROR_ROOT="${MIRROR_ROOT:-/srv/mirror}"
GITEE_BASE="${GITEE_BASE:-git@gitee.com}"
GITHUB_BASE="${GITHUB_BASE:-git@github.com}"
DRY_RUN="${DRY_RUN:-0}"

# 真源路径|镜像路径|默认分支       （顺序与 §1.3 映射表一致）
MAP=(
  "dunimd/encre-agent|Dunimd/encre-agent|master"
  "dunimd/ea-harness|Dunimd/Encre-Agent-Harness|main"
  "dunimd/ea-plugins|Dunimd/Encre-Agent-Plugins|main"
  "dunimd/piscesl1|Dunimd/PiscesL1|master"
  "dunimd-experimental/pisceslx|Dunimd-Experimental/PiscesLx|master"
  "dunimd/ri|Dunimd/Ri|master"
  "dunimd/zi|Dunimd/Zi|master"
  "dunimd/stadionos|Dunimd/stadionos|master"
)

sync_one() {
  local src_path="$1" dst_path="$2" branch="$3"
  local name dest src_url dst_url src_sha dst_sha
  name="${src_path//\//__}"
  dest="$MIRROR_ROOT/$name.git"
  src_url="$GITEE_BASE/$src_path.git"
  dst_url="$GITHUB_BASE/$dst_path.git"

  [ -d "$dest" ] || git clone --bare "$src_url" "$dest"
  git -C "$dest" remote set-url origin "$src_url" 2>/dev/null \
    || git -C "$dest" remote add origin "$src_url"
  git -C "$dest" remote get-url github >/dev/null 2>&1 \
    || git -C "$dest" remote add github "$dst_url"

  # 只取默认分支与 tags；不把特性分支带到 GitHub
  git -C "$dest" fetch -q --prune origin \
    "+refs/heads/$branch:refs/heads/$branch" "+refs/tags/*:refs/tags/*"

  src_sha="$(git -C "$dest" rev-parse "refs/heads/$branch")"
  dst_sha="$(git -C "$dest" ls-remote github "refs/heads/$branch" | awk '{print $1}' || true)"

  if [ "$src_sha" = "$dst_sha" ]; then
    echo "[OK]   $src_path -> $dst_path @${src_sha:0:12}"
    return 0
  fi
  echo "[SYNC] $src_path -> $dst_path ${dst_sha:0:12} => ${src_sha:0:12}"
  [ "$DRY_RUN" = "1" ] && { echo "       (dry-run: skip push)"; return 0; }

  if [ -z "$dst_sha" ]; then
    git -C "$dest" push -q github "refs/heads/$branch:refs/heads/$branch"
  else
    # 显式 lease：远端被别人动过就失败，下次重跑再取最新，绝不覆盖未知提交
    git -C "$dest" push -q \
      --force-with-lease="refs/heads/$branch:$dst_sha" \
      github "refs/heads/$branch:refs/heads/$branch"
  fi
  git -C "$dest" push -q github "refs/tags/*:refs/tags/*"
  echo "[DONE] $src_path -> $dst_path"
}

for row in "${MAP[@]}"; do
  IFS='|' read -r src dst branch <<< "$row"
  sync_one "$src" "$dst" "$branch"
done
```

使用口径：
- 定时任务建议每 15 分钟跑一次；首次运行前先 `DRY_RUN=1` 跑一遍确认输出符合预期。
- 对 `encre-agent` 的首次同步受 §0.1 硬顺序约束（先 B2）。
- `ea-harness` / `ea-plugins` 即使同时由 `mirror.yml` 生成，也保留在映射中做兜底：两者内容相同则 `[OK]`，若远端在这 15 分钟内被 `mirror.yml` 推进，显式 lease 会让本次失败、下一轮收敛。

#### S2：`gitee_drift_check.sh`（只读巡检，**现在就能匿名跑**）

不需要任何凭证，只读 `ls-remote`，已内置 Gitee 429 退避。

```bash
#!/usr/bin/env bash
# gitee_drift_check.sh — Gitee 真源 vs GitHub 镜像 只读巡检（无需凭证）
set -uo pipefail

MAP=(
  "dunimd/encre-agent|Dunimd/encre-agent|master"
  "dunimd/ea-harness|Dunimd/Encre-Agent-Harness|main"
  "dunimd/ea-plugins|Dunimd/Encre-Agent-Plugins|main"
  "dunimd/piscesl1|Dunimd/PiscesL1|master"
  "dunimd-experimental/pisceslx|Dunimd-Experimental/PiscesLx|master"
  "dunimd/ri|Dunimd/Ri|master"
  "dunimd/zi|Dunimd/Zi|master"
  "dunimd/stadionos|Dunimd/stadionos|master"
)

head_sha() {  # $1=repo url, $2=branch
  local url="$1" branch="$2" out i
  for i in 1 2 3 4 5; do
    out=$(GIT_TERMINAL_PROMPT=0 timeout 30 git ls-remote "$url" "refs/heads/$branch" 2>/dev/null) || true
    if [ -n "$out" ]; then printf '%s' "${out%%[[:space:]]*}"; return 0; fi
    sleep $((i * 12))
  done
  printf 'UNREACHABLE'
}

printf '%-46s %-13s %-13s %s\n' "REPO (gitee -> github)" "GITEE" "GITHUB" "STATUS"
for row in "${MAP[@]}"; do
  IFS='|' read -r src dst branch <<< "$row"
  g="$(head_sha "https://gitee.com/$src.git" "$branch")"
  h="$(head_sha "https://github.com/$dst.git" "$branch")"
  if [ "$g" = "UNREACHABLE" ] || [ "$h" = "UNREACHABLE" ]; then st="UNREACHABLE"
  elif [ "$g" = "$h" ]; then st="OK"
  else st="DIFF"; fi
  printf '%-46s %-13s %-13s %s\n' "$src -> $dst" "${g:0:12}" "${h:0:12}" "$st"
done
```

> 说明：S2 只判"相等/不等/不可达"，不判"落后多少"。需要 `behind/ahead` 数字时用盘点报告附录 A 的 bare 仓比对法（要 fetch，受 429 影响）。

### 1.3 A3：8 仓映射表（+ 1 个未覆盖对象）

**纳入镜像的 8 条**

| # | Gitee 真源（唯一可写） | GitHub 镜像（只读） | 分支 | GitHub 现状 | 首次镜像动作 |
|---|---|---|---|---|---|
| 1 | `dunimd/encre-agent` | `Dunimd/encre-agent` | `master` | 双向分叉，GitHub 多 `99a6575` | **先 B2 再同步**，非快进 |
| 2 | `dunimd/ea-harness` | `Dunimd/Encre-Agent-Harness` | `main` | 与 Gitee 一致（`9cf54e6`） | 如常；镜像后注册为只读产物仓 |
| 3 | `dunimd/ea-plugins` | `Dunimd/Encre-Agent-Plugins` | `main` | 与 Gitee 一致（`d56e2db`） | 同上 |
| 4 | `dunimd/piscesl1` | `Dunimd/PiscesL1` | `master` | 落后 397 提交（无独有提交） | 快进；注意 §4.7 的验收口径 |
| 5 | `dunimd-experimental/pisceslx` | `Dunimd-Experimental/PiscesLx` | `master` | 落后 647 提交（无独有提交） | 快进；日常最活跃 |
| 6 | `dunimd/ri` | `Dunimd/Ri` | `master` | 一致（`b80fdb9`） | 无变化 |
| 7 | `dunimd/zi` | `Dunimd/Zi`（**目标**；现状 `mf2023/Zi`） | `master` | 与 `mf2023/Zi` 一致（`d43f7fd`） | 见 §4.4（默认方案） |
| 8 | `dunimd/stadionos` | `Dunimd/stadionos` | `master` | 落后 1 提交但少 94,911 文件 | 快进；大仓，首次推送慢，见 §4.5 |

> 注：第 7 行的目标 `Dunimd/Zi` **目前不存在**（§4.4 的默认方案是新建）。在 C2 建仓前，S2 该行会显示 `UNREACHABLE`、S1 该行推送会失败——属预期；如果不想等建仓，可临时把 S1/S2 的 `MAP` 第 7 行改为 `mf2023/Zi`，建仓后再换回。

**未覆盖对象（需拍板，但建议有默认处置）**

| 对象 | 现状 | 说明 |
|---|---|---|
| `dunimd-experimental/encre-agent` ↔ `Dunimd-Experimental/encre-agent` | 两边都在 `811c82d`（2026-12-06），是主仓分叉点快照，落后主仓 1 提交且已不活跃 | 默认：**不作为第 9 条镜像**；在两处 README 加"已归档，见 `dunimd/encre-agent`"；若团队认为实验仓需要保留，再补进映射 |

**不纳入镜像（本阶段）**

- 仅 GitHub：`Dunimd/ea-cwh`（11 文件 / 328 KB）、`Dunimd/ea-plugin-cli`（17 文件 / 504 KB）→ 走 B1 迁到 Gitee 后再纳入。
- 仅 Gitee：`dunimd/diaf`、`dunimd/ti`、`dunimd/xi` → 默认不建 GitHub 镜像（§4.3）。

### 1.4 A4：分支与标签规范

**现状（实测）**：Gitee 12 个仓中 11 个只有一条主干分支；`ti` 的 `main` 与 `master` 同 SHA。已核对的两个仓中，`piscesl1` 有 1 个 tag（`v0.3.1`，同时在 Gitee 与 GitHub 历史中），`encre-agent` 无 tag（其余仓未逐一核对 tag）。GitHub 侧多出 `trae/*` 分支，其中 `solo-agent-*` 是 2026-04 废弃实验。

| 类型 | 命名 | 从哪拉 | 合到哪 | 规则 |
|---|---|---|---|---|
| 主干 | 各仓既有默认分支：`master` 或 `main` | — | — | 受保护；禁止 force push；保持可构建 |
| 特性 | `feat/<issue>-<slug>`、`fix/<slug>` | Gitee 主干 | Gitee 主干（squash） | 合回后删除；**不镜像到 GitHub** |
| Agent 任务 | `agent/<task>-<yyyymmdd>` | Gitee 主干 | Gitee 主干（squash） | 一个任务一条分支；禁止长期占用；禁止直接推 GitHub |
| 实验 | `exp/<slug>` | Gitee 主干 | 不回流 | 仅存在于 `dunimd-experimental` 体系 |
| 发布 | `v<major>.<minor>.<patch>`（annotated tag） | 主干 | 随镜像同步 | 只在主干打；**与 `build.py`/`version.json` 的版本号一致**（`python build.py version-check` 校验） |

补充约定：
- **主仓 ← 实验仓** 用 `git merge --ff-only`（实测 `piscesl1` 是 `pisceslx` 的干净祖先，0 独有提交）。
- 镜像脚本只推默认分支 + tags；`feat/*`、`agent/*` 留 Gitee。
- GitHub 上 `trae/solo-agent-QSUJxa`、`trae/solo-agent-hAxGHr`（2026-04，各 1 提交，两仓 SHA 相同）在 B3 清理；`trae/agent-482ea8c5b57cb358` 里的 `docs/research/TEAM_REPOS_OVERVIEW_2026-12.md` 先在 Gitee 侧落一份，再清 GitHub 分支。

### 1.5 A5：只读仓标注（文案 + 落点）

`ea-harness` / `ea-plugins` 的 README 由 `encre-agent` 的源目录直接复制进产物仓，**若直接改产物仓的 README 会在下一次 `build.py mirror` 被覆盖**。所以标注必须加在源仓：

| 产物仓 | 实际来源文件（真源仓内） |
|---|---|
| `ea-harness` / `Encre-Agent-Harness` 根 README | `encre-agent/harness/README.md`、`encre-agent/harness/README.zh.md` |
| `ea-plugins` / `Encre-Agent-Plugins` 根 README | `encre-agent/core/ea_tools/README.md`、`encre-agent/core/ea_tools/README.zh.md` |

建议插入的横幅（放在首段标题之后，英文与中文各一份）：

```markdown
> **只读产物仓 / Read-only generated repository**
> 本仓库由 [`encre-agent`](https://gitee.com/dunimd/encre-agent) 的 `python build.py mirror` 自动生成，请勿直接提交或开 PR。
> 源码、Issue 与贡献入口：<https://gitee.com/dunimd/encre-agent>
>
> Generated from `encre-agent` by `python build.py mirror`. Do not commit or open PRs here.
```

GitHub 侧还需要（需 admin，归 B3）：
- 仓库 Description 加前缀 `[MIRROR] ` 并写明真源 URL；
- 默认分支保护（只允许镜像机器人 bypass）；
- 关闭 GitHub 上的"从 fork 提 PR 合并进主干"路径，或至少 README/描述注明 PR 去 Gitee。

### 1.6 A6：无凭证的只读基线（可选，成本极低）

- 用 S2 跑一次，把当前 8 仓的 `Gitee SHA / GitHub SHA / 状态` 存为基线（本清单写作时已有等价数据，见盘点报告 §3）。
- 可选：在运维机上对 8 个 bare mirror 做一次 `git bundle` 归档（`git bundle create <repo>.bundle --all`），作为首次同步前的回滚点。

### 1.7 A7：必须先看清的三处既有机制冲突

写进实施记录，避免落地时返工：

1. **`mirror.yml` 是 GitHub → Gitee 的写路径**：该 workflow 在 GitHub Actions 上运行，用两个 PAT 克隆 GitHub 产物仓，重新生成后**同时推 GitHub 与 Gitee**。这与"Gitee 唯一真源、只允许 Gitee → GitHub"存在方向张力。
   - 默认处置（B5）：**保留它作为 CI 执行面**，但明确为唯一例外——它只写 `ea-harness`/`ea-plugins` 两个"生成视图"，内容完全由已同步到 GitHub 的 `encre-agent` 决定，不引入独立内容；同时在文档与 AGENTS.md 里登记该例外。
   - 更严格处置（需改 workflow）：让 `mirror.yml` 只推 GitHub；Gitee 侧产物仓改由 Gitee 本地/定时在真源仓跑 `build.py mirror` 生成并推 Gitee。建议先走默认，等有 Gitee 侧执行器再切换。
2. **`build.py mirror` 默认会推"所有已配置 remote"**：本地若同时挂了 `origin` 与 `gitee` 就会双推。约定：本地逗留时**不挂 GitHub remote**，或跑 `python build.py mirror --no-push`（`--no-push` 已在 `build.py` 存在）。
3. **`piscesl1` 主仓的旧口径**：`AGENTS.md` §13 写"主仓库须等全部任务完成并通过验收后推送"。按新方向 GitHub 已不是主仓库而是镜像；**默认同步 `piscesl1`（快进到 `730ebb3`）**，同时把 §13 文案改掉。若团队坚持验收前不动 GitHub 的 PiscesL1，则把第 4 条从 S1 的 `MAP` 暂时移出即可，其余 7 条不受影响。

---

## 2. 需要团队提供的凭证与权限清单

**结论先说**：当前沙箱**没有任何写凭证**（无 `~/.git-credentials`、无 Gitee/GitHub token 环境变量、无 SSH key，`gh auth status` 未登录），所以 A 阶段只能做到"脚本与文档就绪"。B 阶段起需要下面的东西。

### 2.1 最小凭证集

| # | 凭证 / 权限 | 用于 | 最小范围 | 持有人/存放 | 备注 |
|---|---|---|---|---|---|
| 1 | **Gitee 个人令牌（写）** | 建仓（B1）、提交移植补丁（B2）、标 archived（C3） | 对应"私人令牌"scope：`projects` 读写；仅对 `dunimd` + `dunimd-experimental` 组织仓 | 运维机环境变量 `GITEE_TOKEN`（不进仓库）；或人工在开发机使用 | 组织管理员账号签发；若组织有"私人令牌仅限组织"选项则勾选 |
| 2 | **Gitee 建仓权限** | 创建 `dunimd/ea-cwh`、`dunimd/ea-plugin-cli` | 组织 Owner 或可建仓的成员 | 组织管理员 | 只有 Owner/Maintainer 能建组织仓 |
| 3 | **Gitee SSH key（ed25519）** | 运维机同步脚本读 Gitee（避免匿名 429）与推 Gitee | 只加公钥到签发账号；不设 passphrase 时按机器隔离 | 运维机 `~/.ssh/id_ed25519_mirror`（权限 600） | 比 HTTPS 令牌少一层泄露面 |
| 4 | **GitHub 写令牌（镜像机器人）** | S1 推送 8 个镜像仓 + `mirror.yml` 推送产物仓 | Fine-Grained PAT：仅 `Dunimd`/`Dunimd-Experimental` 下目标仓，`Contents: Read and write`、`Metadata: Read`、`Actions: Read`；设过期时间 | 运维机 `GH_TOKEN`；GitHub Actions 现有 `MIRROR_GITHUB_TOKEN` | 该身份需加入分支保护 bypass 名单，否则受保护分支推不进去 |
| 5 | **GitHub 仓库 Admin** | B3：开启分支保护、改描述、清理 `trae/*` 分支、归档 `mf2023/Zi` | Repo Admin（或组织 Owner） | 人工操作，一次性 | 无 API token 也可用网页完成 |
| 6 | **GitHub 组织建仓/转移权限** | `Dunimd/Zi` 目标仓（§4.4） | `Dunimd` org 的建仓权限 | 组织管理员 | 或由管理员手动 transfer `mf2023/Zi` |
| 7 | **`mf2023` 账号访问** | 归档 / 迁移 `mf2023/Zi` | 该账号登入 | 账号持有人 | 若只做"新建 `Dunimd/Zi`"，则只需要 org 权限，不需要 `mf2023` 登录 |
| 8 | **GitHub Actions Secrets 核对** | B5 及以后 | 读取/设置：`ENCRE_EA_SECRET`、`MIRROR_GITHUB_TOKEN`、`MIRROR_GITEE_TOKEN`；Variable `MIRROR_GITEE_USER` | GitHub 仓库 Settings（人工确认） | workflow 里已引用；`ENCRE_EA_SECRET` 缺失时 B2 后的 build 会按设计拒绝编译，需确认存在与轮换负责人 |
| 9 | **Agent 只读 Gitee 令牌** | 让 Agent 不受匿名 429 影响地读 Gitee | 只读 `projects`；不给写 | Agent 平台密钥库 / 环境变量 `GITEE_READ_TOKEN` | 见 §4.6；90 天轮换；只出现在读取侧，绝不配给可写 runner |
| 10 | **（可选）Gitee Go 构建机账号** | 仅当将来采用"方案 B：Gitee 侧直接 CI" | 待验证 | — | 当前不需要，方案 A（GitHub Actions 作为执行面）不依赖它 |
| 11 | **（可选）运维机 / 定时任务宿主** | 跑 S1 | 一台能出网 SSH 到 Gitee/GitHub 的机器，或已有 CI 的定时 job | 内部 | 也可以先手动在管理员机器上跑 |

### 2.2 权限之外、需要人工确认的三件事（我无法从外部判断）

1. **是否存在私有 Gitee 仓库**：匿名 API 只列 public。拿到 #1 或 #9 的令牌后，用 `GET /api/v5/orgs/{org}/repos?private=all&per_page=100` 可以一次性确认。
2. **GitHub 是否还有第 12 个仓**：匿名 API 403，本次只核对了任务给定的 11 个；拿到 #4 后 `gh repo list Dunimd --limit 200` 可确认。
3. **仓库保护现状与 Actions secrets 是否已配**：需 #5 或 #8。

### 2.3 凭证安全规则（建议写进运维约定）

- 令牌只放环境变量或平台密钥库；不进任何仓库、不进 `docs/`、不进聊天记录。
- 镜像机上的令牌只给"同步所需最小集"，不要用个人主令牌。
- 轮换：Gitee/GitHub 令牌 90 天；成员离队立即吊销；泄露时先吊销再重发（首次镜像前先做一次基线归档，便于回滚）。
- 审计：S1 每次运行记录 `时间 / 仓库 / 旧 SHA → 新 SHA / 操作者`；GitHub 侧开启 Audit log 关注直接 push。

### 2.4 当前阻塞点（如实列出）

| 阻塞 | 影响 | 解除条件 |
|---|---|---|
| 无 Gitee 写令牌/SSH key | B1/B2/C3 无法提交；B4 无法验证 | #1/#2/#3 |
| 无 GitHub 写令牌 | B3/B4 无法执行；无法删分支/开保护 | #4/#5 |
| 无 org 建仓权限 | 无法建 `ea-cwh`/`ea-plugin-cli`/`Dunimd/Zi` | #2/#6 |
| 无 Actions 设置查看权限 | 无法确认 `ENCRE_EA_SECRET` 等是否已配置 | #8 |
| Gitee 匿名 429 | 只读脚本会慢但可重试成功；写路径不能用匿名 | 用 SSH/token 统一替代匿名 |

---

## 3. `encre-agent` 移植范围建议

### 3.1 先把问题说准

之前报告里"2 文件 vs 340 行"的说法**不完整**。补充核对后，GitHub 独有提交 `99a6575` 的真实面是：

| 对象 | 规模 | 内容性质 |
|---|---|---|
| `build.py` | +103 / −9 | 8 条构建/打包修复：`ENCRE_EA_SECRET` 门控、`npm ci` 重试与 `rmtree_retry`、`TARGET_ARCH` 默认宿主架构、平台 extras 选择、剥除 publish token、Linux `C.UTF-8`、`_native` 原子同步、安装包改名 `EA-<version>-<arch>` |
| `.github/workflows/build-binary.yml` | +4 / −4 | 产物名从 `*Setup*` 改成 `EA-*`，与 `build.py` 新命名匹配 |
| `README.md` / `README.zh.md` | 各 +3 / −1 | 文档跟随 |
| `backend/benchmarks/runner.py` | 232 增 / 108 删 | **基准判分逻辑**：reasoning 模型判分 token 预算 1024→8192、重试 2→3、判分原始记录落盘、thinking/text delta 类型、自主运行提示后缀等。**不是构建修复** |
| `backend/tests/test_benchmark_suite.py` 等 | +123 / −22 等 | 上述判分改动的测试 |
| 其余约 700 个文件（整提交 709 文件，+53,473 / −45,254） | 占绝对多数 | **`task → ember` 重命名与重组**：删 `harness/encre/task/*`、删 `harness/encre/tools/toolset.py`、加 `core/encre/protocol/handlers/ember.py`、`test_ember_surface.py`、重写 `harness/encre/{loop,improve,memdir}`、`desktop/renderer` 等 |

Gitee 侧在分叉后走了另一条线（保留 `handlers/eok.py`、`harness/encre/task/*`、`test_eok_surface.py`，并新增 281 文件快照）。因此真正要选的不是"2 文件 vs 340 行"，而是三个选项：

| 选项 | 范围 | 结果 | 评价 |
|---|---|---|---|
| **A（推荐）** | 仅 build 层 2 文件：`build.py` + `.github/workflows/build-binary.yml`（README 两行按需） | 拿到 8 条构建/打包修复；冲突 0；可独立验证 | ✅ 立即做 |
| B | A + `runner.py` + 它的测试（约 4 个文件） | 多拿到基准判分改进；文本可套用但语义要与 Gitee 侧 `test_benchmarks.py`、`test_adaptive_capabilities.py` 的并行改动对账 | ⏸ 单列任务，不混入本次 |
| C | 整个 `99a6575`（709 文件） | 会引入 `task→ember` 改命名，与 Gitee 现有 `eok`/`task` 血缘冲突；28 文件冲突 | ❌ 否决（除非团队主动决定改名） |

### 3.2 推荐：选 A，先只搬 build 层

**理由（按证据强度排序）**

1. **它能干净落地**：已用 `git apply --check` 在 Gitee `master` 的树上验证——`build.py` + `build-binary.yml` 全部 hunk 通过，仅 1 个 hunk 偏移 −2 行（因为 Gitee 只在 `build.py` 改了 2 行 `tiktoken_ext` 隐藏导入，与这些 hunk 无关）。零冲突。
2. **它与 Gitee 现有代码自洽**：Gitee 的 `native/crates/encre-py/src/lib.rs:157-162` 已有 `option_env!("ENCRE_EA_SECRET")`，所以 `require_build_secret()` 不是空转的——在 Gitee 上调真能阻止"不带 secret 的构建产出行为不同的 `_native`"。
3. **它解的是真问题**：这 8 条都是发布链路阻断项（`npm ci` 在 overlay 文件系统上 `EAGAIN`、Apple Silicon 上打出 x64 安装包、rpm 因 locale 编码失败、repo 无 remote 时 electron-builder 崩溃、安装包名字与 workflow 的 `path:` 不匹配）。不移植就会继续以同样方式复发。
4. **把 `runner.py` 混进来会让验收变模糊**：它的改动是判分逻辑（模型 token 预算、重试、thinking 字段），需要真实跑基准才验证得了；放进"构建修复"分支会让"这分支只做构建"的审查边界失效。而且 Gitee 在 `test_benchmarks.py`、`test_adaptive_capabilities.py` 上也有自己的改动，虽 `git apply` 文本能过，但语义必须重跑测试才能确认。
5. **选项 C 不能做**：那 700 个文件的 `task→ember` 改名会覆盖 Gitee 已合入的 `eok`/`task` 代码与测试；28 处冲突里正是 `core/encre/{iclaw,protocol/handlers,server,transport}`、`harness/encre/{loop,improve,memdir}` 这些核心路径。且提交信息本身没有宣布这次改名——属于"同一提交塞了大批无关改动"，更不能整颗 cherry-pick。

**具体落地步骤（B2 阶段，走 `feat/port-gh-build-fix` 分支）**

1. 在 Gitee `encre-agent` 从 `master` 拉 `feat/port-gh-build-fix`。
2. 从 GitHub 镜像（`Dunimd/encre-agent` 的 `99a6575`）提取两份文件相对分叉点 `811c82d` 的 diff：
   ```bash
   git clone --filter=blob:none git@github.com:Dunimd/encre-agent.git /tmp/gh-encre
   cd /tmp/gh-encre
   git diff 811c82d 99a6575 -- build.py .github/workflows/build-binary.yml > /tmp/gh-build-layer.patch
   ```
   （`811c82d` 是两侧分叉点；新 clone 里若没有该提交，可先 `git fetch` 或改用 `git show 99a6575 -- <paths>` 自行生成。）
3. 在 Gitee 工作副本 `git apply --check /tmp/gh-build-layer.patch` → 通过后 `git apply`。
   - 预期：`build.py` 命中 10 个 hunk，`build-binary.yml` 命中 1 个；无冲突。
4. 人工核对 8 个修复点是否都在（对照 §3.1 清单），确认：
   - `build.py` 中 `require_build_secret()` 在 `build()` 入口被调用；
   - `clean()` 与复制安装包的 glob 已对齐为 `EA-*`；
   - `build-binary.yml` 的 `upload-artifact` glob 与 `build.py` 产出的 `EA-<version>-<arch>.<ext>` 一致。
5. 跑验证（见 §3.3）——其中 `ENCRE_EA_SECRET` 需在环境里提供占位值才能过 `require_build_secret`。
6. 提交（信息建议：`fix(build): port packaging fixes from 99a6575 (build layer only)`），推送 Gitee 分支；评审合入 `master`。**不要在这个分支里带任何 runner/ember 改动。**

### 3.3 验收步骤（B2 完成判据）

| 检查 | 命令 / 方法 | 期望 |
|---|---|---|
| 语法 | `python -m py_compile build.py` | 无输出、退出码 0 |
| 补丁完整性 | `git diff --stat` 仅含 `build.py`、`.github/workflows/build-binary.yml`（+ 可选 README） | 2–4 文件 |
| 版本一致性 | `python build.py version-check` | 通过 |
| secret 门控生效 | 不设 `ENCRE_EA_SECRET` 运行 `python build.py` | 在编译前拒绝并给出提示（退出码非 0），不产出 `_native` |
| 命名一致性 | 审阅 `build.py` 的 `EA-*` glob 与 `build-binary.yml` 的 artifact glob | 逐字一致 |
| 平台分支 | 审阅 `install_deps` 的 extras 选择（Windows `windows` / Darwin `macos`）、`LANG/LC_ALL` 仅 Linux 设置 | 与注释描述一致 |
| 端到端（有环境时） | 在 Linux 上 `python build.py`（需系统依赖与 `ENCRE_EA_SECRET`） | 产出安装包名匹配 workflow 的 `path:` |

### 3.4 后续单列任务（不做进本次构建修复）

- **追踪项 T-runner**：从 `99a6575` 取出 `backend/benchmarks/runner.py` 及其 4 个测试文件，在 Gitee 上单独评估（跑对应测试 + 一次基准冒烟）。文本层面已验证可套用；是否合入取决于团队是否要这批判分改进，以及它与 Gitee 侧测试改动的语义对账。
- **追踪项 T-ember**：`task→ember` 重命名与 `harness/encre/task/*` 删除**不在建议范围**；如团队确实要统一命名，应作为独立架构决策与独立提交在 Gitee 上做，而不是回收旧提交。

---

## 4. 其余 6 项待拍板事项：建议默认值

> 原则：默认值选"不阻断流程、可逆、成本低"的方案；每项均给出理由与代价，团队可只改其中任意一项。

### 4.1 GitHub 是否接受"只读镜像"定位（含分支保护）

- **建议默认：接受。**
  - 8 个镜像仓默认分支开启保护：禁止 direct push、禁止 force push、禁止删分支；**bypass 名单**只放镜像机器人身份（`GH_TOKEN` 对应账号）与 `MIRROR_GITHUB_TOKEN` 对应账号；允许管理员紧急 bypass。
  - 仓库 Description 加 `[MIRROR]` 前缀并指向 Gitee 真源；保留 Issues 给外部反馈；PR 入口在描述里导向 Gitee。
  - 关闭/清理无用的 `trae/*` 分支（含两个 2026-04 的 `solo-agent-*`）。
- **理由**：不设保护的话，下一次"顺手在 GitHub 修个 bug"又会造出第二个 `99a6575`；当前 GitHub 已经没有可作为真源的历史（PiscesL1 缺 proofs/测试/模态整改，stadionos 连内核都没有）。
- **代价**：GitHub 侧不能再直接合并 PR；对外部贡献者的入口改为 Gitee（Gitee 同样公开、可 fork/PR）。需要 GitHub admin 做一次性配置，且必须把镜像机器人加入 bypass，否则 `mirror.yml` 与 S1 推送会被拒。
- **若否决**：退化为"双向可写 + 定期人工对账"，`encre-agent` 这类分叉会反复出现；至少也要先给镜像机器人开专用通道，避免人工误推。

### 4.2 `ea-cwh` / `ea-plugin-cli` 是否在 Gitee 建仓

- **建议默认：建仓并迁移，纳入镜像（C1）。**
  - 在 `dunimd` 组织新建同名公开仓（`ea-cwh`、`ea-plugin-cli`），用 `git clone --mirror` 从 GitHub 拉全历史后 `git push --mirror` 到 Gitee；默认分支 `main`。
  - 迁完后把两条映射补进 S1/S2 的 `MAP`，并把 GitHub 侧改为镜像（保护同上）。
- **理由**：两仓很小（`ea-cwh` 11 文件 / 328 KB，`ea-plugin-cli` 17 文件 / 504 KB）；且被 `encre-agent` 的 `build.py`、`backend/tests/test_plugin_cli.py`、`test_ea_cwh.py` 引用，Encre 链的真源完整性缺了它们就不闭环。
- **代价**：需要组织建仓权限；一次小规模的镜像迁移；`ea-cwh` 索引为空属现状，迁移不改变。
- **若否决**：在真源清单里把这两个仓明确标为"仅 GitHub，豁免镜像"，否则文档与实际永远对不上。

### 4.3 `diaf` / `ti` / `xi` 三个仅 Gitee 仓的归属

- **建议默认：归档保留，不补 GitHub 镜像。**
  - 三个仓在 Gitee 上标记 `archived`（或在各自 README 顶部加一行归档说明与替代者指向；`diaf` 指向 `encre-agent`）。
  - 不删除仓库、不改可见性；GitHub 不新建镜像。
- **理由**：最后提交分别是 2026-01-03（diaf）、2026-02-27（ti）、2026-05-10（xi），且 `ti`/`xi` 无 README、`diaf` 仅有模板 README；`diaf`（Dunimd Intelligent Agent Framework）与 Encre 链功能重叠，疑为前代。总规模 611 文件，镜像成本虽低，但维护责任没人认领。
- **代价**：GitHub 上找不到这三个仓（目前本来也没有）；若其中某仓其实活跃，需要补建镜像。
- **若否决（判定仍活跃）**：在 GitHub 建同名空仓并加入映射，成本也低；但建议先由负责人写清用途再建。

### 4.4 `Zi` 是否迁到 `Dunimd` 组织

- **建议默认：GitHub 镜像目标定为 `Dunimd/Zi`（新建），`mf2023/Zi` 保留为 archived 指针。**
  - Gitee 真源仍是 `dunimd/zi`（与 `mf2023/Zi` 当前同 SHA，`d43f7fd`）。
  - 新建 `Dunimd/Zi` 后由 S1 首次镜像；`mf2023/Zi` 在 GitHub 上归档（Archive），README 首行写"已迁移至 Dunimd/Zi"。
- **理由**：让 8 条映射的 GitHub 目标全部落在组织名下，权限与镜像机器人统一；用新建而不是直接 `transfer`，避免动个人号权限与旧链接重定向的不确定性。
- **代价**：旧链接不会自动 301；需要在旧仓描述/README 留指针。需要 `Dunimd` 组织建仓权限 + `mf2023` 账号归档（或只做新建，旧仓暂不动亦可）。
- **若否决**：保留 `mf2023/Zi` 作为镜像目标，S1 与保护配置要对这个个人仓单独授权（该仓不在 org 下，令牌范围需单独包含它）。

### 4.5 `stadionos` 的 95,049 文件内核树是否继续整体进 Git

- **建议默认：维持现状（整树单仓），但加一条"浅克隆"使用约定。**
  - 仓库不动结构；`AGENTS.md`/脚本注明：Agent 与 CI 只需拉当前状态时用 `git clone --depth 1`；需要历史/`bisect` 才全量。
  - 同时在 B 阶段验证一次 Gitee 单仓容量/推送是否触顶（当前 477 MB；本地已能完整 clone，未知的是 Gitee 侧推送上限与告警阈值，需登录确认）。
  - 只有当 Gitee 推送/容量出现硬告警时，才切到**拆分方案**（内核源码改 submodule 或"只留补丁 + 外部内核仓库"）。
- **理由**：整树进仓对 `git bisect` 与构建最简单；477 MB 对代码托管仍属可接受量级（这是"必要的大"，不是垃圾数据）。拆分会改动内核构建脚本，并让"单仓可复现"变成两段式依赖，属于结构性成本。
- **代价**：全量 clone 每次 ~477 MB（已实测）；首次镜像向 GitHub 的推送会较慢，脚本中已允许复用本地 bare 镜像避免重复下载。
- **若否决（选拆分）**：需指定 submodule 的承载地址（Gitee 单独仓还是外部内核镜像）与补丁维护流程；这是独立排期，不影响本次同步脚本。

### 4.6 是否给 Agent 配只读 Gitee token

- **建议默认：配一个专用只读令牌，但保留"无凭证兜底"。**
  - 单独建一个只读身份（或仅 `projects: read` 的私人令牌）存于 Agent 平台密钥库；只出现在只读路径（clone/巡检/读文件），**绝不下发给可写 runner**。
  - 轮换周期 90 天；S2 支持 `GITEE_READ_TOKEN` 环境变量后，有则带、无则匿名+退避。
- **理由**：实测匿名读 Gitee 单个仓平均触发 1–2 次 429，退避 15–25s；给只读 token 能显著降低 Agent 盘点/同步确认的失败率，且即使泄露只影响公开仓的读取（不扩大权限面）。
- **代价**：多一个凭据要管理/轮换；需要能签发只读令牌的 Gitee 账号。若只偶尔人工读仓，匿名+退避也可接受。
- **若否决**：仅在 Agent 侧使用匿名 + 脚本内部退避；同时把 429 当作正常失败重试处理，不视为故障。

### 4.7 顺带确认（不属于 6 项，但影响首次镜像顺序）

- **`piscesl1` 主仓是否立刻随镜像推进到 `730ebb3`？** 建议**默认是**：GitHub 已定位为只读镜像，不再是 `AGENTS.md` §13 所说的"主仓库"；首次镜像不应留下一个"落后 397 提交的镜像"。若团队仍希望"验收后再动 GitHub 的 PiscesL1"，只需把它从 S1 的 `MAP` 暂时移出，不影响其余 7 条，也不影响 `pisceslx`（实验）与 `encre-agent`。此项与 `AGENTS.md` §13 的文案修改绑定。
- **`dunimd-experimental/encre-agent` 的去留**：建议默认**不作为第 9 条镜像**，README 写"已归档，见 `dunimd/encre-agent`"；它两边都停在 `811c82d`，继续维护只会制造第三份快照。

---

## 5. 落地完成判据（验收）

- [ ] A 阶段：S1/S2 脚本落盘运维机或私有 `repo-ops` 仓；`bash -n` 通过；S2 匿名跑出 8 行结果（当前预期 3 行 `OK`：`ea-harness`、`ea-plugins`、`ri`；`encre-agent`/`piscesl1`/`pisceslx`/`stadionos` 为 `DIFF`；`Zi` 在 C2 建仓前为 `UNREACHABLE`）。
- [ ] B1：`dunimd/ea-cwh`、`dunimd/ea-plugin-cli` 在 Gitee 可匿名 clone，HEAD 与 GitHub 一致（迁移当刻）。
- [ ] B2：`encre-agent` Gitee `master` 含 `require_build_secret` / `EA-*` 命名 / 宿主架构默认值等 8 项；`python build.py version-check` 通过；分支历史里没有夹带 `ember` 或 `runner.py` 的改名。
- [ ] B3：8 个镜像仓默认分支保护生效；镜像机器人可推；GitHub 上不再有 `solo-agent-*` 分支；仓库描述带 `[MIRROR]` 并指向 Gitee。
- [ ] B4：S2 输出 8/8 `OK`；`S1 DRY_RUN=1` 再次运行 0 条待同步。
- [ ] B5：`mirror.yml` 的方向例外已登记（或在 Gitee 侧有执行器后改单向）；本地不会误双推。
- [ ] C 阶段按 §4 默认值执行完毕（或逐条记录了团队的否决与替代）。

---

## 6. 本次未做 / 未验证（如实声明）

1. **未改任何代码、未提交、未推送**；本文件是唯一新增的交付物。
2. 未实际运行 S1（无写凭证，仅做 `bash -n` 语法校验）；S2 已用截取的两个真实仓库（`ri`、`piscesl1`）实测跑通：输出 `dunimd/ri -> Dunimd/Ri ... OK`、`dunimd/piscesl1 -> Dunimd/PiscesL1 ... DIFF`。
3. 未验证 Gitee 单仓容量/推送上限（`stadionos` 477 MB 的推送是否会触发告警）——需登录后台查看配额；也未验证 Gitee 是否支持 partial clone。
4. 未验证 `ENCRE_EA_SECRET`、`MIRROR_GITHUB_TOKEN`、`MIRROR_GITEE_TOKEN` 在 GitHub Actions 中当前是否已配置——workflow 引用了它们，但设置页看不到。
5. 未确认是否存在私有 Gitee 仓、GitHub 是否还有第 12 个仓（均为未鉴权 API 的可见性限制，见 §2.2）。
6. 未对 `runner.py` 的判分改动做语义验证（只验证了补丁文本可套用），也未判断 `ember` 改名是否值得在 Gitee 重做——两者都留给团队拍板。
