# InterviewCoachAgent

从岗位要求与简历出发，进行有上下文的模拟面试，把回答中的薄弱点变成下一次练习计划。

**作者目录：Anona03**（取本机 Git 用户名） · Python 3.10+ · Jupyter Notebook · DeepSeek / Chat Completions 兼容接口

本项目是独立可运行的作品集 MVP。默认采用虚构资料与离线规则，**无需 API Key 即可完整演示**。
真实模式使用三个独立职责的模型调用，由 Python 显式调度。它们是逻辑 Agent，不需要多个后台进程。
本模块专注模拟面试练习、薄弱点记忆与复盘，可作为独立项目运行。

## 架构与闭环

```mermaid
flowchart TD
    A[目标岗位 + JD + 简历文本] --> P[PlannerAgent<br/>Plan-and-Solve：技能拆解与面试提纲]
    M[(Memory<br/>简历上下文 / 历史薄弱点)] --> P
    P --> I[InterviewerAgent<br/>初问 + 额外 3～5 次追问]
    M --> I
    I --> U[候选人回答]
    U --> R[ReflectionAgent<br/>五维证据评分 + 如果重答示范]
    R -->|未完成本主题| I
    R -->|每次回答更新本会话聚合值| M
    R -->|完成或提前结束| O[Markdown 复盘<br/>雷达图 + 薄弱点 + 改进计划]
    M --> N[下次必考清单]
    N --> P
```

| 组件 | 输入 | 输出与职责 |
|---|---|---|
| `PlannerAgent` | 目标岗位、JD、简历、相关历史弱项 | 岗位要求摘要、能力主题、初问、考点；优先安排相关弱项 |
| `InterviewerAgent` | 当前主题、上一轮回答和点评、简历、历史弱项 | 每次一个追问，聚焦未解决缺口 |
| `ReflectionAgent` | 当前问题与回答、同主题历史、考点 | 结构化评分、回答原文证据、缺口、重答示范、练习任务 |
| `InterviewCoach` | Agent 输出与会话状态 | 控制轮次、逐轮保存、恢复、结束与导出 |
| `MemoryStore` | 当前会话各主题的聚合表现 | 按候选人 / 岗位隔离的 JSON 记忆与复测清单 |

这里的 Plan-and-Solve 体现为先形成可审阅计划，再按提纲逐题执行；不是某个框架算法的复刻。
“第 8 章 Memory”按本地持久记忆闭环实现；未假设或声称使用未提供的教材专用接口。

## 快速运行

在 PowerShell 中克隆并进入项目目录：

```powershell
git clone https://github.com/Anona03/Anona03-InterviewCoachAgent.git
cd Anona03-InterviewCoachAgent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install "jupyterlab>=4.3,<5"
.\.venv\Scripts\python.exe -m jupyterlab main.ipynb
```

打开 `main.ipynb`，选择 `.venv` 中的 Python 内核并 **Run All**。Notebook 默认 `MODE="demo"`，
会自动完成两个主题、10 次回答：Python 初问 + 3 次追问，RAG 初问 + 5 次追问。
Notebook 已保留一份实跑输出，可直接预览。每次重新运行会创建新的演示记忆目录，便于复现。
如果使用已有 Jupyter 或 VS Code Notebook 编辑器，可以省略 JupyterLab 的额外安装。
`requirements.txt` 包含运行、内核和无界面验收所需依赖，前端编辑器按个人习惯选择。

只运行命令行演示：

```powershell
.\.venv\Scripts\python.exe -X utf8 coach.py
```

输出位置会打印在终端，通常为 `runtime/demo/reports/<会话ID>/report.md`。
重复运行 CLI 会复用演示记忆，第二场可能把薄弱主题提前；Notebook 每次使用新目录。

想用自己的回答试一下离线流程：

```powershell
.\.venv\Scripts\python.exe -X utf8 coach.py --interactive
```

离线题库目前覆盖 Python/API、RAG/评测、SQL/数据、容器/部署；其他要求使用通用题目。
离线分数由关键词、长度与表述线索生成，单维最高 4 分，**不能用于衡量真实面试能力**。

## 真实模型模式

复制配置并在本地填写：

```powershell
Copy-Item .env.example .env
```

```dotenv
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_TIMEOUT_SECONDS=90
LLM_MAX_TOKENS=4096
```

将简历与 JD 保存为 UTF-8 文本，例如 `runtime/my_resume.txt` 和 `runtime/my_jd.txt`，然后运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 coach.py --live --interactive `
  --profile-id "my-profile" --role "AI 应用开发实习生" `
  --resume runtime/my_resume.txt --jd runtime/my_jd.txt `
  --topics 2 --min-followups 3 --max-followups 5
```

每次仅输入当前问题的回答。`/pause` 保存进度退出，`/stop` 用已答内容生成报告。
按 Ctrl+C 或输入结束符也会保留当前待答问题。空回答不会扣分或消耗点评请求。

恢复相同会话，使用启动时打印的检查点路径：

```powershell
.\.venv\Scripts\python.exe -X utf8 coach.py --live --interactive `
  --restore runtime/live/sessions/<会话ID>.json
```

恢复时保留原模式、资料、提纲、轮数配置和待答问题。已结束的会话可以再次导出报告，无法继续提交回答。
恢复离线交互时去掉 `--live`，使用对应演示会话的路径。

在 Notebook 中，替换输入资料并设置 `MODE="live"`、`RUN_INTERACTIVE=True`。
真实模式不会自动使用虚构样例回答。传给模型的资料包括简历、JD、回答及同主题历史；
请自行决定使用哪些资料。`.env` 和 `runtime/` 已加入本项目忽略规则。

默认示例按照 [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
与 [JSON Output](https://api-docs.deepseek.com/guides/json_mode/) 实现，未依赖 OpenAI SDK。
DeepSeek 域名会显式关闭 thinking，以获得直接的结构化输出。其他服务商按通用 Chat Completions 请求发送，
需支持 `response_format={"type":"json_object"}`；兼容性须在对应服务上验证。
API 根地址末尾不要填写 `/chat/completions`；程序会自动追加。

2 个主题、每题 3～5 次追问，正常需要 **15～23 次模型请求**：规划 1 次、追问 6～10 次、点评 8～12 次。
每次调用最多尝试 2 次，用于一次临时错误重试或一次结构 / 引用修正。
401 等配置错误不重试；截断输出会提示调整 token 上限。模型模式需要服务商账户与相应额度。

## 评分、追问与记忆规则

| 维度 | 权重 | 关注点 |
|---|---:|---|
| 技术准确性 | 30% | 概念、实现与边界是否正确 |
| 回答结构 | 20% | 是否有清晰顺序、直接回应问题 |
| 实践证据 | 20% | 个人贡献、可核实的经历和结果 |
| 取舍与验证 | 20% | 替代方案、失败场景、验证方法 |
| 表达清晰度 | 10% | 是否具体且易于理解 |

各维 0～5 整数：0 无证据、1 严重欠缺、2 部分掌握、3 基本可用、4 清晰扎实、5 深入且有验证。
每个非零评分须提供当前回答的逐字引用，代码检查引用确实出现，无法自动保证判断的语义正确。
重答示范要求不编造经历和数字；未知部分标 `【待补充】`。模型辅助点评仍需人工核对。

- **总分**：`20 × Σ(维度分 × 权重)`；报告对已答轮次取算术平均，未答题不计为零。
- **追问**：初问计为第 0 轮；至少额外追问 3 次。此后本轮低于 70 分或点评官要求继续，则增加追问，最多 5 次。可把上下限都设为 3、4 或 5。
- **进入必考清单**：任一会话中主题均分低于 70。按最新主题均分排序，分低的优先。
- **退出清单**：同一主题连续两次不同会话均分达到 80。该规则表示练习稳定性，不等同于客观掌握证明。
- **记忆去重**：每轮更新当前会话的主题均分；同一会话多次保存 / 导出不会算多次练习。提前结束的会话只统计已答内容。
- **隔离**：候选人 ID + 目标岗位生成上下文键。请为不同候选人设置不同 ID；换岗位后使用独立清单。
- **中断恢复**：提问和成功点评后分别原子保存 JSON；无效模型输出不会提交为本轮回答。JSON 损坏时显式报错，保留原文件。

Memory 是面向 MVP 的单进程、本地 JSON 实现，不支持并发写入与跨设备同步。
简历与 JD 保存在会话检查点，跨会话的 `memory.json` 保存薄弱主题聚合；提问时同时读取两者。
历史主题靠稳定的 `skill` 名称对齐；真实模型可能出现同义名称漂移，需要进一步规范技能字典。
历史必考项只有仍与当前 JD 有关时才应被安排。

## 运行截图与样例报告

以下截图来自执行后的 Notebook 的静态 HTML 渲染，使用虚构输入；不是模型在线调用记录。

![Notebook 提纲与运行结果](assets/notebook-plan.jpg)

![Notebook 复盘雷达图](assets/notebook-report.jpg)

可直接查看 [完整样例报告](examples/report.md)、[雷达图](examples/radar.png)
与 [结构化会话记录](examples/session.json)。报告与图片可一起复制到作品集。

## 目录与验收

```text
Anona03-InterviewCoachAgent/
├── main.ipynb              # 分步讲解 + 可执行演示 + 已保存输出
├── README.md               # 架构、运行方式、截图与限制
├── requirements.txt
├── .env.example
├── .gitignore
├── coach.py                # 三个 Agent、模型后端、状态机、记忆、报告、CLI
├── data/
│   ├── resume.txt          # 虚构简历
│   ├── jd.txt              # 虚构岗位
│   └── demo_answers.json   # 自动演示回答
├── assets/                 # 实际运行截图
├── examples/               # 虚构资料生成的 Markdown / PNG / JSON
├── tests/test_coach.py      # unittest；模型 API 仅使用 MockTransport
├── tools/
│   ├── build_notebook.py   # 从可审阅源码重建 Notebook（会清空已有输出）
│   └── verify_notebook.py  # 用当前 Python 内核执行并校验
└── runtime/                # 本地资料、记忆、检查点、报告；不提交
```

```powershell
# 状态机、记忆与 API 失败处理检查
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v

# 从头执行 Notebook，导出虚构样例与可截图的静态 HTML
.\.venv\Scripts\python.exe -X utf8 tools/verify_notebook.py --export-example --html

# 检查依赖一致性
.\.venv\Scripts\python.exe -m pip check
```

Notebook 验收使用 [NBClient](https://nbclient.readthedocs.io/en/latest/client.html)，
为当前虚拟环境创建临时内核配置，不更改用户全局 Jupyter 内核。
`verify_notebook.py` 只接受 `MODE="demo"`，防止验收命令意外调用真实模型。

目前验证范围：离线端到端、Notebook 实跑、真实 API 请求契约的模拟测试。
交付时验收结果：23 项行为检查通过，Notebook 的 8 个代码单元执行无错误，
默认样例完成 10 次回答，`pip check` 未发现依赖冲突。
本次未使用个人 API Key 验证在线模型质量或服务商账户连通性。
