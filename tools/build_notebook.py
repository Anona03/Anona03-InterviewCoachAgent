"""Rebuild the reviewable notebook source; execute with verify_notebook.py."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source):
    cells.append({"cell_type": "markdown", "id": f"cell-{len(cells):02d}", "metadata": {},
                  "source": textwrap.dedent(source).strip().splitlines(keepends=True)})


def code(source):
    cells.append({"cell_type": "code", "id": f"cell-{len(cells):02d}", "metadata": {},
                  "execution_count": None, "outputs": [],
                  "source": textwrap.dedent(source).strip().splitlines(keepends=True)})


md("""
# InterviewCoachAgent · 从回答到下一次进步

**作品集 MVP / Anona03** · Python 3.10+ · 三个逻辑 Agent · 本地记忆

输入目标岗位、JD 和简历，先生成提纲，再进行逐题追问与证据评分，最后输出复盘报告。
本 Notebook 默认使用**虚构资料 + 确定性离线演示**，无需 API Key，直接 Run All。
演示分数只用来展示流程，不代表真实能力。真实模型模式需在下方显式启用。

```text
目标岗位 + JD + 简历
        ↓
PlannerAgent ── 技能拆解 → 面试提纲（Plan-and-Solve）
        ↓                         ↑
InterviewerAgent ← Memory（同一候选人 / 同一岗位的薄弱点）
        ↓ 初问 + 额外 3～5 次追问
候选人回答 → ReflectionAgent → 五维证据评分 / 如果重答
        ↑            ↓
        └── 下一问   Memory → 下次必考清单
                     ↓
          Markdown 复盘 + 雷达图 + 改进计划
```

实现集中在 `coach.py`，Notebook 展示调用过程。三个 Agent 由显式状态机调度，
没有后台自主执行或多进程依赖。
""")
md("""
## 1 · 环境与输入

先按 README 安装 `requirements.txt` 并选择项目虚拟环境内核。
若在仓库根目录启动，会自动寻找当前作品集目录。演示不会读取 `.env` 或发起网络请求。
""")
code('''
from pathlib import Path
from uuid import uuid4
import sys
import json
import html
from IPython.display import display, Markdown, HTML, Image

ROOT = Path.cwd()
if not (ROOT / "coach.py").exists():
    ROOT = ROOT / "Anona03-InterviewCoachAgent"
if not (ROOT / "coach.py").exists():
    raise RuntimeError("请在作品集目录或它的父目录启动 Notebook")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach import (
    Context, Config, DemoBackend, LLMBackend, LLMSettings,
    InterviewCoach, average_scores, run_interactive, DIMENSIONS, md_text,
)
print("导入完成；演示模式不需要密钥。")
''')
code('''
# 默认 Run All 会自动完成离线演示。
MODE = "demo"                      # "demo" 或 "live"
RUN_INTERACTIVE = False             # live 时设为 True，明确启用交互与网络请求
PROFILE_ID = "fictional-demo"       # 真实练习请换成稳定的候选人 ID
TARGET_ROLE = "AI 应用开发实习生"
RESUME_PATH = ROOT / "data/resume.txt"  # 真实练习请换成自己的 UTF-8 文件
JD_PATH = ROOT / "data/jd.txt"
CONFIG = Config(topic_count=2, min_followups=3, max_followups=5)

if MODE not in {"demo", "live"}:
    raise ValueError("MODE 必须是 demo 或 live")
if MODE == "live" and (not RUN_INTERACTIVE or PROFILE_ID == "fictional-demo"):
    raise ValueError("真实练习请替换资料与 PROFILE_ID，并显式设置 RUN_INTERACTIVE=True")

context = Context(
    profile_id=PROFILE_ID, target_role=TARGET_ROLE,
    resume=RESUME_PATH.read_text(encoding="utf-8"),
    jd=JD_PATH.read_text(encoding="utf-8"),
)
backend = DemoBackend() if MODE == "demo" else LLMBackend(LLMSettings.from_env(ROOT / ".env"))
# 每次演示从一份新的记忆开始；真实练习复用 runtime/live。
runtime_dir = ROOT / "runtime" / (f"notebook-demo/{uuid4().hex}" if MODE == "demo" else "live")
display(Markdown(f"**模式：** {MODE} · **目标岗位：** {md_text(TARGET_ROLE)}\\n\\n{md_text(context.jd)}"))
''')
md("""
## 2 · PlannerAgent：先拆解，再安排

Plan-and-Solve 在这里对应“岗位要求 → 能力主题 → 初问与考点”的可审阅计划。
`analysis` 保存简短的计划依据。真实模式通过 JSON Schema 校验模型输出；
离线模式从有限题库匹配 JD，未匹配要求使用通用模板。
""")
code('''
coach = InterviewCoach.start(context, backend, runtime_dir, CONFIG)
display(Markdown("\\n".join(f"- {md_text(step)}" for step in coach.session.plan.analysis)))
rows = ["| 顺序 | 能力 | JD 依据 | 初问 |", "|---|---|---|---|"]
for i, topic in enumerate(coach.session.plan.topics, 1):
    rows.append(f"| {i} | {md_text(topic.skill)} | {md_text(topic.requirement)} | {md_text(topic.question)} |")
display(Markdown("\\n".join(rows)))
''')
md("""
## 3 · InterviewerAgent × ReflectionAgent：追问与点评

每个主题先初问，再至少追问 3 次。第 3 次后，若当前分数低于 70，或点评官认为
仍需深挖，则继续，最多追问 5 次。轮数由代码强制约束。

评分维度：技术准确性 30%、回答结构 20%、实践证据 20%、取舍与验证 20%、表达清晰度 10%。
每维 0～5 分，加权换算为百分制；每个非零评分必须引用当前回答原文。
每次提交后都会保存检查点与本会话的主题表现；重复导出不会累计成新会话。
""")
code('''
report_path = None
if MODE == "demo":
    fixtures = json.loads((ROOT / "data/demo_answers.json").read_text(encoding="utf-8"))
    while pending := coach.next_question():
        topic = coach.session.plan.topics[pending.topic_index]
        candidates = fixtures.get(topic.skill, fixtures["default"])
        answer = candidates[min(pending.followup_index, len(candidates) - 1)]
        feedback = coach.submit(answer)
        label = "初问" if pending.followup_index == 0 else f"追问 {pending.followup_index}"
        display(Markdown(
            f"**{md_text(topic.skill)} / {label}** · {feedback.scores.total():.1f}/100\\n\\n"
            f"**问：** {md_text(pending.question)}\\n\\n**答：** {md_text(answer)}\\n\\n"
            f"**缺口：** {md_text('；'.join(feedback.gaps) or '本轮未标记新的缺口')}"
        ))
else:
    # /pause 保留进度；/stop 用已答内容导出报告；空回答不会计分。
    report_path = run_interactive(coach)
''')
md("""
## 4 · 逐项证据与“如果重答”

下面展示最近一次回答的完整评分卡。重答示范中的 `【待补充】` 需要你用真实经历填入，
不能当作新增项目事实。演示评分是关键词与表述线索规则；真实模式由模型判断，仍需人工核对。
""")
code('''
if coach.session.turns:
    last = coach.session.turns[-1]
    rows = ["| 维度 | 分数 / 5 | 原文证据 | 点评依据 |", "|---|---:|---|---|"]
    for key, (label, _) in DIMENSIONS.items():
        item = getattr(last.reflection.scores, key)
        rows.append(f"| {label} | {item.score} | {md_text(item.quote)} | {md_text(item.reason)} |")
    display(Markdown("\\n".join(rows)))
    display(Markdown("**如果重答：** " + md_text(last.reflection.improved_answer)))
else:
    print("尚无已评分回答。")
''')
md("""
## 5 · 本地 Memory：下次必考清单

记忆以候选人 ID 与目标岗位生成隔离键。主题会话均分低于 70 时进入清单；
同主题连续两次不同会话达到 80 分才移出。未练到的历史主题保留。
每次回答会更新本会话聚合值，不会把同一会话的 6 轮当成 6 次独立练习。
""")
code('''
checklist = coach.memory.checklist(context)
rows = ["| 下次优先练习 | 最近会话均分 | 累计会话 | 练习任务 |", "|---|---:|---:|---|"]
for item in checklist:
    rows.append(f"| {md_text(item['skill'])} | {item['score']:.1f} | {item['sessions']} | {md_text(item['practice_task'])} |")
display(Markdown("\\n".join(rows)))
if MODE == "demo" and coach.session.turns:
    # 使用同一份记忆重新规划，展示闭环；不自动进行下一场问答。
    next_coach = InterviewCoach.start(context, backend, runtime_dir, CONFIG)
    display(Markdown("**下一场提纲顺序：** " + " → ".join(md_text(t.skill) for t in next_coach.session.plan.topics)))
''')
md("""
## 6 · Markdown 复盘与雷达图

报告包含所有已答轮次的评分证据、重答示范、薄弱点和 7 天改进建议。
`report.md`、`radar.png`、`session.json` 必须放在同一目录。下面的总分只平均已答轮次，
未答题不会被记成零分。真实交互若选择 `/pause`，不会在这里自动结束会话。
""")
code('''
if MODE == "demo":
    report_path = coach.finish()
if report_path:
    display(Markdown(f"**已导出：** `{report_path.relative_to(ROOT).as_posix()}`"))
    display(Image(filename=str(report_path.parent / "radar.png"), width=680))
    report_text = report_path.read_text(encoding="utf-8")
    # 报告全文含相对路径图片；这里单独展示薄弱点与改进计划。
    start = report_text.index("## 下次必考清单")
    end = report_text.index("## 逐轮点评与如果重答")
    display(Markdown(report_text[start:end]))
elif MODE == "live":
    print("会话已暂停。可使用 README 中的 --restore 命令继续。")
''')
md("""
## 7 · 演示验收

这一单元验证本次实跑的轮次与引用。更完整的边界检查在 `tests/test_coach.py`。
默认演示应完成 2 个主题、10 次回答：Python 初问 + 3 次追问，RAG 初问 + 5 次追问。
""")
code('''
if MODE == "demo":
    grouped = {}
    for turn in coach.session.turns:
        grouped.setdefault(turn.topic_index, []).append(turn.followup_index)
        turn.reflection.validate_evidence(turn.answer)
    assert len(grouped) == CONFIG.topic_count
    assert all(indices == list(range(len(indices))) and 4 <= len(indices) <= 6 for indices in grouped.values())
    if CONFIG == Config():
        assert [len(grouped[i]) for i in range(2)] == [4, 6]
    assert coach.session.closed and report_path.is_file()
    print(f"PASS · {len(grouped)} 个主题 / {len(coach.session.turns)} 轮回答 / 3～5 次追问 / 引用校验 / 报告导出")
''')
md("""
## 8 · 切换真实模型与恢复会话

1. 复制 `.env.example` 为 `.env` 并配置自己的 Key、模型和 API 根地址。
2. 将上面的 `PROFILE_ID`、`TARGET_ROLE`、`RESUME_PATH`、`JD_PATH` 换成自己的资料。
3. 设置 `MODE="live"`、`RUN_INTERACTIVE=True`，重新运行相关单元。
4. CLI 中使用 `--restore runtime/live/sessions/<会话ID>.json --live --interactive` 恢复。

默认示例接入 DeepSeek Chat Completions。每次模型请求最多尝试两次，
分别用于一次临时错误重试或一次 JSON/证据修正；无效输出不会作为答案提交。
默认 2 个主题的完整面试需要 15～23 次正常请求（规划 1 次、每主题 3～5 次追问、8～12 次点评），
发生重试时请求数可能翻倍。开始前自行确认服务商用量。

实现依据：[DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)、
[JSON Output](https://api-docs.deepseek.com/guides/json_mode/)、
[NBClient 执行 Notebook](https://nbclient.readthedocs.io/en/latest/client.html)。
""")

notebook = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3 (InterviewCoach)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "main.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Built {len(cells)} cells")
