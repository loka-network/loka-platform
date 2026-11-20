"""Self-testing: the only way a concept's mastery goes up.

Having read about something is not understanding it. After studying, the twin is examined on
the next level it has not reached, in three separate calls so no call grades its own work:

    1. set     from the sources, a question for the next level
    2. answer  from its notes alone
    3. grade   the answer against the sources

    level 1  what it is
    level 2  why / how it works
    level 3  what it has to do with the owner's own work

Pass and it goes up one level -- never more in one sitting. Fail and the part it could not
answer becomes a gap of its own. The owner saying it is wrong outranks any grade: down a level
and the sources it learned from are marked doubtful.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from . import gaps
from .model import BOOL, STR, arr, ask, obj
from .store import Row
from .text import clip, parse_object

LEVEL_ASK = {
    1: "它是什么（一两句话说清楚定义）",
    2: "它为什么这样设计、具体怎么运作",
    3: "它和下面这个人正在做的事有什么关系、能怎么用上",
}

SYSTEM = "你是一个严格的考官和学生。只依据给定材料，不用材料以外的知识。只输出 JSON。"

SET = """自测出题：根据「材料」给「{topic}」出一道题，考查：{ask}。
{who}
材料：
{sources}

输出：{{"question":"…","key_points":["答案必须包含的要点1","要点2"]}}"""

ANSWER = """自测作答：只凭下面的笔记回答问题，笔记里没有的就说"笔记里没有"。
笔记：
{notes}

问题：{question}

输出：{{"answer":"…"}}"""

GRADE = """自测判卷：对照「材料」和「要点」判断这个回答是否正确、是否覆盖了要点。
材料：
{sources}

问题：{question}
要点：{key_points}
回答：{answer}

输出：{{"passed":true,"missing":"没答上的部分，一句话；全对就空字符串"}}"""


def examine(backend: Any, *, topic: str, level: int, notes: str, sources: str,
            who: str = "") -> dict[str, Any] | None:
    """One examination at ``level``. None when there is no model to examine with."""
    if backend is None or level not in LEVEL_ASK:
        return None
    who_line = f"这个人：{clip(who, 300)}" if level == 3 and who else ""
    set_reply = ask(backend, SYSTEM, SET.format(topic=topic, ask=LEVEL_ASK[level],
                                                who=who_line, sources=clip(sources, 3000)),
                    obj({"question": STR, "key_points": arr(STR)}))
    question = parse_object(set_reply[0] if set_reply else None) or {}
    if not question.get("question"):
        return None
    answer_reply = ask(backend, SYSTEM, ANSWER.format(notes=clip(notes, 2000),
                                                      question=question["question"]),
                       obj({"answer": STR}))
    answer = (parse_object(answer_reply[0] if answer_reply else None) or {}).get("answer", "")
    grade_reply = ask(backend, SYSTEM, GRADE.format(
        sources=clip(sources, 3000), question=question["question"],
        key_points="；".join(map(str, question.get("key_points") or [])), answer=answer),
        obj({"passed": BOOL, "missing": STR}))
    grade = parse_object(grade_reply[0] if grade_reply else None) or {}
    return {"level": level, "question": question["question"],
            "key_points": question.get("key_points") or [], "answer": clip(str(answer), 600),
            "passed": bool(grade.get("passed")) and "笔记里没有" not in str(answer),
            "missing": clip(str(grade.get("missing") or ""), 120)}


def study_and_test(mem: Any, twin_id: str, concept: Row, *, notes: str, sources: str,
                   who: str = "", at: datetime | None = None) -> dict[str, Any] | None:
    """Examine the concept on its next level and record the result on the node."""
    at = at or mem.now()
    level = int(concept.get("mastery") or 0) + 1
    if level > 3:
        return None
    result = examine(mem.backend, topic=concept["label"], level=level, notes=notes,
                     sources=sources, who=who)
    if result is None:
        return None
    concept = mem.store.get_node(concept["node_id"]) or concept
    quizzes = list((concept.get("attrs") or {}).get("quizzes") or [])
    quizzes.append({**result, "at": at.isoformat()})
    concept["attrs"]["quizzes"] = quizzes[-12:]
    if result["passed"]:
        concept["mastery"] = level
        concept["q"] = max(float(concept.get("q") or 0.5), 0.5 + 0.15 * level)
    elif result["missing"]:
        gaps.open_gap(mem.store, twin_id, clip(f"{concept['label']}：{result['missing']}", 40),
                      reason="failed_quiz", ontology_version=mem.schema.version, at=at,
                      about=concept)
    concept["updated_at"] = at
    mem.store.put_node(concept)
    return result


def owner_corrects(mem: Any, concept: Row, at: datetime | None = None) -> Row:
    """The owner says it has this wrong: down a level, and its sources are suspect."""
    at = at or mem.now()
    concept["mastery"] = max(0, int(concept.get("mastery") or 0) - 1)
    concept["q"] = min(float(concept.get("q") or 0.5), 0.4)
    concept["attrs"]["corrected_at"] = at.isoformat()
    for edge in mem.store.list_edges(concept["twin_id"]):
        if edge["src"] == concept["node_id"] and edge["rel"] == "learned_from":
            source = mem.store.get_node(edge["dst"])
            if source is not None:
                source["attrs"]["doubtful"] = True
                source["q"] = min(float(source.get("q") or 0.5), 0.3)
                mem.store.put_node(source)
    mem.store.put_node(concept)
    return concept
