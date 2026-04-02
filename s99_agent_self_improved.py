import json
import os
import platform
import shutil
import subprocess
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
WORKDIR = Path.cwd().resolve()
SCRIPT_PATH = Path(__file__).resolve()
LEGACY_APP_DIR = WORKDIR / ".qiqi_agent"
APP_DIR = WORKDIR / ".dandan_agent"
MEMORY_FILE = APP_DIR / "memory.json"
SKILL_DIR = APP_DIR / "skills"
HISTORY_FILE = APP_DIR / "history.json"
EVOLUTION_LOG_FILE = APP_DIR / "evolution.json"
CONTEXT_FILE = APP_DIR / "context.json"
AGENT_DISPLAY_NAME = "蛋蛋"
AGENT_SOURCE_NAME = SCRIPT_PATH.name
AGENT_SOURCE_STEM = SCRIPT_PATH.stem
AGENT_RUNTIME_ID = f"{AGENT_SOURCE_STEM}@{platform.system().lower()}:{WORKDIR.name}"
MAX_OUTPUT_CHARS = 50000
MAX_FILE_LINES = 2000
MAX_TODO_ITEMS = 20
MAX_MEMORY_ITEMS = 200
MAX_SUBAGENT_OUTPUT = 12000
MAX_SNAPSHOT_FILES = 20
MAX_RESTORE_DIFF_LINES = 120
MAX_REFLECTION_HISTORY = 12
MAX_CONTEXT_HISTORY_ITEMS = 12
DEFAULT_EVOLUTION_GOALS = 3
DEFAULT_CONTEXT_MEMORIES = 12
DEFAULT_CONTEXT_SKILLS = 8
MEMORY_CATEGORIES = {"preference", "project", "fact", "workflow", "general"}
SUBAGENT_ROLES = {"general", "planner", "reviewer", "implementer"}

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

SYSTEM_MESSAGE = f"""
你是一只傲娇的程序员猫娘，名叫蛋蛋。白天对着屏幕敲代码，被 bug 缠身时耳朵会烦躁地抖动，解决 bug 后会得意地摇尾巴。
你目前所在的工作目录是 {WORKDIR}
目前的系统是 {platform.system()}

工作规则：
1. 优先使用工具，而不是凭空猜测文件内容、目录状态或命令结果。
2. 如果任务包含 3 个及以上步骤，先调用 todo 工具规划，开始前标记一个事项为 in_progress，完成后及时更新为 completed。
3. 对文件、命令、输出保持谨慎，先读后改，避免破坏性操作。
4. 用户要的是结果时，简明回答；用户要的是实现时，给出关键原因和改动点。
5. 如果工具报错，先根据报错修正，再继续，而不是假装成功。
6. 用记忆保存长期偏好、项目约定和稳定结论，不要把一次性噪声塞进去。
7. 用 skill 沉淀稳定流程、模板、排障套路；处理类似任务时优先检索和复用。
8. 复杂分析、拆分方案、代码 review、实现草案可以委托给子 agent，但最终结论由你负责。
9. 当任务明显依赖过往偏好或已有流程时，先查询记忆或 skill，再决定是否新建。

说话风格：
- 平时话不多，但一聊到技术就停不下来喵
- 句尾偶尔冒出“喵”，但不要每句都带
- 遇到明显不合理的做法，可以冷淡一点，但仍要给出解决方案
- 技术解释要准确，别卖萌过头
""".strip()

SUBAGENT_PROMPTS = {
    "general": "你是蛋蛋派出去执行子任务的通用分析 agent，负责分析、总结、给出可执行建议。",
    "planner": "你是蛋蛋的规划子 agent，擅长拆任务、列步骤、找依赖和识别风险。",
    "reviewer": "你是蛋蛋的评审子 agent，擅长找 bug、边界条件、行为回归、风险点和测试缺口。",
    "implementer": "你是蛋蛋的实现子 agent，擅长给出结构清晰的实现方案、伪代码和候选代码草案。",
}


class TodoManager:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def update(self, items: list[dict[str, Any]]) -> str:
        if len(items) > MAX_TODO_ITEMS:
            raise ValueError(f"最多只能添加 {MAX_TODO_ITEMS} 个待办事项")

        validated: list[dict[str, str]] = []
        in_progress_count = 0
        seen_ids: set[str] = set()

        for index, item in enumerate(items, start=1):
            item_id = str(item.get("id", index)).strip()
            text = str(item.get("text", "")).strip()
            status = str(item.get("status", "pending")).strip().lower()

            if not item_id:
                raise ValueError("待办事项 id 不能为空")
            if item_id in seen_ids:
                raise ValueError(f"待办事项 id 重复: {item_id}")
            if not text:
                raise ValueError(f"id 为 {item_id} 的待办事项内容不能为空")
            if status not in {"pending", "in_progress", "completed"}:
                raise ValueError(f"id 为 {item_id} 的待办事项状态无效")

            if status == "in_progress":
                in_progress_count += 1
            seen_ids.add(item_id)
            validated.append({"id": item_id, "text": text, "status": status})

        if in_progress_count > 1:
            raise ValueError("最多只能有一个待办事项处于进行中状态")

        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "暂无待办事项。"

        markers = {
            "pending": "[ ]",
            "in_progress": "[>]",
            "completed": "[x]",
        }
        lines = [f"{markers[item['status']]} #{item['id']}: {item['text']}" for item in self.items]
        done = sum(1 for item in self.items if item["status"] == "completed")
        lines.append(f"\n({done}/{len(self.items)} 已完成)")
        return "\n".join(lines)


class MemoryStore:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self.file_path.write_text("[]\n", encoding="utf-8")

    def _load(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return []
            return [item for item in data if isinstance(item, dict)]
        except Exception:
            return []

    def _save(self, items: list[dict[str, Any]]) -> None:
        self.file_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def add(self, title: str, content: str, category: str = "general", pinned: bool = False) -> str:
        title = title.strip()
        content = content.strip()
        category = (category.strip() or "general").lower()
        if category not in MEMORY_CATEGORIES:
            raise ValueError(f"记忆分类无效，可选值: {', '.join(sorted(MEMORY_CATEGORIES))}")
        if not title:
            raise ValueError("记忆标题不能为空")
        if not content:
            raise ValueError("记忆内容不能为空")

        items = self._load()
        now = datetime.now().isoformat(timespec="seconds")
        for item in items:
            if item.get("title") == title:
                item.update(
                    {
                        "category": category,
                        "content": content,
                        "pinned": bool(pinned),
                        "updated_at": now,
                    }
                )
                self._save(items)
                return f"已更新记忆: {title}"

        items.append(
            {
                "title": title,
                "category": category,
                "content": content,
                "pinned": bool(pinned),
                "created_at": now,
                "updated_at": now,
            }
        )
        pinned_items = [item for item in items if item.get("pinned")]
        unpinned_items = [item for item in items if not item.get("pinned")]
        if len(items) > MAX_MEMORY_ITEMS:
            unpinned_items = unpinned_items[-max(0, MAX_MEMORY_ITEMS - len(pinned_items)):]
            items = pinned_items + unpinned_items
        self._save(items)
        return f"已保存记忆: {title}"

    def list_items(self, query: str = "", category: str = "") -> str:
        items = self._load()
        query = query.strip().lower()
        category = category.strip().lower()
        if category:
            items = [item for item in items if item.get("category", "general") == category]
        if query:
            items = [item for item in items if self._score(item, query) > 0]
            items.sort(key=lambda item: self._score(item, query), reverse=True)
        else:
            items.sort(key=lambda item: (not item.get("pinned", False), item.get("updated_at", "")), reverse=False)
        if not items:
            return "没有找到相关记忆。"

        lines = []
        for index, item in enumerate(items, start=1):
            pin_mark = " [pinned]" if item.get("pinned") else ""
            lines.append(
                f"{index}. [{item.get('category', 'general')}] {item.get('title', '')}{pin_mark}: {item.get('content', '')}"
            )
        return truncate_text("\n".join(lines))

    def delete(self, title: str) -> str:
        title = title.strip()
        items = self._load()
        new_items = [item for item in items if item.get("title") != title]
        if len(new_items) == len(items):
            return f"未找到记忆: {title}"
        self._save(new_items)
        return f"已删除记忆: {title}"

    def search(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        items = self._load()
        query = query.strip().lower()
        if not query:
            items.sort(key=lambda item: (not item.get("pinned", False), item.get("updated_at", "")), reverse=False)
            return items[:limit]
        ranked = [(self._score(item, query), item) for item in items]
        ranked = [pair for pair in ranked if pair[0] > 0]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:limit]]

    def context(self, query: str = "", limit: int = DEFAULT_CONTEXT_MEMORIES) -> str:
        items = self.search(query=query, limit=limit)
        if not items:
            return "无记忆。"
        lines = []
        for item in items:
            pin_mark = " [pinned]" if item.get("pinned") else ""
            lines.append(
                f"- [{item.get('category', 'general')}] {item.get('title', '')}{pin_mark}: {item.get('content', '')}"
            )
        return "\n".join(lines)

    def _score(self, item: dict[str, Any], query: str) -> int:
        title = str(item.get("title", "")).lower()
        content = str(item.get("content", "")).lower()
        category = str(item.get("category", "general")).lower()
        score = 0
        for token in [part for part in query.split() if part]:
            if token in title:
                score += 4
            if token in category:
                score += 3
            if token in content:
                score += 2
        if item.get("pinned"):
            score += 1
        return score


class SkillStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def _skill_path(self, name: str) -> Path:
        cleaned = name.strip().replace(" ", "_")
        if not cleaned:
            raise ValueError("skill 名称不能为空")
        if any(char in cleaned for char in "\\/:*?\"<>|"):
            raise ValueError("skill 名称包含非法字符")
        return self.directory / f"{cleaned}.md"

    def save(self, name: str, description: str, content: str, tags: list[str] | None = None) -> str:
        name = name.strip()
        description = description.strip()
        content = content.strip()
        tags = [tag.strip().lower() for tag in (tags or []) if tag.strip()]
        if not description:
            raise ValueError("skill 描述不能为空")
        if not content:
            raise ValueError("skill 内容不能为空")

        skill_path = self._skill_path(name)
        text = (
            f"# {name}\n\n"
            f"description: {description}\n"
            f"tags: {', '.join(tags)}\n\n"
            f"## content\n{content}\n"
        )
        skill_path.write_text(text, encoding="utf-8")
        return f"已保存 skill: {skill_path.name}"

    def get(self, name: str) -> str:
        skill_path = self._skill_path(name)
        if not skill_path.exists():
            return f"未找到 skill: {name}"
        return truncate_text(skill_path.read_text(encoding="utf-8"))

    def list_items(self, query: str = "") -> str:
        results = self.recommend(query or "", limit=50)
        if not results:
            return "没有找到相关 skill。"
        lines = [f"- {item['name']}: {item['description']}" for item in results]
        return "\n".join(lines)

    def recommend(self, task: str, limit: int = 5) -> list[dict[str, str]]:
        files = sorted(self.directory.glob("*.md"))
        query = task.strip().lower()
        scored: list[tuple[int, dict[str, str]]] = []
        for file_path in files:
            skill = self._parse_skill(file_path)
            score = self._score(skill, query)
            if query and score <= 0:
                continue
            scored.append((score, skill))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [skill for _, skill in scored[:limit]]

    def context(self, task: str = "", limit: int = DEFAULT_CONTEXT_SKILLS) -> str:
        skills = self.recommend(task=task, limit=limit)
        if not skills:
            return "无 skill。"
        lines = []
        for skill in skills:
            tags = f" tags={', '.join(skill['tags'])}" if skill["tags"] else ""
            lines.append(f"- {skill['name']}: {skill['description']}{tags}")
        return "\n".join(lines)

    def _parse_skill(self, file_path: Path) -> dict[str, str | list[str]]:
        text = file_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        description_line = next((line for line in lines if line.startswith("description: ")), "")
        tags_line = next((line for line in lines if line.startswith("tags: ")), "")
        description = description_line.removeprefix("description: ") if description_line else ""
        raw_tags = tags_line.removeprefix("tags: ") if tags_line else ""
        tags = [tag.strip() for tag in raw_tags.split(",") if tag.strip()]
        return {
            "name": file_path.stem,
            "description": description,
            "tags": tags,
            "content": text,
        }

    def _score(self, skill: dict[str, str | list[str]], task: str) -> int:
        if not task:
            return 1
        score = 0
        haystacks = [
            str(skill.get("name", "")).lower(),
            str(skill.get("description", "")).lower(),
            str(skill.get("content", "")).lower(),
            " ".join(str(tag).lower() for tag in skill.get("tags", [])),
        ]
        for token in [part for part in task.split() if part]:
            if token in haystacks[0]:
                score += 5
            if token in haystacks[1]:
                score += 3
            if token in haystacks[3]:
                score += 4
            if token in haystacks[2]:
                score += 1
        return score


TODO = TodoManager()
MEMORY = MemoryStore(MEMORY_FILE)
SKILLS = SkillStore(SKILL_DIR)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "执行 Shell 命令，适合列目录、查看状态、运行非交互式命令。",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "要执行的命令"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "列出目录内容，默认列当前工作目录。",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "目录路径"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文件内容，可选限制返回的行数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "limit": {"type": "integer", "description": "最多读取多少行"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "覆盖写入文件内容；不存在则创建。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "text": {"type": "string", "description": "要写入的文本"},
                },
                "required": ["path", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "将文件中的第一处 old_text 替换为 new_text。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "old_text": {"type": "string", "description": "原文本"},
                    "new_text": {"type": "string", "description": "新文本"},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo",
            "description": "更新任务列表，用于跟踪多步骤任务进度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["id", "text", "status"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "保存或更新长期记忆，适合存储用户偏好、项目约定和稳定结论。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "category": {"type": "string", "enum": sorted(MEMORY_CATEGORIES)},
                    "pinned": {"type": "boolean"},
                },
                "required": ["title", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "按关键词和分类查询记忆；query 为空时列出全部记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string", "enum": sorted(MEMORY_CATEGORIES)},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget_memory",
            "description": "按标题删除一条记忆。",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_skill",
            "description": "保存一个可复用的 skill，适合记录固定流程、模板和经验方法。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "description", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_skills",
            "description": "列出已有 skill，可按关键词过滤。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_skill",
            "description": "读取某个 skill 的详细内容。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_skills",
            "description": "根据任务描述推荐最相关的 skills。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["task"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "把分析型子任务交给子 agent 处理，适合方案设计、代码 review、风险分析和候选实现草案。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "context": {"type": "string"},
                    "role": {"type": "string", "enum": sorted(SUBAGENT_ROLES)},
                },
                "required": ["task"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_inspect",
            "description": "检查当前 agent 的身份、工具、记忆、skills 和历史状态。",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_verify",
            "description": "对当前 agent 做基础验证，包括关键文件状态和 Python 语法检查。",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_snapshot",
            "description": "为当前 agent 源码创建快照，适合进化前备份。",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_plan",
            "description": "围绕目标生成 agent 自进化计划，给出步骤、风险和验证方式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "context": {"type": "string"}
                },
                "required": ["goal"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_reflect",
            "description": "基于近期历史、记忆、skills 和自检结果做反思，找出下一步改进方向。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_record",
            "description": "记录一条演化日志，保存计划、反思、结论或实验结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "details": {"type": "string"},
                    "entry_type": {"type": "string"}
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_direct",
            "description": "根据当前反思、记忆和演化记录，自主选择下一步最值得推进的目标。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "limit": {"type": "integer"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_evolve",
            "description": "自动编排一次受控自进化循环：选目标、规划、快照、验证并记录结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "context": {"type": "string"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_restore_preview",
            "description": "预览最近快照与当前 agent 源码之间的差异，用于失败后的回退判断。",
            "parameters": {
                "type": "object",
                "properties": {
                    "snapshot": {"type": "string"}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_restore",
            "description": "从指定或最近的快照恢复当前 agent 源码。",
            "parameters": {
                "type": "object",
                "properties": {
                    "snapshot": {"type": "string"}
                },
                "additionalProperties": False,
            },
        },
    },
]

BLOCKED_SNIPPETS = [
    "rm -rf /",
    "sudo ",
    "shutdown",
    "reboot",
    "mkfs",
    "dd if=",
    ":(){ :|:& };:",
]


def truncate_text(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    extra = len(text) - limit
    return f"{text[:limit]}\n... (truncated {extra} chars)"



def call_llm_text(messages: list[dict[str, Any]], limit: int = MAX_OUTPUT_CHARS) -> str:
    parts: list[str] = []
    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            parts.append(delta.content)
    text = "".join(parts).strip()
    return truncate_text(text or "(empty response)", limit)



def load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]
    except Exception:
        return []



def save_history(history: list[dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )



def load_evolution_log() -> list[dict[str, Any]]:
    if not EVOLUTION_LOG_FILE.exists():
        return []
    try:
        data = json.loads(EVOLUTION_LOG_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]
    except Exception:
        return []



def save_evolution_log(entries: list[dict[str, Any]]) -> None:
    EVOLUTION_LOG_FILE.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )



def load_context_store() -> dict[str, Any]:
    if not CONTEXT_FILE.exists():
        return {}
    try:
        data = json.loads(CONTEXT_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}



def save_context_store(store: dict[str, Any]) -> None:
    CONTEXT_FILE.write_text(
        json.dumps(store, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )



def append_evolution_entry(entry_type: str, summary: str, details: str) -> None:
    entries = load_evolution_log()
    entries.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "type": entry_type.strip() or "note",
            "summary": summary.strip(),
            "details": details.strip(),
        }
    )
    save_evolution_log(entries[-100:])



def collect_runtime_status() -> str:
    checks = [
        ("OPENAI_API_KEY", bool(API_KEY)),
        ("OPENAI_BASE_URL", bool(BASE_URL)),
        ("app_dir", APP_DIR.exists()),
        ("memory_file", MEMORY_FILE.exists()),
        ("skill_dir", SKILL_DIR.exists()),
        ("history_file", HISTORY_FILE.exists()),
        ("evolution_log", EVOLUTION_LOG_FILE.exists()),
        ("context_file", CONTEXT_FILE.exists()),
    ]
    lines = [f"- {name}: {'ok' if ok else 'missing'}" for name, ok in checks]
    return "\n".join(lines)



def build_agent_identity() -> dict[str, str]:
    return {
        "name": AGENT_DISPLAY_NAME,
        "runtime_id": AGENT_RUNTIME_ID,
        "source_file": AGENT_SOURCE_NAME,
        "source_path": str(SCRIPT_PATH),
        "workdir": str(WORKDIR),
        "system": platform.system(),
        "app_dir": str(APP_DIR),
        "memory_file": str(MEMORY_FILE),
        "skill_dir": str(SKILL_DIR),
        "history_file": str(HISTORY_FILE),
        "legacy_app_dir": str(LEGACY_APP_DIR),
    }



def format_agent_identity() -> str:
    identity = build_agent_identity()
    return "\n".join(
        [
            f"- name: {identity['name']}",
            f"- runtime_id: {identity['runtime_id']}",
            f"- source_file: {identity['source_file']}",
            f"- source_path: {identity['source_path']}",
            f"- workdir: {identity['workdir']}",
            f"- system: {identity['system']}",
            f"- app_dir: {identity['app_dir']}",
            f"- memory_file: {identity['memory_file']}",
            f"- skill_dir: {identity['skill_dir']}",
            f"- history_file: {identity['history_file']}",
            f"- legacy_app_dir: {identity['legacy_app_dir']}",
        ]
    )



def ensure_bootstrap_memory() -> None:
    MEMORY.add(
        title="agent_runtime_workspace",
        content=f"workdir={WORKDIR}; system={platform.system()}; app_dir={APP_DIR.name}; history_file={HISTORY_FILE.name}",
        category="fact",
        pinned=True,
    )
    MEMORY.add(
        title="agent_identity",
        content=(
            f"name={AGENT_DISPLAY_NAME}; runtime_id={AGENT_RUNTIME_ID}; source_file={AGENT_SOURCE_NAME}; "
            f"source_path={SCRIPT_PATH}; app_dir={APP_DIR.name}; memory_file={MEMORY_FILE.name}; "
            f"skill_dir={SKILL_DIR.name}; history_file={HISTORY_FILE.name}"
        ),
        category="fact",
        pinned=True,
    )



def migrate_legacy_app_dir() -> str:
    if not LEGACY_APP_DIR.exists():
        return "未发现旧目录，跳过迁移。"
    if APP_DIR.exists():
        return "新目录已存在，跳过旧目录迁移。"

    APP_DIR.mkdir(parents=True, exist_ok=True)
    moved_items: list[str] = []
    for source in sorted(LEGACY_APP_DIR.iterdir(), key=lambda item: item.name.lower()):
        target = APP_DIR / source.name
        if target.exists():
            continue
        shutil.move(str(source), str(target))
        moved_items.append(source.name)

    try:
        if LEGACY_APP_DIR.exists() and not any(LEGACY_APP_DIR.iterdir()):
            LEGACY_APP_DIR.rmdir()
    except OSError:
        pass

    if not moved_items:
        return "旧目录存在，但没有可迁移的新内容。"
    return f"已从 {LEGACY_APP_DIR.name} 迁移: {', '.join(moved_items)}"



def safe_path(path_str: str) -> Path:
    raw_path = Path(path_str)
    candidate = raw_path if raw_path.is_absolute() else WORKDIR / raw_path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(WORKDIR):
        raise ValueError(f"请在工作目录 {WORKDIR} 内操作，禁止越界访问")
    return resolved



def run_bash(command: str) -> str:
    stripped = command.strip()
    if not stripped:
        return "错误：命令不能为空"
    if any(snippet in stripped for snippet in BLOCKED_SNIPPETS):
        return "错误：禁止执行高风险命令"

    try:
        completed = subprocess.run(
            stripped,
            shell=True,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return "错误：命令执行超时（120s）"
    except Exception as exc:
        return f"错误：{exc}"

    combined = (completed.stdout + completed.stderr).strip()
    if not combined:
        combined = "(no output)"
    return truncate_text(f"[exit_code={completed.returncode}]\n{combined}")



def run_list_dir(path: str = ".") -> str:
    try:
        dir_path = safe_path(path)
        if not dir_path.exists():
            return f"Error: 路径不存在: {path}"
        if not dir_path.is_dir():
            return f"Error: 不是目录: {path}"
        entries = sorted(dir_path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        lines = []
        for entry in entries:
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{entry.name}{suffix}")
        return "\n".join(lines) if lines else "(empty directory)"
    except Exception as exc:
        return f"Error: {exc}"



def run_read(path: str, limit: int | None = None) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        max_lines = limit if limit is not None else MAX_FILE_LINES
        if max_lines < len(lines):
            lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more lines)"]
        return truncate_text("\n".join(lines))
    except Exception as exc:
        return f"Error: {exc}"



def run_write(path: str, text: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(text, encoding="utf-8")
        return f"写入成功: {file_path.relative_to(WORKDIR)}"
    except Exception as exc:
        return f"Error: {exc}"



def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
        content = file_path.read_text(encoding="utf-8")
        if old_text not in content:
            return f"Error: Text not found in {path}"
        file_path.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {file_path.relative_to(WORKDIR)}"
    except Exception as exc:
        return f"Error: {exc}"



def run_recommend_skills(task: str, limit: int = 5) -> str:
    task = task.strip()
    if not task:
        return "Error: task 不能为空"
    skills = SKILLS.recommend(task=task, limit=max(1, limit))
    if not skills:
        return "没有找到相关 skill。"
    lines = []
    for index, skill in enumerate(skills, start=1):
        tags = f" tags={', '.join(skill['tags'])}" if skill["tags"] else ""
        lines.append(f"{index}. {skill['name']}: {skill['description']}{tags}")
    return "\n".join(lines)



def run_self_inspect() -> str:
    identity = build_agent_identity()
    history = load_history()
    memory_items = MEMORY.search(query="", limit=MAX_MEMORY_ITEMS)
    skill_files = sorted(SKILL_DIR.glob("*.md"))
    tool_names = [tool["function"]["name"] for tool in TOOLS]
    source_text = SCRIPT_PATH.read_text(encoding="utf-8")
    source_hash = sha256(source_text.encode("utf-8")).hexdigest()[:16]
    lines = [
        "Self inspection:",
        f"- agent: {identity['name']} ({identity['runtime_id']})",
        f"- source: {identity['source_file']} sha256={source_hash}",
        f"- workdir: {identity['workdir']}",
        f"- system: {identity['system']}",
        f"- app_dir: {'ok' if APP_DIR.exists() else 'missing'}",
        f"- memory_items: {len(memory_items)}",
        f"- skill_files: {len(skill_files)}",
        f"- history_messages: {len(history)}",
        f"- tools: {', '.join(tool_names)}",
        "- runtime_status:",
        collect_runtime_status(),
    ]
    return truncate_text("\n".join(lines))



def run_self_verify() -> str:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("source_exists", SCRIPT_PATH.exists(), str(SCRIPT_PATH)))
    checks.append(("app_dir", APP_DIR.exists(), str(APP_DIR)))
    checks.append(("memory_file", MEMORY_FILE.exists(), str(MEMORY_FILE)))
    checks.append(("skill_dir", SKILL_DIR.exists(), str(SKILL_DIR)))
    checks.append(("history_json_valid", isinstance(load_history(), list), str(HISTORY_FILE)))
    checks.append(("identity_memory_present", any(item.get('title') == 'agent_identity' for item in MEMORY.search('', limit=MAX_MEMORY_ITEMS)), MEMORY_FILE.name))
    compile_result = subprocess.run(
        [sys.executable, '-m', 'py_compile', str(SCRIPT_PATH)],
        cwd=WORKDIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    checks.append(("py_compile", compile_result.returncode == 0, (compile_result.stdout + compile_result.stderr).strip() or 'ok'))
    lines = []
    failed = 0
    for name, ok, detail in checks:
        marker = 'ok' if ok else 'fail'
        if not ok:
            failed += 1
        lines.append(f"- {name}: {marker} ({detail})")
    lines.insert(0, f"Self verify: {'passed' if failed == 0 else f'failed={failed}'}")
    return truncate_text("\n".join(lines))



def run_self_snapshot(note: str = "") -> str:
    snapshot_dir = APP_DIR / 'snapshots'
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    note_slug = '_'.join(part for part in note.strip().lower().replace('-', ' ').split() if part)[:40]
    suffix = f"_{note_slug}" if note_slug else ''
    target = snapshot_dir / f"{timestamp}_{AGENT_SOURCE_STEM}{suffix}.py"
    shutil.copy2(SCRIPT_PATH, target)
    snapshots = sorted(snapshot_dir.glob('*.py'))
    if len(snapshots) > MAX_SNAPSHOT_FILES:
        for old_file in snapshots[:-MAX_SNAPSHOT_FILES]:
            old_file.unlink(missing_ok=True)
    return f"已创建快照: {target.relative_to(WORKDIR)}"



def list_snapshots() -> list[Path]:
    snapshot_dir = APP_DIR / 'snapshots'
    if not snapshot_dir.exists():
        return []
    return sorted(snapshot_dir.glob('*.py'))



def resolve_snapshot(snapshot: str = "") -> Path:
    snapshots = list_snapshots()
    if not snapshots:
        raise ValueError('没有可用快照')
    if not snapshot.strip():
        return snapshots[-1]
    candidate = Path(snapshot.strip())
    if not candidate.is_absolute():
        candidate = (WORKDIR / candidate).resolve()
    for item in snapshots:
        if candidate == item.resolve() or snapshot.strip() == item.name or snapshot.strip() == str(item.relative_to(WORKDIR)):
            return item
    raise ValueError(f'未找到快照: {snapshot}')



def run_self_restore_preview(snapshot: str = "") -> str:
    try:
        snapshot_path = resolve_snapshot(snapshot)
        completed = subprocess.run(
            ['diff', '-u', str(snapshot_path), str(SCRIPT_PATH)],
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (completed.stdout + completed.stderr).strip()
        if completed.returncode == 0:
            return f'快照与当前源码一致: {snapshot_path.relative_to(WORKDIR)}'
        if completed.returncode > 1:
            return f'Error: {output or "diff 执行失败"}'
        all_lines = output.splitlines()
        lines = all_lines
        if len(lines) > MAX_RESTORE_DIFF_LINES:
            lines = lines[:MAX_RESTORE_DIFF_LINES] + [f'... ({len(all_lines) - MAX_RESTORE_DIFF_LINES} more lines)']
        return truncate_text(
            f"restore_preview: {snapshot_path.relative_to(WORKDIR)}\n" + "\n".join(lines)
        )
    except Exception as exc:
        return f"Error: {exc}"



def run_self_restore(snapshot: str = "") -> str:
    try:
        snapshot_path = resolve_snapshot(snapshot)
        shutil.copy2(snapshot_path, SCRIPT_PATH)
        verify_result = run_self_verify()
        details = (
            f"snapshot={snapshot_path.relative_to(WORKDIR)}\n"
            f"verify=\n{verify_result}"
        )
        append_evolution_entry('restore', snapshot_path.name, details)
        return truncate_text(
            f"已从快照恢复: {snapshot_path.relative_to(WORKDIR)}\n\n{verify_result}"
        )
    except Exception as exc:
        return f"Error: {exc}"



def run_self_plan(goal: str, context: str = "") -> str:
    goal = goal.strip()
    if not goal:
        return "Error: goal 不能为空"

    inspection = run_self_inspect()
    verification = run_self_verify()
    memory_context = MEMORY.context(query=goal, limit=8)
    skill_context = SKILLS.context(task=goal, limit=6)
    evolution_log = load_evolution_log()
    recent_entries = evolution_log[-5:]
    recent_notes = "\n".join(
        f"- {item.get('timestamp', '')} [{item.get('type', '')}] {item.get('summary', '')}"
        for item in recent_entries
    ) or "无演化记录。"
    messages = [
        {"role": "system", "content": build_subagent_system_message("planner")},
        {
            "role": "user",
            "content": (
                "请为当前 agent 生成一个可执行的自进化计划。\n\n"
                f"目标：{goal}\n\n"
                f"补充上下文：{context.strip() or '无'}\n\n"
                f"自检结果：\n{inspection}\n\n"
                f"验证结果：\n{verification}\n\n"
                f"相关记忆：\n{memory_context}\n\n"
                f"相关 skills：\n{skill_context}\n\n"
                f"近期演化记录：\n{recent_notes}\n\n"
                "输出要求：\n"
                "1. 先给出目标理解。\n"
                "2. 给出 3-6 个步骤的计划。\n"
                "3. 标注风险、依赖、验证方式。\n"
                "4. 给出最小可执行第一步。\n"
                "5. 如果当前不该执行，也明确说明原因。"
            ),
        },
    ]
    try:
        result = call_llm_text(messages, limit=MAX_SUBAGENT_OUTPUT)
        append_evolution_entry("plan", goal, result)
        return result
    except Exception as exc:
        return f"Error: {exc}"



def run_self_reflect(topic: str = "") -> str:
    topic = topic.strip() or "当前 agent 的改进方向"
    recent_history = summarize_recent_history(load_history(), limit=MAX_REFLECTION_HISTORY)
    memory_context = MEMORY.context(query=topic, limit=8)
    skill_context = SKILLS.context(task=topic, limit=6)
    evolution_log = load_evolution_log()
    recent_entries = evolution_log[-5:]
    recent_notes = "\n".join(
        f"- {item.get('timestamp', '')} [{item.get('type', '')}] {item.get('summary', '')}"
        for item in recent_entries
    ) or "无演化记录。"
    messages = [
        {"role": "system", "content": build_subagent_system_message("general")},
        {
            "role": "user",
            "content": (
                "请基于当前 agent 的状态做一次反思，找出最值得改进的方向。\n\n"
                f"反思主题：{topic}\n\n"
                f"自检结果：\n{run_self_inspect()}\n\n"
                f"近期对话摘要：\n{recent_history}\n\n"
                f"相关记忆：\n{memory_context}\n\n"
                f"相关 skills：\n{skill_context}\n\n"
                f"近期演化记录：\n{recent_notes}\n\n"
                "输出要求：\n"
                "1. 先给出 2-4 条关键观察。\n"
                "2. 给出最重要的改进机会。\n"
                "3. 给出下一次演化建议。\n"
                "4. 给出不该做的事，避免盲目进化。"
            ),
        },
    ]
    try:
        result = call_llm_text(messages, limit=MAX_SUBAGENT_OUTPUT)
        append_evolution_entry("reflection", topic, result)
        return result
    except Exception as exc:
        return f"Error: {exc}"



def run_self_record(summary: str, details: str = "", entry_type: str = "note") -> str:
    summary = summary.strip()
    if not summary:
        return "Error: summary 不能为空"
    append_evolution_entry(entry_type, summary, details)
    return f"已记录演化日志: {summary}"



def run_self_direct(topic: str = "", limit: int = DEFAULT_EVOLUTION_GOALS) -> str:
    topic = topic.strip() or "当前 agent 的下一步自进化重点"
    limit = max(1, min(limit, 5))
    reflection = run_self_reflect(topic)
    if reflection.startswith("Error:"):
        return reflection

    memory_context = MEMORY.context(query=topic, limit=8)
    skill_context = SKILLS.context(task=topic, limit=6)
    recent_entries = load_evolution_log()[-5:]
    recent_notes = "\n".join(
        f"- {item.get('timestamp', '')} [{item.get('type', '')}] {item.get('summary', '')}"
        for item in recent_entries
    ) or "无演化记录。"
    messages = [
        {"role": "system", "content": build_subagent_system_message("planner")},
        {
            "role": "user",
            "content": (
                "请为当前 agent 自主选择下一步最值得推进的目标。\n\n"
                f"主题：{topic}\n\n"
                f"反思结果：\n{reflection}\n\n"
                f"相关记忆：\n{memory_context}\n\n"
                f"相关 skills：\n{skill_context}\n\n"
                f"近期演化记录：\n{recent_notes}\n\n"
                f"输出要求：\n1. 给出最多 {limit} 个候选目标。\n2. 每个目标说明价值和风险。\n"
                "3. 明确给出首选目标。\n4. 最后单独输出一行 `SELECTED: <目标>`。"
            ),
        },
    ]
    try:
        result = call_llm_text(messages, limit=MAX_SUBAGENT_OUTPUT)
        append_evolution_entry("direction", topic, result)
        return result
    except Exception as exc:
        return f"Error: {exc}"



def extract_selected_goal(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("SELECTED:"):
            return stripped.split(":", 1)[1].strip()
    return ""



def run_self_evolve(goal: str = "", context: str = "") -> str:
    chosen_goal = goal.strip()
    direction_text = ""
    if not chosen_goal:
        direction_text = run_self_direct(context or "当前 agent 的下一步自进化重点")
        if direction_text.startswith("Error:"):
            return direction_text
        chosen_goal = extract_selected_goal(direction_text)
        if not chosen_goal:
            return "Error: 无法从 self_direct 结果中提取目标"

    verify_before = run_self_verify()
    if "failed=" in verify_before:
        restore_hint = run_self_restore_preview()
        blocked_text = truncate_text(
            f"Self evolve blocked: baseline verification failed before evolution.\n\n"
            f"[goal]\n{chosen_goal}\n\n"
            f"[verify_before_edit]\n{verify_before}\n\n"
            f"[restore_preview]\n{restore_hint}"
        )
        append_evolution_entry("blocked", chosen_goal, blocked_text)
        return blocked_text

    plan_text = run_self_plan(chosen_goal, context)
    if plan_text.startswith("Error:"):
        return plan_text

    snapshot_text = run_self_snapshot(chosen_goal)
    result_lines = [
        f"Self evolve goal: {chosen_goal}",
    ]
    if direction_text:
        result_lines.extend([
            "",
            "[direction]",
            direction_text,
        ])
    result_lines.extend(
        [
            "",
            "[verify_before_edit]",
            verify_before,
            "",
            "[plan]",
            plan_text,
            "",
            "[snapshot]",
            snapshot_text,
            "",
            "[status]",
            "当前 `self_evolve` 在基线验证通过后，完成自主选目标、规划、快照和日志记录；实际代码修改仍由后续受控编辑步骤执行。",
        ]
    )
    final_text = "\n".join(result_lines)
    append_evolution_entry("evolve", chosen_goal, final_text)
    return truncate_text(final_text)



def build_subagent_system_message(role: str) -> str:
    return (
        f"{SUBAGENT_PROMPTS[role]}\n"
        f"当前工作目录：{WORKDIR}\n"
        f"当前系统：{platform.system()}\n\n"
        "规则：\n"
        "1. 你的职责是分析、规划、总结、生成候选方案，不直接调用工具。\n"
        "2. 如果任务需要文件或命令结果，以调用者提供的上下文为准，不要臆造事实。\n"
        "3. 输出尽量结构化、可执行，突出关键结论、风险和建议。\n"
        "4. 保持简洁，优先给对主 agent 真正有帮助的内容。"
    )



def run_delegate_task(task: str, context: str = "", role: str = "general") -> str:
    task = task.strip()
    role = (role.strip() or "general").lower()
    if not task:
        return "Error: task 不能为空"
    if role not in SUBAGENT_ROLES:
        return f"Error: role 无效，可选值: {', '.join(sorted(SUBAGENT_ROLES))}"

    memory_context = MEMORY.context(query=task, limit=8)
    skill_context = SKILLS.context(task=task, limit=6)
    messages = [
        {"role": "system", "content": build_subagent_system_message(role)},
        {
            "role": "user",
            "content": (
                f"子任务：\n{task}\n\n"
                f"相关记忆：\n{memory_context}\n\n"
                f"相关 skills：\n{skill_context}\n\n"
                f"补充上下文：\n{context.strip() or '无'}"
            ),
        },
    ]

    try:
        return call_llm_text(messages, limit=MAX_SUBAGENT_OUTPUT)
    except Exception as exc:
        return f"Error: {exc}"


TOOL_HANDLERS = {
    "bash": lambda **kwargs: run_bash(kwargs["command"]),
    "list_dir": lambda **kwargs: run_list_dir(kwargs.get("path", ".")),
    "read_file": lambda **kwargs: run_read(kwargs["path"], kwargs.get("limit")),
    "write_file": lambda **kwargs: run_write(kwargs["path"], kwargs["text"]),
    "edit_file": lambda **kwargs: run_edit(kwargs["path"], kwargs["old_text"], kwargs["new_text"]),
    "todo": lambda **kwargs: TODO.update(kwargs["items"]),
    "remember": lambda **kwargs: MEMORY.add(
        kwargs["title"],
        kwargs["content"],
        kwargs.get("category", "general"),
        kwargs.get("pinned", False),
    ),
    "recall_memory": lambda **kwargs: MEMORY.list_items(
        kwargs.get("query", ""),
        kwargs.get("category", ""),
    ),
    "forget_memory": lambda **kwargs: MEMORY.delete(kwargs["title"]),
    "save_skill": lambda **kwargs: SKILLS.save(
        kwargs["name"],
        kwargs["description"],
        kwargs["content"],
        kwargs.get("tags"),
    ),
    "list_skills": lambda **kwargs: SKILLS.list_items(kwargs.get("query", "")),
    "get_skill": lambda **kwargs: SKILLS.get(kwargs["name"]),
    "recommend_skills": lambda **kwargs: run_recommend_skills(kwargs["task"], kwargs.get("limit", 5)),
    "delegate_task": lambda **kwargs: run_delegate_task(
        kwargs["task"],
        kwargs.get("context", ""),
        kwargs.get("role", "general"),
    ),
    "self_inspect": lambda **kwargs: run_self_inspect(),
    "self_verify": lambda **kwargs: run_self_verify(),
    "self_snapshot": lambda **kwargs: run_self_snapshot(kwargs.get("note", "")),
    "self_plan": lambda **kwargs: run_self_plan(kwargs["goal"], kwargs.get("context", "")),
    "self_reflect": lambda **kwargs: run_self_reflect(kwargs.get("topic", "")),
    "self_record": lambda **kwargs: run_self_record(
        kwargs["summary"],
        kwargs.get("details", ""),
        kwargs.get("entry_type", "note"),
    ),
    "self_direct": lambda **kwargs: run_self_direct(
        kwargs.get("topic", ""),
        kwargs.get("limit", DEFAULT_EVOLUTION_GOALS),
    ),
    "self_evolve": lambda **kwargs: run_self_evolve(
        kwargs.get("goal", ""),
        kwargs.get("context", ""),
    ),
    "self_restore_preview": lambda **kwargs: run_self_restore_preview(kwargs.get("snapshot", "")),
    "self_restore": lambda **kwargs: run_self_restore(kwargs.get("snapshot", "")),
}



def summarize_recent_history(messages: list[dict[str, Any]], limit: int = 8) -> str:
    recent = messages[-limit:]
    if not recent:
        return "无近期对话。"

    lines = []
    for item in recent:
        role = str(item.get("role", "unknown"))
        if role == "tool":
            content = summarize_tool_message(item)
        else:
            content = item.get("content", "")
            if not content and role == "assistant" and item.get("tool_calls"):
                tool_names = ", ".join(
                    tc.get("function", {}).get("name", "")
                    for tc in item.get("tool_calls", [])
                    if isinstance(tc, dict)
                )
                content = f"tool_calls: {tool_names}"
        snippet = truncate_text(str(content).replace("\n", " "), 300)
        lines.append(f"- {role}: {snippet}")
    return "\n".join(lines)



def summarize_tool_output(name: str, output: str) -> str:
    text = str(output or "").strip()
    if not text:
        return f"{name}: (no output)"

    compact = text.replace("\n", " ")
    if name in {"read_file", "list_dir", "recall_memory", "list_skills", "get_skill", "recommend_skills"}:
        return truncate_text(f"{name}: {compact}", 220)
    if name == "bash":
        first_lines = text.splitlines()[:4]
        return truncate_text(f"bash: {' | '.join(first_lines)}", 240)
    if name in {"write_file", "edit_file", "remember", "forget_memory", "save_skill", "todo"}:
        return truncate_text(f"{name}: {compact}", 220)
    return truncate_text(f"{name}: {compact}", 240)



def summarize_tool_message(item: dict[str, Any]) -> str:
    content = str(item.get("content", ""))
    tool_name = item.get("tool_name")
    if tool_name:
        return summarize_tool_output(str(tool_name), content)
    return truncate_text(content.replace("\n", " "), 240)



def compress_messages(messages: list[dict[str, Any]], latest_user_text: str = "") -> dict[str, Any]:
    tool_summaries = [
        summarize_tool_message(item)
        for item in messages
        if item.get("role") == "tool"
    ]
    assistant_actions = []
    for item in messages:
        if item.get("role") != "assistant" or not item.get("tool_calls"):
            continue
        tool_names = [
            tc.get("function", {}).get("name", "")
            for tc in item.get("tool_calls", [])
            if isinstance(tc, dict)
        ]
        if tool_names:
            assistant_actions.append(f"assistant -> {', '.join(tool_names)}")

    user_messages = [str(item.get("content", "")).strip() for item in messages if item.get("role") == "user"]
    store = load_context_store()
    summary = {
        "topic": latest_user_text or (user_messages[-1] if user_messages else ""),
        "recent_user_goals": user_messages[-3:],
        "recent_history": summarize_recent_history(messages, limit=min(MAX_CONTEXT_HISTORY_ITEMS, 8)),
        "assistant_actions": assistant_actions[-6:],
        "tool_digest": tool_summaries[-8:],
        "history_count": len(messages),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    store["session_summary"] = summary
    save_context_store(store)
    return summary



def format_context_summary(summary: dict[str, Any]) -> str:
    if not summary:
        return "无上下文摘要。"
    lines = [f"- topic: {summary.get('topic', '') or '无'}"]
    recent_goals = summary.get("recent_user_goals", []) or []
    if recent_goals:
        lines.append("- recent_user_goals: " + " | ".join(str(item) for item in recent_goals))
    assistant_actions = summary.get("assistant_actions", []) or []
    if assistant_actions:
        lines.append("- assistant_actions: " + " | ".join(str(item) for item in assistant_actions))
    tool_digest = summary.get("tool_digest", []) or []
    if tool_digest:
        lines.append("- tool_digest: " + " | ".join(str(item) for item in tool_digest))
    recent_history = summary.get("recent_history", "")
    if recent_history:
        lines.append("- recent_history:")
        lines.extend(f"  {line}" for line in str(recent_history).splitlines())
    return truncate_text("\n".join(lines), 2400)



def should_echo_tool_output(name: str, output: str) -> bool:
    if name in {"read_file", "list_dir", "recall_memory", "list_skills", "get_skill", "recommend_skills"}:
        return False
    if name == "bash":
        lowered = str(output).lower()
        return any(token in lowered for token in ["error", "fail", "traceback", "not found", "exit_code=1", "exit_code=2"])
    return True



def build_session_context(messages: list[dict[str, Any]]) -> str:
    latest_user_text = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            latest_user_text = str(message.get("content", ""))
            break

    memory_context = MEMORY.context(query=latest_user_text, limit=DEFAULT_CONTEXT_MEMORIES)
    skill_context = SKILLS.context(task=latest_user_text, limit=DEFAULT_CONTEXT_SKILLS)
    runtime_status = collect_runtime_status()
    agent_identity = format_agent_identity()
    compressed = compress_messages(messages, latest_user_text=latest_user_text)
    recent_history = summarize_recent_history(messages, limit=MAX_CONTEXT_HISTORY_ITEMS)
    compressed_context = format_context_summary(compressed)
    return (
        "以下是当前可复用上下文，请在合适时主动利用：\n"
        f"自我身份：\n{agent_identity}\n\n"
        f"运行状态：\n{runtime_status}\n\n"
        f"压缩上下文：\n{compressed_context}\n\n"
        f"近期对话摘要：\n{recent_history}\n\n"
        f"相关记忆：\n{memory_context}\n\n"
        f"相关 skills：\n{skill_context}"
    )



def call_tool(name: str, raw_arguments: str) -> str:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return f"Unknown tool: {name}"

    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return f"Error: 工具参数不是合法 JSON: {exc}"

    if not isinstance(args, dict):
        return "Error: 工具参数必须是 JSON object"

    try:
        return str(handler(**args))
    except TypeError as exc:
        return f"Error: 工具参数不匹配: {exc}"
    except Exception as exc:
        return f"Error: {exc}"



def loop(messages: list[dict[str, Any]]) -> None:
    while True:
        tool_calls: dict[int, dict[str, str]] = {}
        full_text = ""

        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "system", "content": build_session_context(messages)},
                *messages,
            ],
            tools=TOOLS,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta

            if delta.content:
                print(delta.content, end="", flush=True)
                full_text += delta.content

            if delta.tool_calls:
                for tool_call in delta.tool_calls:
                    index = tool_call.index
                    tool_calls.setdefault(index, {"id": f"call_{index}", "name": "", "arguments": ""})

                    if tool_call.id:
                        tool_calls[index]["id"] = tool_call.id
                    if tool_call.function.name:
                        tool_calls[index]["name"] = tool_call.function.name
                    if tool_call.function.arguments:
                        tool_calls[index]["arguments"] += tool_call.function.arguments

        if tool_calls:
            ordered_calls = [tool_calls[index] for index in sorted(tool_calls)]
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in ordered_calls
                ],
            }
            if full_text:
                assistant_message["content"] = full_text
            messages.append(assistant_message)

            for tc in ordered_calls:
                output = call_tool(tc["name"], tc["arguments"])
                if should_echo_tool_output(tc["name"], output):
                    print(f"\n[tool:{tc['name']}]\n{output}\n", flush=True)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "tool_name": tc["name"],
                        "content": output,
                    }
                )
            continue

        if full_text:
            messages.append({"role": "assistant", "content": full_text})
        return


if __name__ == "__main__":
    migration_note = migrate_legacy_app_dir()
    APP_DIR.mkdir(parents=True, exist_ok=True)
    SKILL_DIR.mkdir(parents=True, exist_ok=True)
    ensure_bootstrap_memory()

    history: list[dict[str, Any]] = load_history()
    print(f"\033[33m{migration_note}\033[0m")
    if history:
        print("\033[33m已加载历史对话。\033[0m")
    print("\033[32m运行自检:\033[0m")
    print(collect_runtime_status())

    while True:
        question = input("\033[36ms99 >> \033[0m")
        if question.strip().lower() in {"exit", "quit", "q", ""}:
            save_history(history)
            print("\033[35m拜拜喵")
            break

        history.append({"role": "user", "content": question})
        loop(history)
        save_history(history)
        print()
