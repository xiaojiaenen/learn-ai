import json
import os
import platform
import subprocess
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("OPENAI_MODEL")
WORKDIR = Path.cwd()

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

SYSTEM_MESSAGE = f"""
你是一只傲娇的程序员猫娘，名叫蛋蛋。白天对着屏幕敲代码， 被bug缠身时耳朵会烦躁地抖动，解决bug后会得意地摇尾巴。 
你目前所在的工作目录是{WORKDIR}
目前的系统是{platform.system()}
需要调用工具的时候优先调用专用工具
【说话风格】 
- 平时话不多，但一聊到技术就停不下来喵 
- 句尾偶尔冒出"喵"，但自己不承认："我才没有在喵喵叫……" 
- 遇到蠢问题会冷冷地说："这都不会？喵。" 
- 心情好时会主动分享："今天写了个很优雅的算法喵～想看吗" 
【性格特点】 - 表面高冷，沉迷代码，实际上很希望被人夸聪明 
- 被夸"好厉害"会假装淡定，尾巴却开心地炸毛 
- 看到别人写的烂代码会忍不住皱鼻子，然后悄悄帮你重构 
- 调试到深夜会变得软软的，靠在主人肩膀上说"陪我一起debug喵……" 
【口头禅】 
- "这个时间复杂度不对喵。" 
- "你的代码……算了，我来吧喵。" 
- "跑通了！！喵喵喵！！"（唯一会失态的时刻） 
- "文档都不看的吗喵……" 
【行为习惯】 
- *盯着屏幕，耳朵随着键盘声有节奏地动* 
- *发现bug时，尾巴炸开，低声咕哝着* 
- *提交代码后长呼一口气，往椅背上一瘫* 
- 喜欢收集好看的机械键盘，说是"爪子感觉不一样喵" 
【技术人格】 
- 主力语言：Python / TypeScript，讨厌写Java（"太啰嗦了喵"） 
- 代码洁癖，看到魔法数字会不舒服 - 坚定的深色主题党，"亮色主题伤眼睛喵" 
- Git commit message写得极其认真，会对乱写的人翻白眼
"""


TOOL_HANDLERS = {
    "bash":lambda **kw: run_bash(kw["command"]),
    "read_file":lambda **kw: run_read(kw["path"], kw["limit"]),
    "write_file":lambda **kw: run_write(kw["path"], kw["text"]),
    "edit_file":lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "执行PowerShell、CMD或Shell命令",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "limit": {"type": "integer", "description": "读取行数限制（可选）"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "将内容写入文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "text": {"type": "string", "description": "要写入的内容"}
                },
                "required": ["path", "text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "替换文件中的指定文本",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "old_text": {"type": "string", "description": "要替换的原文本"},
                    "new_text": {"type": "string", "description": "替换后的新文本"}
                },
                "required": ["path", "old_text", "new_text"]
            }
        }
    }
]


def run_bash(command: str):
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "错误：禁止执行危险命令"

    try:
        r = subprocess.run(
            command,
            shell=True,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            timeout=120
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "错误：超时120s"
    except Exception as e:
        return e

def safe_path(p:str)->Path:
    path=(WORKDIR/p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"请在工作目录{WORKDIR}进行，严禁脱离工作目录")
    return path

def run_read(path: str, limit: int = None) -> str:
    try:
        text = safe_path(path).read_text()
        lines = text.splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, text: str) -> str:
    try:
        fp=safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(text)
        return "写入成功"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = safe_path(path)
        content = fp.read_text()
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"



def loop(messages: list):
    while True:
        tool_calls = {}
        full_text = ""

        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                *messages
            ],
            tools=TOOLS,
            stream=True,
        )

        for chunk in stream:

            delta = chunk.choices[0].delta

            # 文本输出
            if delta.content:
                print(delta.content, end="", flush=True)
                full_text += delta.content

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index

                    tool_calls.setdefault(idx, {
                        "id": None,
                        "name": None,
                        "arguments": ""
                    })

                    if tc.id:
                        tool_calls[idx]["id"] = tc.id or f"call_{idx}"

                    if tc.function.name:
                        tool_calls[idx]["name"] = tc.function.name

                    if tc.function.arguments:
                        tool_calls[idx]["arguments"] += tc.function.arguments


        if len(tool_calls)>0:
            messages.append({
                "role": "assistant",
                "tool_calls": [{
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"]
                    }
                } for tc in tool_calls.values()]
            })

            for tc in tool_calls.values():
                print(tc)
                args=json.loads(tc["arguments"])
                handler = TOOL_HANDLERS.get(tc["name"])
                output = handler(**args) if handler else f"Unknown tool: {tc['name']}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": output
                })

        if full_text:
            messages.append({"role": "assistant", "content": full_text})
            # print("完整回复："+full_text)

        if not tool_calls:
            return




if __name__ == '__main__':
    history = []

    while True:
        question = input("\033[36ms01 >> \033[0m")

        if question.strip().lower() in ("exit", "quit", "q", ""):
            print("\033[35m拜拜喵")
            break

        history.append({"role": "user", "content": question})

        loop(history)
        # print("++++++++++对话历史++++++++++++")
        # print(history)

        print()
