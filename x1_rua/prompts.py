"""One snapshot of the model instructions and tool descriptions per decision."""

import hashlib
import json
from copy import deepcopy

from rua_harness.tools import TOOLS

from . import skills
from .config import CAMS, DEFAULT_INSTRUCTION, HISTORY_COMPRESSION, ROOT
from .tasks.catalog import COCKTAIL

DIRECTORY = ROOT / "prompts"
STATION_TOOLS = "common/03_station.md"
# The ROS 2 station has its own generic tools. Only the station supports on-demand skills.
STATION_FILES = ("common/rap.md", STATION_TOOLS)


def read(name):
    path = DIRECTORY / name
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"无法读取提示词 {path}，{exc}") from exc
    if not text:
        raise ValueError(f"提示词文件为空 {path}")
    return text


def default_instruction():
    return DEFAULT_INSTRUCTION


def skill_directory(catalog):
    lines = [f"{key} | {book.name} | {book.description}" for key, book in catalog.items()]
    return "[Skill 目录]\nid | name | description\n" + "\n".join(lines)


def tool_descriptions(text=None, *, catalog=None):
    # Keep native argument types, required fields and enums under harness control.
    tools = deepcopy(TOOLS)
    skill_name = {"type": "string"}
    if catalog:
        skill_name["enum"] = list(catalog)
    tools.append({"type": "function", "function": {
        "name": "skill",
        "parameters": {"type": "object", "properties": {
            "names": {"type": "array", "items": skill_name, "minItems": 1},
            "files": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        }, "anyOf": [{"required": ["names"]}, {"required": ["files"]}]},
    }})
    finish = next(item["function"] for item in tools if item["function"]["name"] == "finish")
    finish["parameters"]["required"] = ["summary"]
    finish["parameters"]["properties"]["status"]["default"] = "done"
    python = next(item["function"] for item in tools if item["function"]["name"] == "python")
    python["parameters"]["properties"]["views"] = {
        "type": "array", "items": {"type": "string", "enum": list(CAMS)},
        "minItems": 1, "maxItems": len(CAMS), "uniqueItems": True,
    }
    python["parameters"]["properties"] = {
        "monitor": {"anyOf": [{"type": "null"}, {
            "type": "object", "required": ["instruction"], "additionalProperties": False,
            "properties": {"instruction": {"type": "string"}, "views": deepcopy(python["parameters"]["properties"]["views"])},
        }]},
        **python["parameters"]["properties"],
    }
    try:
        descriptions = json.loads(read("tools.json") if text is None else text)
        if not isinstance(descriptions, dict) or set(descriptions) != {
            t["function"]["name"] for t in tools
        }:
            raise ValueError("需要 python、finish 和 skill 工具")
        for item in tools:
            fn = item["function"]
            values = descriptions[fn["name"]]
            if not isinstance(values, dict) or set(values) != {
                "description",
                *fn["parameters"]["properties"],
            }:
                raise ValueError(f"{fn['name']} 的字段名与工具定义不一致")
            for key, target in [("description", fn), *fn["parameters"]["properties"].items()]:
                text = values[key]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{fn['name']}.{key} 缺少说明")
                target["description"] = text
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"prompts/tools.json 工具说明无效，{exc}") from exc
    return tools


class Prompts:
    def __init__(self, live=True, *, simulated=False, spec=COCKTAIL, station=False):
        if not live:
            raise ValueError("仅支持已连接的 X1 实机任务")
        self.files = STATION_FILES
        self.active_skills = ()
        self.reload()

    def reload(self):
        # Read only at a turn boundary.
        self.catalog = skills.catalog()
        self.tools = tool_descriptions(catalog=self.catalog)
        self.frames = read("runtime/x1.txt")
        self.retry = read("runtime/retry.txt")
        self.no_output = read("runtime/no_output.txt")
        parts = [read(name) for name in self.files]
        parts.append(skill_directory(self.catalog))
        self.disclosed = {k: self.catalog[k] for k in self.active_skills if k in self.catalog}
        for key, book in self.disclosed.items():
            text = f"# 已读 Skill · {key}\n\n{book.body}"
            if files := book.files():
                text += "\n可按需读取的文件：\n" + "\n".join(files)
            parts.append(text)
        self.system = "\n\n".join(parts)
        self.compression = read("compression/system.md") if HISTORY_COMPRESSION else None
        content = [self.frames, self.system, self.tools, self.retry, self.no_output, self.compression]
        self.version = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
