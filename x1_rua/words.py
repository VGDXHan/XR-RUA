"""What an object's name means. Station queries are independent of reference material."""

import json

from .config import ROOT


def examples():
    """Every named entry of the task files."""
    for path in sorted((ROOT / "skills").glob("*/references.json")):
        for item in json.loads(path.read_text(encoding="utf-8-sig")):
            yield dict(item, skill=path.parent.name)


def entry(name):
    """What the task files say about a name, or None."""
    key = name.strip().casefold()
    return next((e for e in examples() if key in (n.casefold() for n in e["names"])), None)


def same_name(name):
    """One spelling for all names of an object. Names no task knows stay as they are."""
    known = entry(name)
    return known["names"][0] if known else name.strip().casefold()


def english(name):
    """Legacy fixed-target diagnostics only. Station searches always supply their own query."""
    data = json.loads((ROOT / "prompts/legacy/targets.json").read_text())
    for item in data:
        if name.strip().casefold() in (n.casefold() for n in item["names"]):
            return item["prompt"]
    return name if name.isascii() else None


def sam_prompt(name, prompt=None):
    """New station targets require the caller's visual description."""
    query = prompt
    if not isinstance(query, str) or not query.strip() or not query.isascii():
        raise ValueError(f"请在 find 的 prompt 参数中用英文描述“{name}”的外观")
    return query.strip()
