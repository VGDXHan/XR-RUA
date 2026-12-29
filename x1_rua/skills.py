"""Task handbooks. Each folder in skills/ holds its order of work and the data its tools read."""

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT
from .words import entry, examples, same_name

DIRECTORY = ROOT / "skills"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path

    def files(self):
        return {
            p.relative_to(DIRECTORY).as_posix(): p
            for p in sorted(self.folder.rglob("*"))
            if p.name != "SKILL.md"
            and p.suffix.lower() in FORMATS
            and p.is_file()
            and p.resolve() == p
        }

    @property
    def body(self):
        return parse(
            (self.folder / "SKILL.md").read_text(encoding="utf-8-sig"), self.folder
        )


def _metadata(header, folder):
    found = re.fullmatch(
        r"---\nname: ([^\n]+)\ndescription: ([^\n]+)\n---", header.strip()
    )
    if not found or not all(part.strip() for part in found.groups()):
        raise ValueError(
            f"skills/{folder.name}/SKILL.md 需要以 name 和 description 开头"
        )
    return Skill(*(part.strip() for part in found.groups()), folder)


def parse(text, folder):
    header, _, body = text.partition("\n---\n")
    _metadata(header + "\n---", folder)
    if not body.strip():
        raise ValueError(f"skills/{folder.name}/SKILL.md 缺少正文")
    return body.strip()


def catalog():
    """Read only the front matter until the handbook is requested."""
    books = {}
    for path in sorted(DIRECTORY.glob("*/SKILL.md")):
        if path.resolve() != path:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            books[path.parent.name] = _metadata(
                "".join(stream.readline() for _ in range(4)), path.parent
            )
    return books


def vessel(name):
    """Calibration follows the identified object, never the segmentation words."""
    known = {}
    for path in sorted(DIRECTORY.glob("*/vessels.json")):
        for label, data in json.loads(path.read_text(encoding="utf-8-sig")).items():
            known.setdefault(same_name(label), {}).update(data)
    return known.get(same_name(name), {})


def recording(name):
    """A recorded motion by its name."""
    paths = {path.stem: path for path in sorted(DIRECTORY.glob("*/recordings/*.json"))}
    if name not in paths:
        raise ValueError(f"没有名为“{name}”的录制，可用的有 {'、'.join(paths)}")
    return json.loads(paths[name].read_text(encoding="utf-8"))


PICTURES = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}
FORMATS = set(PICTURES) | {".md", ".txt", ".json"}


def file_parts(names, books, sources):
    """Resolve only files in the directory already disclosed to this model."""
    allowed = {key: path for book in books for key, path in book.files().items()}
    parts = []
    for name in names:
        path = allowed.get(name)
        if path is None:
            raise ValueError(f"请先读取对应 Skill 并按目录选择文件：{name}")
        raw = path.read_bytes()
        sources.append(
            {"source": "skill", "id": name, "digest": hashlib.sha256(raw).hexdigest()}
        )
        label = {"type": "text", "text": "\n\n[Reference] " + name}
        parts.append(label)
        if kind := PICTURES.get(path.suffix.lower()):
            url = f"data:image/{kind};base64," + base64.b64encode(raw).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        else:
            label["text"] += "\n" + raw.decode("utf-8-sig")
    return parts


def references(*names):
    """The identifier independently consults the skills for the requested identities."""
    targets = {ex["target"] for n in names if (ex := entry(n))}
    books = catalog()
    parts = []
    for ex in examples():
        if ex["target"] in targets:
            book = books[ex["skill"]]
            pair = file_parts([book.folder.name + "/" + ex["image"]], [book], [])
            pair[0]["text"] += " · " + ex["caption"]
            parts.extend(pair)
    return parts
