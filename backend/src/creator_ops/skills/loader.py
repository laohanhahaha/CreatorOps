"""Framework-independent progressive-disclosure Skills loader (L1 catalog, L2 instructions, L3 refs)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PLATFORM_SKILLS_DIR = Path(__file__).resolve().parents[1] / "platform_skills"
COMMENT_SKILLS_DIR = Path(__file__).resolve().parent

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class SkillDefinition:
    """L1 skill metadata injected into system context for low-overhead discovery."""

    name: str
    description: str
    tags: tuple[str, ...]
    skill_dir: Path
    resources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LoadedSkill:
    """L2 full skill instructions loaded on demand."""

    definition: SkillDefinition
    instructions: str


def _parse_frontmatter(raw: str, fallback_name: str) -> tuple[dict[str, object], str]:
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {"name": fallback_name, "description": "", "tags": []}, raw.strip()
    meta_block, body = match.group(1), match.group(2)
    meta: dict[str, object] = {"name": fallback_name, "description": "", "tags": []}
    for line in meta_block.splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped or stripped.startswith("#"):
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        if key == "tags":
            if val.startswith("[") and val.endswith("]"):
                items = [t.strip().strip("'\"") for t in val[1:-1].split(",") if t.strip()]
            else:
                items = [t.strip().strip("'\"") for t in val.split(",") if t.strip()]
            meta["tags"] = items
        else:
            meta[key] = val.strip("'\"")
    return meta, body.strip()


class SkillRegistry:
    """Discovers and progressively discloses Skills (L1 catalog -> L2 SKILL.md -> L3 references)."""

    def __init__(self, skills: dict[str, tuple[SkillDefinition, str]]) -> None:
        self._skills = skills

    @classmethod
    def discover(cls, skills_dir: Path) -> SkillRegistry:
        found: dict[str, tuple[SkillDefinition, str]] = {}
        if not skills_dir.exists():
            return cls(found)
        for child in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith(("_", ".")):
                continue
            skill_md = child / "SKILL.md"
            if not skill_md.is_file():
                continue
            raw = skill_md.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw, fallback_name=child.name)
            name = str(meta.get("name") or child.name).strip()
            description = str(meta.get("description") or "").strip()
            raw_tags = meta.get("tags")
            tags = tuple(str(t) for t in raw_tags) if isinstance(raw_tags, list) else ()
            ref_files: list[str] = []
            refs_dir = child / "references"
            if refs_dir.is_dir():
                for fp in sorted(refs_dir.rglob("*")):
                    if fp.is_file():
                        ref_files.append(fp.relative_to(child).as_posix())
            defn = SkillDefinition(
                name=name,
                description=description,
                tags=tags,
                skill_dir=child.resolve(),
                resources=tuple(ref_files),
            )
            found[name] = (defn, body)
        return cls(found)

    def list_skills(self) -> list[SkillDefinition]:
        return [defn for defn, _ in self._skills.values()]

    def get(self, name: str) -> SkillDefinition | None:
        entry = self._skills.get(name)
        return entry[0] if entry else None

    def load_skill(self, name: str) -> LoadedSkill:
        entry = self._skills.get(name)
        if entry is None:
            available = ", ".join(sorted(self._skills)) or "none"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}.")
        defn, body = entry
        return LoadedSkill(definition=defn, instructions=body)

    def read_resource(self, name: str, resource_path: str) -> tuple[str, str]:
        entry = self._skills.get(name)
        if entry is None:
            raise KeyError(f"Unknown skill '{name}'.")
        defn = entry[0]
        cleaned = resource_path.strip().replace("\\", "/").lstrip("/")
        target = (defn.skill_dir / cleaned).resolve()
        if defn.skill_dir not in target.parents or not target.is_file():
            raise FileNotFoundError(
                f"Resource '{resource_path}' not found in skill '{name}'. "
                f"Available: {list(defn.resources)}"
            )
        rel = target.relative_to(defn.skill_dir).as_posix()
        return rel, target.read_text(encoding="utf-8")

    def render_l1_catalog(self) -> str:
        """Compact, deterministic L1 catalog suitable for stable system prompts."""
        if not self._skills:
            return ""
        lines = ["## 可用业务 Skills（按需调用 `skill_load` 加载详细规范）"]
        for defn in self.list_skills():
            refs = f" | L3参考: {', '.join(defn.resources)}" if defn.resources else ""
            lines.append(f"- `{defn.name}`: {defn.description}{refs}")
        return "\n".join(lines)


def discover_platform_skills(skills_dir: Path = PLATFORM_SKILLS_DIR) -> SkillRegistry:
    """Discover the 6 CreatorOps Studio business Skills."""
    return SkillRegistry.discover(skills_dir)


def discover_comment_skills(skills_dir: Path = COMMENT_SKILLS_DIR) -> SkillRegistry:
    """Discover the 4 CreatorOps comment triage Skills."""
    return SkillRegistry.discover(skills_dir)
