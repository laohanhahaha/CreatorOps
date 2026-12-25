"""Progressive-disclosure Skills registry for Studio and Comment workflows."""

from .loader import (
    COMMENT_SKILLS_DIR,
    PLATFORM_SKILLS_DIR,
    LoadedSkill,
    SkillDefinition,
    SkillRegistry,
    discover_comment_skills,
    discover_platform_skills,
)

__all__ = [
    "COMMENT_SKILLS_DIR",
    "PLATFORM_SKILLS_DIR",
    "LoadedSkill",
    "SkillDefinition",
    "SkillRegistry",
    "discover_comment_skills",
    "discover_platform_skills",
]
