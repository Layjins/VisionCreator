"""
verl.skills — SkillRL skill augmentation module.

All imports are lazy to avoid pulling in heavy dependencies (e.g. openai)
when SkillRL is not enabled.  Use direct imports instead:

    from verl.skills.skill_memory import SkillsOnlyMemory
    from verl.skills.skill_updater import SkillUpdater
"""

__all__ = ["SkillsOnlyMemory", "SkillUpdater"]


def __getattr__(name: str):
    """Lazy-load submodules only when explicitly accessed."""
    if name == "SkillsOnlyMemory":
        from .skill_memory import SkillsOnlyMemory
        return SkillsOnlyMemory
    if name == "SkillUpdater":
        from .skill_updater import SkillUpdater
        return SkillUpdater
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
