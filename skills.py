from pathlib import Path


MAX_SKILL_CHARS = 12000


def load_skills(directory="skills"):
    """Load instruction-only SKILL.md files; never execute skill code."""
    root = Path(directory)
    if not root.exists():
        return []

    skills = []
    for skill_file in sorted(root.glob("*/SKILL.md")):
        try:
            text = skill_file.read_text(encoding="utf-8")
        except OSError as exc:
            skills.append({
                "name": skill_file.parent.name,
                "path": str(skill_file),
                "instructions": f"[載入技能失敗：{exc}]",
            })
            continue

        name = skill_file.parent.name
        for line in text.splitlines():
            if line.startswith("#"):
                name = line.lstrip("# ").strip() or name
                break
        skills.append({
            "name": name,
            "path": str(skill_file),
            "instructions": text[:MAX_SKILL_CHARS],
        })
    return skills


def build_skill_prompt(skills):
    if not skills:
        return ""
    sections = []
    for skill in skills:
        sections.append(
            f"[技能：{skill['name']}]\n"
            f"來源：{skill['path']}\n"
            f"{skill['instructions']}"
        )
    return (
        "可使用以下技能說明。技能只提供指示，不會自動執行程式或工具：\n"
        + "\n\n".join(sections)
    )
