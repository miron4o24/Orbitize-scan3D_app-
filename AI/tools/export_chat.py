"""Превръща запис на разговор от Claude Code (.jsonl) в четими Markdown файлове, по един за ден.

Тайните се заличават: стойностите от backend/.env, ключът за Roboflow, имейли, Bearer токени и пароли
се заменят със заместители като [API_TOKEN]. Накрая скриптът проверява, че нито една известна тайна
не е останала в изхода.

    python3 AI/tools/export_chat.py <запис.jsonl> <изходна папка> [--secrets-file файл ...]

Съобщенията на участника се номерират глобално (U0001, U0002 ...), за да може записите от раздел Б
да сочат към тях.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CUT = 1500  # толкова знака от входа и изхода на всяка команда; пълният запис се пази отделно

PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{12,}"), r"\1[API_TOKEN]"),
    (re.compile(r"(?i)((?:api_token|api_key|roboflow_api_key|secret|token)\s*[=:]\s*[\"']?)[A-Za-z0-9._~+/-]{12,}"),
     r"\1[API_KEY]"),
    (re.compile(r"(?i)(\"?password\"?\s*[=:]\s*\"?)[^\s\",}]{3,}"), r"\1[PASSWORD]"),
    (re.compile(r"\b(?:ghp|gho|github_pat|sk|rf|expo)_[A-Za-z0-9_]{16,}"), "[API_KEY]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
]
KEEP_EMAILS = {"noreply@anthropic.com"}


def known_secrets(root: Path, extra: list[Path]) -> dict[str, str]:
    """Стойност -> заместител. Само стойности, достатъчно дълги, за да не заличим обикновени думи."""
    found: dict[str, str] = {}
    env = root / "backend" / ".env"
    if env.exists():
        for line in env.read_text(errors="replace").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                value = value.strip().strip("\"'")
                if len(value) >= 12:
                    found[value] = f"[{name.strip()}]"
    for f in [Path.home() / ".config" / "orbitize" / "roboflow_key", *extra]:
        if f.exists():
            value = f.read_text(errors="replace").strip()
            if len(value) >= 12:
                found.setdefault(value, "[ROBOFLOW_API_KEY]" if "roboflow" in f.name else "[API_TOKEN]")
    return found


def redact(text: str, secrets: dict[str, str]) -> str:
    for value, mark in secrets.items():
        text = text.replace(value, mark)
    for rx, repl in PATTERNS:
        if repl == "[EMAIL]":
            text = rx.sub(lambda m: m.group(0) if m.group(0) in KEEP_EMAILS else "[EMAIL]", text)
        else:
            text = rx.sub(repl, text)
    return text


def short(text: str) -> str:
    if len(text) <= CUT:
        return text
    return text[:CUT] + f"\n… [съкратено: още {len(text) - CUT} знака, пълният текст е в оригиналния запис]"


def block_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            parts.append(b.get("text", ""))
        elif b.get("type") == "image":
            parts.append("[изображение]")
    return "\n".join(parts)


def fence(text: str) -> str:
    return "````text\n" + text.replace("````", "'''") + "\n````"


def export(src: Path, out: Path, secrets: dict[str, str]) -> None:
    days: dict[str, list[str]] = defaultdict(list)
    n = 0
    for line in src.open(errors="replace"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        t, m, ts = d.get("type"), d.get("message"), d.get("timestamp", "")
        if t not in ("user", "assistant") or not isinstance(m, dict) or d.get("isSidechain"):
            continue
        day, hm = ts[:10] or "без-дата", ts[11:16]
        content = m.get("content")
        if t == "user" and d.get("isCompactSummary"):
            days[day].append(f"### {hm} · [обобщение на по-ранния разговор, направено автоматично]\n\n"
                             + fence(short(block_text(content))))
            continue
        if t == "user":
            if isinstance(content, str) or any(b.get("type") in ("text", "image") for b in content or []
                                               if isinstance(b, dict)):
                text = block_text(content)
                if text.lstrip().startswith(("<system-reminder>", "<local-command", "<command-")) or d.get("isMeta"):
                    continue
                n += 1
                days[day].append(f"### U{n:04d} · {hm} · участникът\n\n{text}")
            for b in content if isinstance(content, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    days[day].append("<details><summary>резултат</summary>\n\n"
                                     + fence(short(block_text(b.get("content")))) + "\n</details>")
            continue
        for b in content if isinstance(content, list) else []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and b.get("text", "").strip():
                days[day].append(f"#### {hm} · Claude ({m.get('model', '?')})\n\n{b['text']}")
            elif b.get("type") == "tool_use":
                inp = json.dumps(b.get("input"), ensure_ascii=False, indent=1)
                days[day].append(f"`{b.get('name')}` " + fence(short(inp)))
    out.mkdir(parents=True, exist_ok=True)
    for day, items in sorted(days.items()):
        body = (f"# Разговор с Claude Code, {day}\n\nИзточник: `{src.name}`. Мисловните блокове на модела не са "
                "включени. Тайните са заменени със заместители като [API_TOKEN].\n\n" + "\n\n".join(items) + "\n")
        (out / f"{day}.md").write_text(redact(body, secrets))
    print(f"{src.name}: {n} съобщения на участника, {len(days)} дни -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--secrets-file", type=Path, action="append", default=[])
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    secrets = known_secrets(root, a.secrets_file)
    export(a.src, a.out, secrets)
    leaks = [f.name for f in a.out.glob("*.md") for v in secrets if v in f.read_text()]
    if leaks:
        print("ТАЙНА ОСТАНА В:", sorted(set(leaks)), file=sys.stderr)
        return 1
    print(f"проверено: {len(secrets)} известни тайни, нито една не е в изхода")
    return 0


if __name__ == "__main__":
    sys.exit(main())
