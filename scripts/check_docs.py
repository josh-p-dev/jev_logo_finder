"""Check local links and TypeSafe examples against the vendored OpenAPI snapshot."""

import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "jev"


def check():
    spec = json.loads((DOCS / "openapi.json").read_bytes())
    count = 0
    for name, kinds in [
        ("api-reference.md", ["SystemOneRequest", "SystemOneResponse"]),
        (
            "primitives-and-confidence.md",
            [
                primitive + kind
                for primitive in ("Noul", "Choice", "Score", "Box")
                for kind in ("Question", "Answer")
            ],
        ),
    ]:
        page = (DOCS / name).read_text(encoding="utf-8")
        examples = re.findall(r"```json\s+(.*?)\s*```", page, re.DOTALL)
        for snippet, kind in zip(examples, kinds, strict=True):
            schema = {
                "components": spec["components"],
                "$ref": f"#/components/schemas/{kind}",
            }
            Draft202012Validator(schema).validate(json.loads(snippet))
            count += 1
    for page in [
        *ROOT.glob("*.md"),
        *(ROOT / "docs").glob("*.md"),
        *DOCS.glob("*.md"),
    ]:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            if not (page.parent / link.split("#")[0]).exists():
                raise ValueError(f"{page.name} has a broken link to {link}")
    print(f"{count} examples match the OpenAPI snapshot. Local links resolve.")


if __name__ == "__main__":
    check()
