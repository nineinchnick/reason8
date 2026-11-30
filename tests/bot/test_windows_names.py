"""The library's sources use no name that the Windows headers define as a macro."""

import re

from reason8.paths import REPO_ROOT

NATIVE = REPO_ROOT / "ai" / "native"
# Windows headers define these as macros, so a variable of that name does not compile there.
WINDOWS_MACROS = (
    "near",
    "far",
    "small",
    "interface",
    "pascal",
    "cdecl",
    "hyper",
    "IN",
    "OUT",
    "ERROR",
)
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
COMMENT = re.compile(r"//.*$")


def code_of(line: str) -> str:
    return COMMENT.sub("", STRING.sub('""', line))


def test_no_identifier_is_a_windows_macro():
    found = []
    sources = sorted([*NATIVE.glob("*.h"), *NATIVE.glob("*.cpp")])
    assert sources
    for path in sources:
        in_block_comment = False
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if in_block_comment or stripped.startswith(("/*", "*")):
                in_block_comment = "*/" not in stripped and (
                    in_block_comment or stripped.startswith("/*")
                )
                continue
            for name in WINDOWS_MACROS:
                if re.search(rf"\b{name}\b", code_of(line)):
                    found.append(f"{path.name}:{number}: {name}")
    assert not found
