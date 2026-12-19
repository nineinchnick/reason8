"""Tests for reading which definitions an edit changed and which some code reaches
(`reason8.workflow.used_code`), on a tiny package written for each test."""

import textwrap

import pytest

from reason8.workflow import used_code
from reason8.workflow.used_code import MODULE

#: A package whose builder reaches some definitions of `shared` in each way an import
#: allows, and not others.
PACKAGE = {
    "builder.py": """
        from pkg import shared
        from pkg.shared import CONSTANT, helper as renamed
        import pkg.other as other

        def build():
            return shared.used() + renamed() + CONSTANT + other.Thing().size()

        def unused_here():
            return shared.unused()
        """,
    "shared.py": """
        '''The shared code.'''
        import math

        CONSTANT = 1

        def used():
            # a comment
            return 1

        def helper():
            return _private()

        def _private():
            return math.pi

        def unused():
            return 2
        """,
    "other.py": """
        from .shared import CONSTANT

        class Thing:
            def size(self):
                return CONSTANT

        def apart():
            return 3
        """,
}


def write(root, files):
    package = root / "pkg"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").touch()
    for name, text in files.items():
        (package / name).write_text(textwrap.dedent(text))
    return package


def test_a_builder_reaches_what_it_names_and_what_that_names(tmp_path):
    package = write(tmp_path, PACKAGE)
    reached = used_code.reached(package, [("builder.py", "build")])
    assert {
        ("shared.py", "used"),
        ("shared.py", "helper"),
        ("shared.py", "_private"),
        ("shared.py", "CONSTANT"),
        ("shared.py", MODULE),
        ("other.py", "Thing"),
        ("other.py", MODULE),
    } <= reached
    assert ("shared.py", "unused") not in reached
    assert ("other.py", "apart") not in reached
    assert ("builder.py", "unused_here") not in reached


@pytest.mark.parametrize(
    ("old", "new", "changed"),
    [
        ("return 1", "return 3", {("shared.py", "used")}),
        ("return math.pi", "return 3.0", {("shared.py", "_private")}),
        ("CONSTANT = 1", "CONSTANT = 2", {("shared.py", "CONSTANT")}),
        (
            "def unused():",
            "def no_longer_used():",
            {("shared.py", "unused"), ("shared.py", "no_longer_used")},
        ),
        ("# a comment", "# another comment", set()),
        ("'''The shared code.'''", "'''The shared code, edited.'''", set()),
        ("import math", "import math\n        import os", {("shared.py", "os")}),
    ],
    ids=[
        "a body",
        "a helper's body",
        "a constant",
        "a rename",
        "a comment",
        "a docstring",
        "an import",
    ],
)
def test_an_edit_changes_the_definitions_it_touches(tmp_path, old, new, changed):
    before = write(tmp_path / "before", PACKAGE)
    edited = {**PACKAGE, "shared.py": PACKAGE["shared.py"].replace(old, new)}
    assert edited != PACKAGE
    now = write(tmp_path / "now", edited)
    assert used_code.changed_definitions(before, now, ["shared.py", "other.py"]) == changed


def test_a_method_edit_changes_its_class(tmp_path):
    before = write(tmp_path / "before", PACKAGE)
    edited = {**PACKAGE, "other.py": PACKAGE["other.py"].replace("return CONSTANT", "return 0")}
    now = write(tmp_path / "now", edited)
    assert used_code.changed_definitions(before, now, ["other.py"]) == {("other.py", "Thing")}


def test_a_file_only_one_side_has_changes_all_its_definitions(tmp_path):
    before = write(tmp_path / "before", {})
    now = write(tmp_path / "now", PACKAGE)
    changed = used_code.changed_definitions(before, now, ["other.py"])
    assert changed == {
        ("other.py", "CONSTANT"),
        ("other.py", "Thing"),
        ("other.py", "apart"),
        ("other.py", MODULE),
    }


def test_a_rebound_import_changes_the_name_it_binds_and_is_reached(tmp_path):
    before = write(tmp_path / "before", PACKAGE)
    rebound = PACKAGE["builder.py"].replace("helper as renamed", "unused as renamed")
    now = write(tmp_path / "now", {**PACKAGE, "builder.py": rebound})
    changed = used_code.changed_definitions(before, now, ["builder.py"])
    assert changed == {("builder.py", "renamed")}
    assert changed <= used_code.reached(now, [("builder.py", "build")])


def test_an_import_added_beside_others_changes_only_the_name_it_binds(tmp_path):
    before = write(tmp_path / "before", PACKAGE)
    added = PACKAGE["builder.py"].replace("CONSTANT, helper", "CONSTANT, unused, helper")
    now = write(tmp_path / "now", {**PACKAGE, "builder.py": added})
    changed = used_code.changed_definitions(before, now, ["builder.py"])
    assert changed == {("builder.py", "unused")}
    assert not changed & used_code.reached(now, [("builder.py", "build")])
