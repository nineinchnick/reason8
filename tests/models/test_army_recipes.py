import hashlib
import runpy

from tools.army_general_data import _arguments
from tools.army_recipes import recipe_sha256


def test_extractor_defaults_follow_the_data_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    args = _arguments(["out"])
    assert args.policy == tmp_path / "datasets" / "policy_v2"
    assert args.state == tmp_path / "state-v8"


def test_only_argument_parsing_is_outside_the_extraction_recipe(tmp_path):
    script = tmp_path / "examples.py"
    query = tmp_path / "examples.sql"
    query.write_text("select 1")

    def recipe(help_text, limit):
        script.write_text(
            f"def arguments(parser):\n"
            f"    parser.add_argument('--games', help={help_text!r})\n"
            f"limit = {limit}\n"
        )
        return recipe_sha256(runpy.run_path(str(script))["arguments"], [query])

    before = recipe("count", 1)
    assert before == hashlib.sha256(b"limit = 1\nselect 1").hexdigest()
    assert recipe("how many games", 1) == before
    assert recipe("count", 2) != before
    query.write_text("select 2")
    assert recipe("count", 1) != before
