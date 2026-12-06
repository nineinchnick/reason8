"""Measure the SQL that builds one validation chunk for the policy or army samples.

Run from the repository root with PYTHONPATH set to it. It takes the 25 validation games
of the sample writers' chunk that holds the longest game, runs the writer's queries on
them with four threads, and prints the seconds of each step; `--check` also hashes every
row and column of the results, to compare two versions of the queries.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from reason8.army import sample_entities
from reason8.army import samples as army_samples
from reason8.context import army_views_sql, team_views_sql, views_sql
from reason8.context.army_loader import ArmyDataset
from reason8.openings.dataset import step_starts
from reason8.paths import data_dir
from reason8.policy import samples as policy_samples


def policy_moments(policy: Path, games: list[int]) -> pl.DataFrame:
    """The distinct frames the policy samples request at the start of an order batch."""
    player = ["match_id", "player_slot"]
    return (
        pl.scan_parquet(policy / "validation.parquet")
        .filter(pl.col("match_id").is_in(games), pl.col("builder_index") == 0)
        .sort(*player, "decision_index")
        .filter(step_starts(player, answer="answer", decides=pl.col("answer").is_not_null()))
        .select("match_id", "state_frame", pl.col("player_slot").alias("team"))
        .unique()
        .collect()
    )


def table_checksums(connection, table: str) -> dict[str, int]:
    """Order-independent row and column checks, including duplicates and column types."""
    schema = connection.execute(f"describe {table}").fetchall()
    fields = [f'sum(hash("{name}")::hugeint)' for name, *_ in schema]
    values = connection.execute(
        f"select count(*), sum(hash(t)::hugeint), {', '.join(fields)} from {table} t"
    ).fetchall()[0]
    labels = ["rows", "row hash", *(f"{name} {kind}" for name, kind, *_ in schema)]
    return {f"{table}/{label}": value or 0 for label, value in zip(labels, values, strict=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", choices=["policy", "army"])
    parser.add_argument("--scratch", type=Path, required=True, help="directory for DuckDB spills")
    parser.add_argument("--explain", action="store_true", help="time the physical query operators")
    parser.add_argument("--check", action="store_true", help="also hash each output row and column")
    args = parser.parse_args()
    datasets = data_dir() / "datasets"
    policy = datasets / "policy_v2"
    games = (
        pl.read_parquet(datasets / "context_v4" / "games.parquet")
        .filter(pl.col("split") == "validation")
        .sort("match_id")
    )
    chunk_size = policy_samples.GAMES_PER_CHUNK
    if games.is_empty():
        parser.error("the decision table has no validation games")
    start = games["last_frame"].arg_max() // chunk_size * chunk_size
    games = games["match_id"][start : start + chunk_size].to_list()
    dataset = ArmyDataset(datasets / "army_v5", "validation", match_ids=games)
    is_policy = args.writer == "policy"
    module = team_views_sql if is_policy else army_views_sql
    samples = policy_samples if is_policy else army_samples
    moments = policy_moments(policy, games) if is_policy else None
    if is_policy:
        tables = ["view_units", "view_spots", "feature_states"]
    else:
        tables = [f"view_{group}" for group in army_views_sql.GROUPS]
        tables += [f"sample_{group}" for group in sample_entities.GROUPS] + ["gestures_of_scouts"]

    seconds = Counter()
    operators = Counter()
    checksums = Counter()
    peak_buffers = Counter()
    peak_spill = 0

    def add_operators(nodes, label):
        for node in nodes:
            operators[f"{label}/{node['type']}"] += node["timing"]
            add_operators(node.get("children", []), label)

    def run_queries(connection, files):
        nonlocal peak_spill
        for label, sql in files:
            for statement in connection.extract_statements(sql):
                begin = time.monotonic()
                # EXPLAIN ANALYZE executes the statement and creates its result table.
                if args.explain and "create or replace temp table" in statement.query.lower():
                    result = connection.execute(
                        "explain (analyze, format json) " + statement.query
                    ).fetchall()[0]
                    profile = json.loads(result[1])
                    add_operators(profile["operator"], label)
                    system = profile["system"]
                    peak_buffers[label] = max(peak_buffers[label], system["peak_buffer_memory"])
                    peak_spill = max(peak_spill, system["peak_temp_dir_size"])
                else:
                    connection.execute(statement.query)
                seconds[label] += time.monotonic() - begin

    args.scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.scratch) as temporary:
        with views_sql.connect(
            samples.SQL_THREADS, samples.SQL_MEMORY, Path(temporary)
        ) as connection:
            if not is_policy:
                sample_entities.set_settings(
                    connection,
                    army_samples.LIMITS,
                    army_samples.MAX_KEPT_GROUPS,
                    army_samples.SCOUT_CLASS,
                    army_samples.SECOND,
                    army_samples.SECOND * army_samples.REMEMBERED_AGE_UNIT,
                )
            for offset in range(0, len(games), samples.GAMES_PER_RUN):
                together = games[offset : offset + samples.GAMES_PER_RUN]
                begin = time.monotonic()
                if is_policy:
                    team_views_sql.load_games(
                        connection,
                        policy,
                        "validation",
                        together,
                        moments.filter(pl.col("match_id").is_in(together)),
                        dataset.vocabulary,
                        dataset.extractors,
                    )
                else:
                    army_views_sql.load_games(connection, dataset, together)
                seconds["load"] += time.monotonic() - begin
                run_queries(connection, module.queries())
                if not is_policy:
                    begin = time.monotonic()
                    sample_entities.load_moments(connection, dataset, together)
                    seconds["load_moments"] += time.monotonic() - begin
                    run_queries(connection, sample_entities.queries())
                if args.check:
                    for table in tables:
                        checksums.update(table_checksums(connection, table))
    print(json.dumps({"games": len(games), "seconds": seconds}, indent=2))
    if args.explain:
        print(
            json.dumps(
                {
                    "operator_cpu_seconds": operators,
                    "peak_buffer_bytes": peak_buffers,
                    "peak_spill_bytes": peak_spill,
                },
                indent=2,
            )
        )
    if args.check:
        print(json.dumps({"checksums": checksums}, sort_keys=True))


if __name__ == "__main__":
    main()
