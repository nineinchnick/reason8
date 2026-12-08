"""The ``reason8`` command line: one command, a subcommand for each step."""

from __future__ import annotations

import argparse
import sys
from types import ModuleType, SimpleNamespace

from reason8.analysis import (
    apm,
    army,
    map_meta,
    opening_shift,
    orders,
    pings,
    play_quality,
    player_objectives,
    reactions,
    state_trial,
)
from reason8.army import command as army_command
from reason8.bot import build, check, game, next_order
from reason8.bot import factory_counts as bot_factory_counts
from reason8.bot import reactions as bot_reactions
from reason8.cloud import content as cloud_content
from reason8.cloud import down as cloud_down
from reason8.cloud import run as cloud_run
from reason8.cloud import status as cloud_status
from reason8.cloud import up as cloud_up
from reason8.cloud import worker as cloud_worker
from reason8.context import army as context_army
from reason8.context import army_baselines
from reason8.context import check as context_check
from reason8.context import measure as context_measure
from reason8.context import policy as context_policy
from reason8.context import queues as context_queues
from reason8.context import rebuild as context_rebuild
from reason8.context import sample as context_sample
from reason8.context import table as context_table
from reason8.data import download, sync
from reason8.evaluation import breakdown as evaluation_breakdown
from reason8.evaluation import fights as evaluation_fights
from reason8.evaluation import games as evaluation_games
from reason8.evaluation import openings as evaluation_openings
from reason8.evaluation import report as evaluation_report
from reason8.evaluation import scenario as evaluation_scenario
from reason8.evaluation import scenario_compare as evaluation_scenario_compare
from reason8.evaluation import scenario_from_state as evaluation_scenario_from_state
from reason8.game import maps, positions
from reason8.headless import batch, batch_list, run, setup, state
from reason8.headless import tables as state_tables
from reason8.models import evaluate
from reason8.openings import contact, dataset
from reason8.paths import LayoutError
from reason8.policy import command as policy_command
from reason8.replays import fixture, parse, sdfz, widgets

# (name, module, summary): each module has `run(args)` and, when it takes arguments,
# `add_arguments(parser)`. A group is (name, summary, [commands]).
Command = tuple[str, ModuleType, str]
COMMANDS: list[Command | tuple[str, str, list[Command]]] = [
    ("download", download, "download replays of the selected matches"),
    ("sync", sync, "copy the data directory to or from the S3 bucket"),
    ("parse", parse, "parse replays into the Parquet tables"),
    ("header", sdfz, "print which engine, game and map a replay needs"),
    ("widgets", widgets, "read the user widgets of each player from the replays"),
    ("make-fixture", fixture, "make the anonymised test fixture from a parsed replay"),
    (
        "maps",
        "BAR's map metadata and start positions",
        [
            ("fetch", maps, "fetch the pinned map list"),
            ("check", positions, "how far real starts are from the recommended positions"),
        ],
    ),
    (
        "headless",
        "run games and replays in a headless engine",
        [
            ("setup", setup, "fetch the engine, game and map a run needs"),
            ("run", run, "run a start script or play back a replay"),
            ("batch", batch, "play many replays and keep their state"),
            ("list", batch_list, "write the replay list of a batch from a sample"),
            ("state", state, "summarise a state file"),
            ("tables", state_tables, "convert state files to Parquet tables"),
        ],
    ),
    (
        "cloud",
        "re-simulate replays on spot instances in AWS (ADR 0013)",
        [
            ("up", cloud_up, "create or update the stack of the workers"),
            ("run", cloud_run, "queue the games of a replay list and start the workers"),
            ("status", cloud_status, "games waiting, in flight and done, instances, rough cost"),
            ("down", cloud_down, "stop the workers; empty the queue or delete the stack"),
            ("content", cloud_content, "keep engines, game versions and maps in the bucket"),
            ("worker", cloud_worker, "play the games of the queue on this instance"),
        ],
    ),
    ("contact", contact, "measure first contact in re-simulated replays"),
    ("dataset", dataset, "build the opening dataset from parsed replays"),
    ("baseline", evaluate, "fit, score and save the next-build baselines"),
    (
        "context",
        "the decision table: opening orders with the game state (docs/research/context.md)",
        [
            ("sample", context_sample, "draw the games the decision table is built from"),
            ("build", context_table, "join the orders of re-simulated games with their state"),
            ("check", context_check, "check the joined state against the state tables"),
            ("measure", context_measure, "measure what each kind of context adds"),
            ("policy", context_policy, "add targets, places and entity timelines to the orders"),
            ("army", context_army, "army steps, threats, the answers to them and decision points"),
            ("army-baselines", army_baselines, "score the rules an army model has to beat"),
            ("queues", context_queues, "compare the tables' units of orders with their queues"),
            ("rebuild", context_rebuild, "rebuild the tables and samples, resumable, one command"),
        ],
    ),
    ("policy", policy_command, "prepare, train and score the neural policy (ADR 0006)"),
    ("army", army_command, "prepare, train and score the army model (ADR 0006)"),
    (
        "bot",
        "the Reason8 AI, a BARb variant",
        [
            ("build", build, "build the AI folder from BARb and ai/Reason8"),
            (
                "export-next-order",
                next_order,
                "export what the bot uses when the model decides orders",
            ),
            (
                "export-reactions",
                bot_reactions,
                "export the bot's reaction delays and batches (ADR 0004)",
            ),
            (
                "export-factory-counts",
                bot_factory_counts,
                "export how many units a player's factory order makes",
            ),
            ("game", game, "write the start script of an 8v8 AI game"),
            ("check", check, "check from a replay and its log that the model decided"),
        ],
    ),
    (
        "eval",
        "play evaluation games and compare the AIs (ADR 0003)",
        [
            ("games", evaluation_games, "play paired 8v8 games and measure each team"),
            (
                "compare",
                SimpleNamespace(
                    __doc__=evaluation_games.run_compare.__doc__,
                    add_arguments=evaluation_games.add_compare_arguments,
                    run=evaluation_games.run_compare,
                ),
                "play baseline and candidate 8v8 games interleaved in one pool",
            ),
            ("report", evaluation_report, "compare the evaluated AI with its opponent"),
            ("openings", evaluation_openings, "tell the bot's openings from human ones"),
            ("breakdown", evaluation_breakdown, "break each team's game down by minute"),
            ("fights", evaluation_fights, "measure every threat's fight and compare two runs"),
            ("scenario", evaluation_scenario, "play a short game from a fixed situation"),
            (
                "scenario-compare",
                evaluation_scenario_compare,
                "compare two builds by their scenario games",
            ),
            (
                "scenario-from-state",
                evaluation_scenario_from_state,
                "write a scenario from a minute of one of the bot's games",
            ),
        ],
    ),
    (
        "analysis",
        "measurements behind the research docs",
        [
            ("opening-shift", opening_shift, "how openings shift between groups of games"),
            ("map-meta", map_meta, "the opening meta of each start position"),
            ("apm", apm, "how many actions per minute people take, by phase and skill"),
            ("reactions", reactions, "how long people take to give an idle unit new orders"),
            ("play-quality", play_quality, "scores of how well a player played the opening"),
            (
                "player-objectives",
                player_objectives,
                "the game's milestones and strikes, and measures by role, per player",
            ),
            ("orders", orders, "how many commands and distinct orders one action holds"),
            ("army", army, "army orders, threats and the answers to them, and fights"),
            ("pings", pings, "how often players ping the map, and how pings follow threats"),
            (
                "state-trial",
                state_trial,
                "what whole games in a new state format cost and what they add",
            ),
        ],
    ),
]


def add_command(commands: argparse._SubParsersAction, command: Command) -> None:
    name, module, summary = command
    parser = commands.add_parser(
        name,
        help=summary,
        description=module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if hasattr(module, "add_arguments"):
        module.add_arguments(parser)
    parser.set_defaults(run=module.run)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reason8", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for entry in COMMANDS:
        if isinstance(entry[1], ModuleType):
            add_command(commands, entry)
            continue
        name, summary, group = entry
        group_parser = commands.add_parser(name, help=summary, description=summary)
        subcommands = group_parser.add_subparsers(dest="subcommand", required=True)
        for command in group:
            add_command(subcommands, command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        return args.run(args)
    except LayoutError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
