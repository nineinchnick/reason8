"""The ``reason8`` command line: one command, a subcommand for each step."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass

from reason8.paths import LayoutError


@dataclass(frozen=True)
class CommandTarget:
    """Reference to a subcommand's module, imported only when that command is dispatched."""

    module: str
    _: KW_ONLY
    add_arguments: str = "add_arguments"
    run: str = "run"
    doc_attr: str | None = None


# (name, target, summary): each target module has `run(args)` and, when it takes arguments,
# `add_arguments(parser)`. A group is (name, summary, [commands]).
type Command = tuple[str, CommandTarget, str]
COMMANDS: list[Command | tuple[str, str, list[Command]]] = [
    (
        "download",
        CommandTarget("reason8.data.download"),
        "download replays of the selected matches",
    ),
    (
        "sync",
        CommandTarget("reason8.data.sync"),
        "copy the data directory to or from the S3 bucket",
    ),
    ("parse", CommandTarget("reason8.replays.parse"), "parse replays into the Parquet tables"),
    (
        "header",
        CommandTarget("reason8.replays.sdfz"),
        "print which engine, game and map a replay needs",
    ),
    (
        "widgets",
        CommandTarget("reason8.replays.widgets"),
        "read the user widgets of each player from the replays",
    ),
    (
        "make-fixture",
        CommandTarget("reason8.replays.fixture"),
        "make the anonymised test fixture from a parsed replay",
    ),
    (
        "maps",
        "BAR's map metadata and start positions",
        [
            ("fetch", CommandTarget("reason8.game.maps"), "fetch the pinned map list"),
            (
                "check",
                CommandTarget("reason8.game.positions"),
                "how far real starts are from the recommended positions",
            ),
        ],
    ),
    (
        "headless",
        "run games and replays in a headless engine",
        [
            (
                "setup",
                CommandTarget("reason8.headless.setup"),
                "fetch the engine, game and map a run needs",
            ),
            (
                "run",
                CommandTarget("reason8.headless.run"),
                "run a start script or play back a replay",
            ),
            (
                "batch",
                CommandTarget("reason8.headless.batch"),
                "play many replays and keep their state",
            ),
            (
                "list",
                CommandTarget("reason8.headless.batch_list"),
                "write the replay list of a batch from a sample",
            ),
            ("state", CommandTarget("reason8.headless.state"), "summarise a state file"),
            (
                "tables",
                CommandTarget("reason8.headless.tables"),
                "convert state files to Parquet tables",
            ),
        ],
    ),
    (
        "cloud",
        "re-simulate replays on spot instances in AWS (ADR 0013)",
        [
            (
                "up",
                CommandTarget("reason8.cloud.up"),
                "create or update the stack of the workers",
            ),
            (
                "run",
                CommandTarget("reason8.cloud.run"),
                "queue the games of a replay list and start the workers",
            ),
            (
                "status",
                CommandTarget("reason8.cloud.status"),
                "games waiting, in flight and done, instances, rough cost",
            ),
            (
                "down",
                CommandTarget("reason8.cloud.down"),
                "stop the workers; empty the queue or delete the stack",
            ),
            (
                "content",
                CommandTarget("reason8.cloud.content"),
                "keep engines, game versions and maps in the bucket",
            ),
            (
                "worker",
                CommandTarget("reason8.cloud.worker"),
                "play the games of the queue on this instance",
            ),
        ],
    ),
    (
        "jobs",
        "the job queue on Fractal and its hosts (docs/reference/machines.md)",
        [
            ("add", CommandTarget("reason8.jobs.add"), "add a job, or a batch of them"),
            (
                "status",
                CommandTarget("reason8.jobs.status"),
                "what runs where: hosts, running jobs, the queue",
            ),
            ("pause", CommandTarget("reason8.jobs.pause"), "stop the jobs of hosts and hold them"),
            (
                "resume",
                CommandTarget("reason8.jobs.pause", run="run_resume", doc_attr="run_resume"),
                "let paused hosts take work again",
            ),
            (
                "is-paused",
                CommandTarget("reason8.jobs.guard"),
                "tell a script whether a host is paused, by the exit code",
            ),
            (
                "rebalance",
                CommandTarget("reason8.jobs.rebalance"),
                "move queued jobs from paused or busy hosts to a resumed host",
            ),
            (
                "reprioritize",
                CommandTarget("reason8.jobs.reprioritize"),
                "change the priority of queued and running jobs by name",
            ),
            ("cancel", CommandTarget("reason8.jobs.cancel"), "cancel queued or running jobs"),
            (
                "wait",
                CommandTarget("reason8.jobs.wait"),
                "wait until jobs are done or failed, saying where they are",
            ),
            (
                "retry",
                CommandTarget("reason8.jobs.cancel", run="run_retry", doc_attr="run_retry"),
                "put failed jobs back in the queue",
            ),
            (
                "collect",
                CommandTarget("reason8.jobs.collect"),
                "bring finished jobs' declared outputs to Fractal now",
            ),
            (
                "set-collect",
                CommandTarget(
                    "reason8.jobs.collect",
                    add_arguments="add_set_arguments",
                    run="run_set",
                    doc_attr="run_set",
                ),
                "declare what to collect for existing jobs by name",
            ),
            ("logs", CommandTarget("reason8.jobs.logs"), "the end of a job's output"),
            ("wake", CommandTarget("reason8.jobs.wake"), "wake a sleeping host"),
            (
                "dispatch",
                CommandTarget("reason8.jobs.dispatcher"),
                "run the queue: start, watch and stop jobs on the hosts",
            ),
        ],
    ),
    (
        "contact",
        CommandTarget("reason8.openings.contact"),
        "measure first contact in re-simulated replays",
    ),
    (
        "dataset",
        CommandTarget("reason8.openings.dataset"),
        "build the opening dataset from parsed replays",
    ),
    (
        "clean-games",
        CommandTarget("reason8.openings.clean"),
        "tell the clean games of the opening dataset from poor examples of play",
    ),
    (
        "baseline",
        CommandTarget("reason8.models.evaluate"),
        "fit, score and save the next-build baselines",
    ),
    (
        "context",
        "the decision, policy and army tables: players' orders with the game state",
        [
            (
                "sample",
                CommandTarget("reason8.context.sample"),
                "draw the games the decision table is built from",
            ),
            (
                "build",
                CommandTarget("reason8.context.table"),
                "join the orders of re-simulated games with their state",
            ),
            (
                "check",
                CommandTarget("reason8.context.check"),
                "check the joined state against the state tables",
            ),
            (
                "measure",
                CommandTarget("reason8.context.measure"),
                "measure what each kind of context adds",
            ),
            (
                "policy",
                CommandTarget("reason8.context.policy"),
                "add targets, places and entity timelines to the orders",
            ),
            (
                "army",
                CommandTarget("reason8.context.army"),
                "army steps, threats, the answers to them and decision points",
            ),
            (
                "army-baselines",
                CommandTarget("reason8.context.army_baselines"),
                "score the rules an army model has to beat",
            ),
            (
                "queues",
                CommandTarget("reason8.context.queues"),
                "compare the tables' units of orders with their queues",
            ),
            (
                "rebuild",
                CommandTarget("reason8.context.rebuild"),
                "rebuild the tables and samples, resumable, one command",
            ),
        ],
    ),
    (
        "workflow",
        "the build from the re-simulated games to the bot folder",
        [
            (
                "plan",
                CommandTarget("reason8.workflow.plan"),
                "print what a build would run and reuse, and check it can, changing nothing but "
                "its cache",
            ),
            (
                "run",
                CommandTarget("reason8.workflow.run"),
                "build what the plan finds out of date, the rebuild through the job queue",
            ),
            (
                "health",
                CommandTarget("reason8.workflow.health"),
                "report training results and gaps from saved models",
            ),
            (
                "run-step",
                CommandTarget("reason8.workflow.run_step"),
                "execute one candidate step submitted by workflow run",
            ),
            (
                "compare",
                CommandTarget("reason8.workflow.comparison"),
                "build a few games with the changed code of the rebuild's steps and compare "
                "them with the stored tables, for the run",
            ),
        ],
    ),
    (
        "policy",
        CommandTarget("reason8.policy.command"),
        "prepare, train, score, export and gate the builders' policy (ADR 0006)",
    ),
    (
        "army",
        CommandTarget("reason8.army.command"),
        "prepare, train, score and export army models and generals (ADR 0006)",
    ),
    (
        "bot",
        "the Reason8 AI, a BARb variant",
        [
            (
                "build",
                CommandTarget("reason8.bot.build"),
                "build the AI folder from BARb and ai/Reason8",
            ),
            (
                "promote",
                CommandTarget("reason8.bot.promote"),
                "validate, install, ship and sync a candidate model",
            ),
            (
                "export-next-order",
                CommandTarget("reason8.bot.next_order"),
                "export the usual metal spots and each structure's BARb task",
            ),
            (
                "export-reactions",
                CommandTarget("reason8.bot.reactions"),
                "export the bot's reaction delays and batches (ADR 0004)",
            ),
            (
                "export-factory-counts",
                CommandTarget("reason8.bot.factory_counts"),
                "export how many units a player's factory order makes",
            ),
            (
                "game",
                CommandTarget("reason8.bot.game"),
                "write the start script of an 8v8 AI game",
            ),
            (
                "check",
                CommandTarget("reason8.bot.check"),
                "check from a replay and its log that the model decided",
            ),
        ],
    ),
    (
        "eval",
        "play evaluation games and compare the AIs (ADR 0003)",
        [
            (
                "games",
                CommandTarget("reason8.evaluation.games"),
                "play paired 8v8 games and measure each team",
            ),
            (
                "compare",
                CommandTarget(
                    "reason8.evaluation.games",
                    add_arguments="add_compare_arguments",
                    run="run_compare",
                    doc_attr="run_compare",
                ),
                "play baseline and candidate 8v8 games interleaved in one pool",
            ),
            (
                "benchmark",
                CommandTarget("reason8.evaluation.benchmark"),
                "play balanced starts locally or queue them for one host",
            ),
            (
                "scoreboard",
                CommandTarget("reason8.evaluation.scoreboard"),
                "check benchmark games and compare matched results",
            ),
            (
                "diagnose",
                CommandTarget("reason8.evaluation.diagnose"),
                "plain-English diagnostic report with red flags and human reference ranges",
            ),
            (
                "screen-eco",
                CommandTarget("reason8.evaluation.screen_eco"),
                "fast authentic-clock 8v8 economy and builder screen (5m/10m/20m)",
            ),
            (
                "report",
                CommandTarget("reason8.evaluation.report"),
                "compare the evaluated AI with its opponent",
            ),
            (
                "openings",
                CommandTarget("reason8.evaluation.openings"),
                "tell the bot's openings from human ones",
            ),
            (
                "breakdown",
                CommandTarget("reason8.evaluation.breakdown"),
                "break each team's game down by minute",
            ),
            (
                "production",
                CommandTarget("reason8.evaluation.production"),
                "compare fighter production and standing metal on matched starts",
            ),
            (
                "fights",
                CommandTarget("reason8.evaluation.fights"),
                "measure every threat's fight and compare two runs",
            ),
            (
                "scenario",
                CommandTarget("reason8.evaluation.scenario"),
                "play a short game from a fixed situation",
            ),
            (
                "scenario-compare",
                CommandTarget("reason8.evaluation.scenario_compare"),
                "compare two builds by their scenario games",
            ),
            (
                "scenario-from-state",
                CommandTarget("reason8.evaluation.scenario_from_state"),
                "write a scenario from a minute of one of the bot's games",
            ),
        ],
    ),
    (
        "analysis",
        "measurements behind the research docs",
        [
            (
                "opening-shift",
                CommandTarget("reason8.analysis.opening_shift"),
                "how openings shift between groups of games",
            ),
            (
                "map-meta",
                CommandTarget("reason8.analysis.map_meta"),
                "the opening meta of each start position",
            ),
            (
                "apm",
                CommandTarget("reason8.analysis.apm"),
                "how many actions per minute people take, by phase and skill",
            ),
            (
                "reactions",
                CommandTarget("reason8.analysis.reactions"),
                "how long people take to give an idle unit new orders",
            ),
            (
                "play-quality",
                CommandTarget("reason8.analysis.play_quality"),
                "scores of how well a player played the opening",
            ),
            (
                "player-objectives",
                CommandTarget("reason8.analysis.player_objectives"),
                "the game's milestones and strikes, and measures by role, per player",
            ),
            (
                "orders",
                CommandTarget("reason8.analysis.orders"),
                "how many commands and distinct orders one action holds",
            ),
            (
                "army",
                CommandTarget("reason8.analysis.army"),
                "army orders, threats and the answers to them, and fights",
            ),
            (
                "pings",
                CommandTarget("reason8.analysis.pings"),
                "how often players ping the map, and how pings follow threats",
            ),
            (
                "state-trial",
                CommandTarget("reason8.analysis.state_trial"),
                "what whole games in a new state format cost and what they add",
            ),
        ],
    ),
]


class _LazyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that imports only the dispatched leaf command module."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._lazy_targets: dict[
            tuple[str, ...], tuple[argparse.ArgumentParser, CommandTarget]
        ] = {}
        self._resolved: set[tuple[str, ...]] = set()

    def _resolve(self, argv: Sequence[str] | None) -> None:
        tokens = list(sys.argv[1:] if argv is None else argv)
        leading: list[str] = []
        for token in tokens:
            if token.startswith("-"):
                break
            leading.append(token)
            if len(leading) == 2:
                break
        key: tuple[str, ...] | None = None
        if leading and (leading[0],) in self._lazy_targets:
            key = (leading[0],)
        elif len(leading) >= 2 and (leading[0], leading[1]) in self._lazy_targets:
            key = (leading[0], leading[1])
        if key is None or key in self._resolved:
            return
        self._resolved.add(key)
        subparser, target = self._lazy_targets[key]
        module = importlib.import_module(target.module)
        subparser.description = (
            getattr(module, target.doc_attr).__doc__ if target.doc_attr else module.__doc__
        )
        add_args = getattr(module, target.add_arguments, None)
        if add_args is not None:
            add_args(subparser)
        subparser.set_defaults(run=getattr(module, target.run))

    def parse_known_args(self, args=None, namespace=None):
        self._resolve(args)
        return super().parse_known_args(args, namespace)


def add_command(
    commands: argparse._SubParsersAction,
    command: Command,
    lazy_targets: dict[tuple[str, ...], tuple[argparse.ArgumentParser, CommandTarget]],
    prefix: tuple[str, ...] = (),
) -> None:
    name, target, summary = command
    subparser = commands.add_parser(
        name,
        help=summary,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    lazy_targets[(*prefix, name)] = (subparser, target)


def make_parser() -> argparse.ArgumentParser:
    parser = _LazyArgumentParser(prog="reason8", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for entry in COMMANDS:
        if isinstance(entry[1], CommandTarget):
            add_command(commands, entry, parser._lazy_targets)
            continue
        name, summary, group = entry
        group_parser = commands.add_parser(name, help=summary, description=summary)
        subcommands = group_parser.add_subparsers(dest="subcommand", required=True)
        for command in group:
            add_command(subcommands, command, parser._lazy_targets, prefix=(name,))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    # for the commands that record how their output was made
    args.argv = ["reason8", *(sys.argv[1:] if argv is None else argv)]
    try:
        return args.run(args)
    except LayoutError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
