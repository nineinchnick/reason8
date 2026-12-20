"""Estimate army jobs from saved training runs.

PerGames scales minutes or GiB by the planned game count. Fixed keeps the
same allowance at every sample size. See docs/reference/workflows.md#build-estimates
for the measurements behind the reservations. Update them from a completed
comparable run when the recipe or memory requirements change.
"""

from dataclasses import dataclass

from reason8.workflow.steps import Fixed, Measured, PerGames

# Use scratch/derived-consistency for the whole-game and retreat extracts,
# full-run, full-general and full-model. The slower v4 pack and fit come from
# scratch/general-inputs and their completed jobs. Keep the two-thread timings
# without assuming a speedup at four threads.
# RAM reservations follow successful jobs. For extraction, add the 4.5 GiB
# worker budget in docs/reference/machines.md to DuckDB's limit and round up.
# Reserve one memory limit on disk for spill too. DuckDB can exceed this.
_GENERAL_GAMES = 3446
_RETREAT_GAMES = 2174
_GENERAL = (
    f"army examples and export, {_GENERAL_GAMES:,} whole games (RAM and disk peaks estimated)"
)
_RETREAT = f"retreat examples and training, {_RETREAT_GAMES:,} games (RAM and spill estimated)"
_V4 = f"army packing and training, {_GENERAL_GAMES:,} games (RAM and disk peaks estimated)"


@dataclass(frozen=True, kw_only=True)
class _DiskWithWorkspace(PerGames):
    fixed_gb: float

    def scaled(self, games: int) -> float:
        return super().scaled(games) + self.fixed_gb


# The extraction logs give 13.57 GiB of parquet. Keep room for file
# blocks, metadata and both splits' last work folders (up to 6.7 MB
# each in the saved run). DuckDB spills into the game work folder.
EXTRACT_GENERAL = Measured(
    sources=(_GENERAL,),
    minutes=PerGames(404.1, _GENERAL_GAMES),
    processes=4,
    main_process_gb=11,
    size_gb=_DiskWithWorkspace(14, _GENERAL_GAMES, fixed_gb=0.05),
    peak_disk_gb=_DiskWithWorkspace(14, _GENERAL_GAMES, fixed_gb=6.05),
)

# packed-all took 17.42 GiB before the extra answer arrays. Budget
# another entire pack for the per-game archives until assembly ends.
PACK_GENERAL = Measured(
    sources=(_V4,),
    minutes=PerGames(36.8, _GENERAL_GAMES),
    processes=4,
    main_process_gb=8,
    size_gb=PerGames(18, _GENERAL_GAMES),
    peak_disk_gb=PerGames(36, _GENERAL_GAMES),
)

# Fixed steps. The 39.13 MB checkpoint overlaps its replacement.
# Training writes the 13.05 MB run after the last replacement.
FIT_GENERAL = Measured(
    sources=(_V4, _GENERAL),
    minutes=Fixed(57.7),
    processes=4,
    main_process_gb=12,
    size_gb=Fixed(0.05),
    peak_disk_gb=Fixed(0.08),
)

# Six seconds from full-run/history.json to the vector check in
# logs/full-fit. ONNX writes one file from memory, no native build.
EXPORT_GENERAL = Measured(
    sources=(_GENERAL,),
    minutes=Fixed(0.1),
    processes=4,
    main_process_gb=12,
    size_gb=Fixed(0.014),
    peak_disk_gb=Fixed(0.014),
)

# players-all took 1.063 GiB in 272 batches of eight games.
# The current ten-game batches also rename their temporary file.
EXTRACT_RETREAT = Measured(
    sources=(_RETREAT,),
    minutes=PerGames(15.4, _RETREAT_GAMES),
    processes=4,
    main_process_gb=8,
    size_gb=PerGames(1.1, _RETREAT_GAMES),
    peak_disk_gb=_DiskWithWorkspace(1.1, _RETREAT_GAMES, fixed_gb=3),
)

# All hit rows and training matrices coexist. Scale the successful
# 12 GiB request to 5,520 games and round up. The full-model copy
# including trees and report took 18.65 MB. Spill stays beside it.
FIT_RETREAT = Measured(
    sources=(_RETREAT,),
    minutes=PerGames(31 / 60, _RETREAT_GAMES),
    processes=4,
    main_process_gb=31,
    size_gb=Fixed(0.02),
    peak_disk_gb=Fixed(6.02),
)
