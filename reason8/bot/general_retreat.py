"""The learned retreat of the army general, checked from the event file: a unit that is hit
goes back when its risk of dying is at or above the cut."""

from __future__ import annotations

from reason8.bot.events import same_value


def cut_problem(
    cut: object,
    source: object,
    *,
    retreat: str | None,
    asked: str,
    manifest_cut: float | None,
) -> str | None:
    """What is wrong with the `cut` a team logged and the `source` it names, None when they
    follow from what the game asked for: the AI options general_retreat (`retreat`) and
    general_retreat_cut (`asked`, empty for the cut of the general's manifest)."""
    if retreat == "off":
        effective = source == "off" and type(cut) in (int, float) and cut == 0
    elif asked:
        effective = source == "option" and is_cut(cut) and same_value(cut, asked)
    else:
        effective = source == "manifest" and is_cut(cut) and same_value(cut, manifest_cut)
    if effective:
        return None
    return (
        f"retreat cut {cut!r} from {source!r}, with general_retreat={retreat}, "
        f"general_retreat_cut={asked!r} and the manifest's {manifest_cut!r}"
    )


def is_cut(value: object) -> bool:
    """Whether the library takes `value` as a retreat cut (``ai/native/RetreatOrders.h``)."""
    return type(value) in (int, float) and 0 < value <= 1
