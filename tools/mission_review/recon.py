"""Look for deep ground reconnaissance without using targets, damage or discoveries."""

from collections import defaultdict
from pathlib import Path


def recognize(db):
    front = db.sql(Path(__file__).with_suffix(".sql").read_text()).pl().to_dicts()
    legs = db.sql("from recon_legs order by id").pl().to_dicts()
    links = db.sql("from recon_links order by lhs,rhs").fetchall()
    return dict(deep=_trips(legs, links), front=front)


def _trips(legs, links):
    neighbors = defaultdict(set)
    for left, right in links:
        neighbors[left].add(right)
        neighbors[right].add(left)
    trips = []
    remaining = {leg["id"]: leg for leg in legs}
    for leg in legs:
        if leg["id"] not in remaining:
            continue
        group = []
        pending = [leg["id"]]
        while pending:
            key = pending.pop()
            if key not in remaining:
                continue
            group.append(remaining.pop(key))
            pending.extend(sorted(neighbors[key]))
        trips.append(
            dict(
                start=min(row["departure"] for row in group),
                end=max(row["ending"] for row in group),
                units=sorted({key for row in group for key in row["members"]}),
                routes=sorted(group, key=lambda route: route["id"]),
            )
        )
    return trips
