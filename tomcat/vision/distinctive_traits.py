"""Rank observed appearance agreements by distinction from visual lookalikes.

This does not detect traits, score identity, or explain an encoder causally.
Inputs must be visibility-aware observations; unknown is never absence.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence


def consistent_trait_profile(observations: Sequence[Mapping[str, int | None]], *, minimum_views: int = 2):
    """Retain a trait only when enough known views agree without contradiction."""
    if minimum_views < 1:
        raise ValueError('minimum_views must be positive')
    traits = sorted({trait for row in observations for trait in row})
    profile, support = {}, {}
    for trait in traits:
        known = [row[trait] for row in observations if row.get(trait) is not None]
        if any(type(value) is not int or value not in (0,1) for value in known):
            raise ValueError('Observations require 0, 1 or None')
        conflict = len(set(known)) > 1
        profile[trait] = known[0] if len(known) >= minimum_views and not conflict else None
        support[trait] = {'known_views': len(known), 'conflicting_views': conflict}
    return profile, support


def rank_distinctive_observations(
    query: Mapping[str, int | None],
    candidate: Mapping[str, int | None],
    peers: Mapping[str, Mapping[str, int | None]],
    *, minimum_known_peers: int = 3,
):
    """Rank positive query/candidate agreements by conservative peer difference.

    Score is the fraction of *all* peers known to differ. Unknown peers provide
    no support, and the output reports their count. This descriptive score is
    neither a probability nor a statistical lower confidence bound.
    """
    if minimum_known_peers < 1:
        raise ValueError('minimum_known_peers must be positive')
    evidence = []
    for trait,value in query.items():
        values = [value, candidate.get(trait)] + [p.get(trait) for p in peers.values()]
        if any(v is not None and (type(v) is not int or v not in (0,1)) for v in values):
            raise ValueError('Observations require 0, 1 or None')
        if value != 1 or candidate.get(trait) != 1:
            continue
        shared = [name for name,p in peers.items() if p.get(trait) == 1]
        different = [name for name,p in peers.items() if p.get(trait) == 0]
        unknown = [name for name,p in peers.items() if p.get(trait) is None]
        if len(shared)+len(different) < minimum_known_peers or not different:
            continue
        evidence.append(dict(trait=trait,peer_difference_score=len(different)/len(peers),
                             known_peer_difference_fraction=len(different)/(len(shared)+len(different)),
                             shared_peers=shared,different_peers=different,unknown_peers=unknown,
                             peer_count=len(peers)))
    return sorted(evidence,key=lambda r:(-r['peer_difference_score'],-len(r['different_peers']),r['trait']))
