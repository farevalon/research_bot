"""Identify research groups from recurring author names.

An author is *recurring* when they appear on at least MIN_PAPERS papers, counting
the current run and every paper in the vector database. Recurring authors who
co-author a paper are linked; each connected cluster is a research group. The
group id derives from its lead author (most papers), so it stays stable across
runs as long as the lead does.
"""

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

from research_bot.openalex import Paper

MIN_PAPERS = 2
Author = tuple[str, str, str]  # (key, display name, institution)


@dataclass(frozen=True)
class ResearchGroup:
    id: str  # e.g. "RG-1A2B3C"
    lead: str
    institution: str
    members: tuple[str, ...]  # Recurring author names, lead first
    paper_ids: tuple[str, ...]  # Papers of the current run
    total_papers: int  # Including papers stored from earlier runs

    @property
    def label(self) -> str:
        where = f", {self.institution}" if self.institution else ""
        return f"{self.id} · {self.lead}{where}"


def group_id(lead_key: str) -> str:
    return "RG-" + hashlib.sha1(lead_key.encode()).hexdigest()[:6].upper()


def identify_groups(
    papers: list[Paper], history: dict[str, list[Author]]
) -> tuple[list[ResearchGroup], dict[str, list[str]]]:
    """Return the groups active in `papers` and a paper id -> group ids map."""
    authors_by_paper: dict[str, list[Author]] = dict(history)
    authors_by_paper.update({p.id: list(p.author_list) for p in papers})

    papers_of: dict[str, set[str]] = defaultdict(set)
    names: dict[str, str] = {}
    institutions: dict[str, Counter[str]] = defaultdict(Counter)
    for pid, authors in authors_by_paper.items():
        for key, name, institution in authors:
            papers_of[key].add(pid)
            names[key] = name
            if institution:
                institutions[key][institution] += 1
    recurring = {k for k, pids in papers_of.items() if len(pids) >= MIN_PAPERS}

    # Union-find over recurring co-authors.
    parent = {k: k for k in recurring}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for authors in authors_by_paper.values():
        keys = [k for k, _, _ in authors if k in recurring]
        for other in keys[1:]:
            parent[find(other)] = find(keys[0])

    clusters: dict[str, set[str]] = defaultdict(set)
    for k in recurring:
        clusters[find(k)].add(k)

    current_ids = {p.id for p in papers}
    groups: list[ResearchGroup] = []
    paper_groups: dict[str, list[str]] = defaultdict(list)
    for members in clusters.values():
        member_papers = set().union(*(papers_of[k] for k in members))
        here = sorted(member_papers & current_ids)
        if not here:
            continue
        lead = max(members, key=lambda k: (len(papers_of[k]), names[k]))
        inst = sum((institutions[k] for k in members), Counter()).most_common(1)
        ordered = sorted(members, key=lambda k: (k != lead, -len(papers_of[k]), names[k]))
        group = ResearchGroup(
            id=group_id(lead),
            lead=names[lead],
            institution=inst[0][0] if inst else "",
            members=tuple(names[k] for k in ordered),
            paper_ids=tuple(here),
            total_papers=len(member_papers),
        )
        groups.append(group)
        for pid in here:
            paper_groups[pid].append(group.id)

    groups.sort(key=lambda g: (-len(g.paper_ids), -g.total_papers, g.id))
    return groups, dict(paper_groups)
