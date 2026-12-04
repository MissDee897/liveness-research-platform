"""Objective summaries and evidence-status rules for the research UI."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional


OBJECTIVE_DEFINITIONS = (
    {
        'id': 1,
        'text': (
            'Evaluate rPPG outcomes for file-based simulated attacks and '
            'separately document supervised OBS virtual-camera captures.'
        ),
        'wording_limits': (
            'File-based results are simulated injection. OBS records are a '
            'supervised proof of concept with a name-based source check, not '
            'proof of provenance. rPPG does not independently classify FAKE.'
        ),
    },
    {
        'id': 2,
        'text': (
            'Evaluate how device profiles and lighting conditions affect '
            'outcomes using paired factorial experiments.'
        ),
        'wording_limits': (
            'Only same-batch children that pass the existing validity and '
            'approval gates contribute to pooled comparisons.'
        ),
    },
    {
        'id': 3,
        'text': (
            'Compare raw rPPG measurements between REAL- and FAKE-labelled '
            'videos without treating weak signals as proof of synthetic origin.'
        ),
        'wording_limits': (
            'Report measurement comparisons, exclusions, and effect sizes; '
            'these measurements do not establish synthetic origin.'
        ),
    },
    {
        'id': 4,
        'text': (
            'Explore a layered source-check, rPPG, and step-up decision '
            'framework through scenario analysis under explicit assumptions.'
        ),
        'wording_limits': (
            'The source check is name-based, step-up is a stub, and scenario '
            'outputs are not measured performance or a production banking system.'
        ),
    },
)

NO_EVIDENCE_TEXT = 'no evidence yet'


def objective_status(has_evidence: bool, complete: bool) -> str:
    """Map available evidence to the page's three approved status labels."""
    if not has_evidence:
        return 'No valid approved data'
    if complete:
        return 'Evidence available'
    return 'Partial'


def make_objective_card(
    objective_id: int,
    supported_sources: Iterable[Dict[str, Any]],
    metrics: Optional[Dict[str, Any]],
    *,
    complete: bool,
) -> Dict[str, Any]:
    definition = next(
        (item for item in OBJECTIVE_DEFINITIONS if item['id'] == objective_id),
        None,
    )
    if definition is None:
        raise ValueError(f'Unknown objective ID: {objective_id}')

    sources = list(supported_sources)
    has_evidence = bool(sources)
    return {
        **definition,
        'status': objective_status(has_evidence, complete),
        'supported_sources': sources,
        'metrics': metrics if has_evidence else None,
        'empty_message': None if has_evidence else NO_EVIDENCE_TEXT,
    }
