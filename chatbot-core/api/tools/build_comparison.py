"""Compare a failed Jenkins build with an earlier successful build of the same job."""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass


# The parts of a log line that differ between two runs of the same build. Only
# these are ignored. Any other number, like an exit code or a version, can be
# the reason of the failure, so it makes the line a new one.
VARIABLE_PARTS = (
    ("<time>", re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}[T ])?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?")),
    ("<duration>", re.compile(
        r"\b\d+(?:[.,]\d+)?\s?(?:ms|s|secs?|seconds?|mins?|minutes?)\b")),
    # UUIDs, memory addresses, and other hex IDs like commits and object hashes
    ("<id>", re.compile(
        r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"
        r"|\b0x[0-9a-fA-F]+\b"
        r"|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b")),
)


@dataclass(frozen=True)
class BuildEvidence:
    """
    What is known about one build.

    None means that Jenkins has no such data, or that the user has no access
    to it. An empty value means that there was nothing to report.

    Args:
        job (str): Full name of the job, with the branch if it has one.
        number (int): Build number.
        url (str): Address of the build.
        revisions (Mapping[str, str] | None): Commit ID of each repository.
        failed_tests (tuple[str, ...] | None): Full names of the failed tests.
        error_lines (tuple[str, ...] | None): Sanitized error lines of the log.
    """

    job: str
    number: int
    url: str
    revisions: Mapping[str, str] | None = None
    failed_tests: tuple[str, ...] | None = None
    error_lines: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Findings:
    """
    Findings in the failed build, sorted by what the baseline says about them.

    Args:
        new (tuple[str, ...]): Not in the baseline.
        known (tuple[str, ...]): In the baseline, too.
        unknown (tuple[str, ...]): The baseline has no data to compare with.
    """

    new: tuple[str, ...] = ()
    known: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class RevisionChange:
    """
    A repository with another commit than in the baseline.

    Args:
        repository (str): Address of the repository.
        before (str | None): Commit in the baseline, None if it wasn't used there.
        after (str | None): Commit in the failed build, None if it isn't used there.
    """

    repository: str
    before: str | None
    after: str | None


@dataclass(frozen=True)
class BuildComparison:
    """
    Differences between a failed build and its baseline.

    It lists facts only. A changed revision doesn't mean that the change caused
    the failure.

    Args:
        failed (BuildEvidence): The failed build.
        baseline (BuildEvidence | None): The successful build, if there is one.
        failed_tests (Findings): Failed tests of the failed build.
        error_lines (Findings): Error lines of the failed build.
        changed_revisions (tuple[RevisionChange, ...] | None): Repositories with
            another commit, None if the commits of a build aren't known.
        missing (tuple[str, ...]): Data that was not available, in words.
    """

    failed: BuildEvidence
    baseline: BuildEvidence | None
    failed_tests: Findings
    error_lines: Findings
    changed_revisions: tuple[RevisionChange, ...] | None
    missing: tuple[str, ...]


def compare_builds(
    failed: BuildEvidence,
    baseline: BuildEvidence | None,
    no_baseline_reason: str = "no earlier successful build",
) -> BuildComparison:
    """
    Compare a failed build with an earlier successful build of the same job.

    Args:
        failed (BuildEvidence): The failed build.
        baseline (BuildEvidence | None): The successful build. Without one, the
            findings of the failed build are returned as unknown.
        no_baseline_reason (str): Why there is no baseline, for example because
            the build was deleted.

    Returns:
        BuildComparison: What is new, known and missing.

    Raises:
        ValueError: If the baseline is a build of another job or branch, or not
            older than the failed build.
    """
    if baseline and (baseline.job != failed.job or baseline.number >= failed.number):
        raise ValueError("The baseline must be an earlier build of the same job.")

    missing = _get_missing_data(failed)
    missing += _get_missing_data(baseline) if baseline else [no_baseline_reason]

    return BuildComparison(
        failed=failed,
        baseline=baseline,
        failed_tests=_sort_findings(
            failed.failed_tests, baseline.failed_tests if baseline else None),
        error_lines=_sort_findings(
            failed.error_lines, baseline.error_lines if baseline else None, _get_signature),
        changed_revisions=_get_changed_revisions(
            failed.revisions, baseline.revisions if baseline else None),
        missing=tuple(missing),
    )


def _get_signature(line: str) -> str:
    """
    Reduce a log line to the text that stays the same from build to build.

    Args:
        line (str): Log line.

    Returns:
        str: The line with placeholders for times, durations and IDs.
    """
    for placeholder, pattern in VARIABLE_PARTS:
        line = pattern.sub(placeholder, line)
    return " ".join(line.split())


def _sort_findings(
    findings: Iterable[str] | None,
    baseline_findings: Iterable[str] | None,
    get_key: Callable[[str], str] = str,
) -> Findings:
    """
    Sort findings by whether the baseline has them, too. Repeated ones count once.

    Args:
        findings (Iterable[str] | None): Findings in the failed build.
        baseline_findings (Iterable[str] | None): Findings in the baseline.
        get_key (Callable[[str], str]): Returns the part of a finding to compare.

    Returns:
        Findings: The findings in their original order.
    """
    unique: dict[str, str] = {}
    for finding in findings or ():
        unique.setdefault(get_key(finding), finding)

    if baseline_findings is None:
        return Findings(unknown=tuple(unique.values()))

    baseline_keys = {get_key(finding) for finding in baseline_findings}
    return Findings(
        new=tuple(text for key, text in unique.items() if key not in baseline_keys),
        known=tuple(text for key, text in unique.items() if key in baseline_keys),
    )


def _get_changed_revisions(
    revisions: Mapping[str, str] | None,
    baseline_revisions: Mapping[str, str] | None,
) -> tuple[RevisionChange, ...] | None:
    """
    List the repositories that have another commit than in the baseline.

    Args:
        revisions (Mapping[str, str] | None): Commits of the failed build.
        baseline_revisions (Mapping[str, str] | None): Commits of the baseline.

    Returns:
        tuple[RevisionChange, ...] | None: Changes sorted by repository, or None
            if the commits of one build aren't known.
    """
    if revisions is None or baseline_revisions is None:
        return None

    return tuple(
        RevisionChange(repository, baseline_revisions.get(repository), revisions.get(repository))
        for repository in sorted(revisions.keys() | baseline_revisions.keys())
        if revisions.get(repository) != baseline_revisions.get(repository)
    )


def _get_missing_data(build: BuildEvidence) -> list[str]:
    """
    Name the data of a build that was not available.

    Args:
        build (BuildEvidence): The build.

    Returns:
        list[str]: One entry for each missing kind of data.
    """
    data = {
        "revision": build.revisions,
        "test report": build.failed_tests,
        "log": build.error_lines,
    }
    return [f"{build.job} #{build.number}: no {name}" for name, value in data.items()
            if value is None]
