"""Tests for the comparison of a failed build with an earlier successful one."""

from dataclasses import replace

import pytest

from api.tools.build_comparison import (
    BuildEvidence,
    Findings,
    RevisionChange,
    compare_builds,
)

REPOSITORY = "https://github.com/example/shop.git"
VOUCHER_TEST = "com.example.shop.CheckoutTest.appliesVoucherOnce"

# Both builds print the first error, only the failed one prints the second.
OLD_ERROR = "[ERROR] Failed to load the plugin cache after 298 ms, downloading it"
NEW_ERROR = "[ERROR] CheckoutTest.appliesVoucherOnce:88 expected: <90.00> but was: <81.00>"

GOOD_BUILD = BuildEvidence(
    job="shop/main",
    number=41,
    url="https://jenkins.example.com/job/shop/job/main/41/",
    revisions={REPOSITORY: "4c1f0a7be21d"},
    failed_tests=(),
    error_lines=("[ERROR] Failed to load the plugin cache after 312 ms, downloading it",),
)
FAILED_BUILD = BuildEvidence(
    job="shop/main",
    number=42,
    url="https://jenkins.example.com/job/shop/job/main/42/",
    revisions={REPOSITORY: "9ab37e5510c6"},
    failed_tests=(VOUCHER_TEST,),
    error_lines=(OLD_ERROR, NEW_ERROR),
)


def test_separates_new_failure_from_shared_error():
    """Report the new test and its error as new, and the error of both builds as known."""
    result = compare_builds(FAILED_BUILD, GOOD_BUILD)

    assert result.failed.url.endswith("/main/42/")
    assert result.baseline.url.endswith("/main/41/")
    assert result.failed_tests == Findings(new=(VOUCHER_TEST,))
    assert result.error_lines == Findings(new=(NEW_ERROR,), known=(OLD_ERROR,))
    assert result.changed_revisions == (
        RevisionChange(REPOSITORY, before="4c1f0a7be21d", after="9ab37e5510c6"),)
    assert not result.missing


@pytest.mark.parametrize("other", [{"number": 43}, {"number": 42}, {"job": "shop/release"}])
def test_rejects_baseline_that_is_not_an_earlier_build_of_the_job(other):
    """Never compare with a newer build, the same build, or a build of another branch."""
    with pytest.raises(ValueError, match="earlier build of the same job"):
        compare_builds(FAILED_BUILD, replace(GOOD_BUILD, **other))


@pytest.mark.parametrize("field, name", [
    ("failed_tests", "test report"),
    ("error_lines", "log"),
])
def test_findings_are_unknown_if_the_baseline_has_no_data(field, name):
    """Don't call a finding new if there is nothing to compare it with."""
    result = compare_builds(FAILED_BUILD, replace(GOOD_BUILD, **{field: None}))

    assert getattr(result, field) == Findings(unknown=getattr(FAILED_BUILD, field))
    assert result.missing == (f"shop/main #41: no {name}",)


@pytest.mark.parametrize("report, missing", [
    (None, ("shop/main #42: no test report",)),
    ((), ()),
])
def test_missing_test_report_is_not_an_empty_one(report, missing):
    """Without failed tests, tell whether the build had none or has no report."""
    result = compare_builds(replace(FAILED_BUILD, failed_tests=report), GOOD_BUILD)

    assert result.failed_tests == Findings()
    assert result.missing == missing


def test_failed_build_without_data():
    """Name everything that is missing, and still compare the rest."""
    result = compare_builds(
        replace(FAILED_BUILD, failed_tests=None, revisions=None), GOOD_BUILD)

    assert result.changed_revisions is None
    assert result.error_lines.new == (NEW_ERROR,)
    assert result.missing == ("shop/main #42: no revision", "shop/main #42: no test report")


def test_single_build_works_without_baseline():
    """Return the findings of the failed build, and the reason why there is no baseline."""
    result = compare_builds(FAILED_BUILD, None, "shop/main #41 was deleted")

    assert result.baseline is None
    assert result.failed_tests == Findings(unknown=(VOUCHER_TEST,))
    assert result.error_lines == Findings(unknown=(OLD_ERROR, NEW_ERROR))
    assert result.changed_revisions is None
    assert result.missing == ("shop/main #41 was deleted",)


@pytest.mark.parametrize("before, after", [
    ("09:14:10  [ERROR] pool is empty", "07:20:19  [ERROR] pool is empty"),
    ("[ERROR] Request timed out after 3012 ms", "[ERROR] Request timed out after 2990 ms"),
    ("[ERROR] Tests run: 9, Time elapsed: 0.344 s", "[ERROR] Tests run: 9, Time elapsed: 1.02 s"),
    ("[ERROR] /ws@tmp/durable-1a2b3c4d/script.sh", "[ERROR] /ws@tmp/durable-9f8e7d6c/script.sh"),
    ("[ERROR] example.Pool@5e91993f is closed", "[ERROR] example.Pool@1c20c684 is closed"),
    ("[ERROR] Upload 3f2b8c1e-7d4a-4e0b-9b1d-2a6f0c5e8d7a failed",
     "[ERROR] Upload 00aa8c1e-7d4a-4e0b-9b1d-2a6f0c5e8d7b failed"),
])
def test_same_error_with_other_time_or_id_is_known(before, after):
    """Ignore the parts of a line that differ in every build."""
    result = compare_builds(
        replace(FAILED_BUILD, error_lines=(after,)), replace(GOOD_BUILD, error_lines=(before,)))

    assert result.error_lines == Findings(known=(after,))


@pytest.mark.parametrize("before, after", [
    ("[ERROR] The server returned 404", "[ERROR] The server returned 500"),
    ("ERROR: script returned exit code 1", "ERROR: script returned exit code 137"),
    ("[ERROR] Could not find example:api:1.4.2", "[ERROR] Could not find example:api:1.4.3"),
    ("[ERROR] Tests run: 9, Failures: 1", "[ERROR] Tests run: 9, Failures: 2"),
    ("[ERROR] Java 17 is required", "[ERROR] Java 21 is required"),
])
def test_error_with_another_number_is_new(before, after):
    """A number can be the reason of the failure, so it is never ignored."""
    result = compare_builds(
        replace(FAILED_BUILD, error_lines=(after,)), replace(GOOD_BUILD, error_lines=(before,)))

    assert result.error_lines == Findings(new=(after,))


def test_repeated_error_is_reported_once():
    """Keep the first of several lines that only differ in their time."""
    lines = tuple(f"07:20:{second} [ERROR] Connection lost" for second in range(10, 60))

    result = compare_builds(replace(FAILED_BUILD, error_lines=lines), GOOD_BUILD)

    assert result.error_lines == Findings(new=(lines[0],))


def test_changed_revision_is_not_a_finding():
    """List a new commit, but don't derive anything from it."""
    same_errors = replace(
        FAILED_BUILD, failed_tests=(), error_lines=GOOD_BUILD.error_lines)

    result = compare_builds(same_errors, GOOD_BUILD)

    assert len(result.changed_revisions) == 1
    assert not result.failed_tests.new
    assert not result.error_lines.new


def test_revisions_of_several_repositories():
    """List only the repositories that changed, also added and removed ones."""
    before = {"app": "a1", "library": "b1", "old-tools": "c1"}
    after = {"library": "b1", "new-tools": "d1", "app": "a2"}

    result = compare_builds(
        replace(FAILED_BUILD, revisions=after), replace(GOOD_BUILD, revisions=before))

    assert result.changed_revisions == (
        RevisionChange("app", "a1", "a2"),
        RevisionChange("new-tools", None, "d1"),
        RevisionChange("old-tools", "c1", None),
    )
