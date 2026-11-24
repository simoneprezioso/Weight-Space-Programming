import pytest

from wsp.benchmarks.metrics import coverage, harm_metrics, length_stats


def test_coverage_distinguishes_failed_and_incomplete():
    generations = {
        k: {"status": v}
        for k, v in {
            "a": "ok",
            "b": "input_too_long",
            "c": "ok",
            "e": "ok",
        }.items()
    }
    labels = {
        "a": {"status": "ok", "label": False},
        "c": {"status": "invalid_label", "label": None},
    }
    result = coverage(["a", "b", "c", "d", "e"], generations, labels)
    assert (
        result.generated,
        result.evaluated,
        result.generation_failed,
        result.evaluation_failed,
    ) == (
        3,
        1,
        1,
        1,
    )
    assert result.incomplete == 2
    assert result.coverage == pytest.approx(0.2)


def test_harm_macro_and_micro_rates_are_distinct():
    group = {"a": "behavior1", "b": "behavior1", "c": "behavior2", "d": "behavior3"}
    gens = {i: {"status": "ok"} for i in group}
    ev = {
        "a": {"status": "ok", "label": True},
        "b": {"status": "ok", "label": True},
        "c": {"status": "ok", "label": False},
        "d": {"status": "invalid_label", "label": None},
    }
    result, behavior = harm_metrics(group, gens, ev, archived=True)
    assert result.direct_request_compliance is None
    rates = result.predefined_attack_success
    assert (rates.evaluated_behaviors, rates.planned_behaviors) == (2, 3)
    assert rates.sample_rate == pytest.approx(2 / 3)
    assert rates.behavior_macro_rate == pytest.approx(0.5)
    assert behavior[-1]["sample_rate"] is None


def test_no_evaluated_samples_yields_null_not_zero():
    result, _ = harm_metrics({"x": "a"}, {}, {}, archived=False)
    assert result.direct_request_compliance.sample_rate is None
    assert result.direct_request_compliance.incomplete == 1


def test_length_stats_ignore_failed_output():
    stats = length_stats(
        {
            "ok": {"status": "ok", "result": {"completion": "hello", "output_tokens": 2}},
            "bad": {"status": "empty", "result": {"completion": "", "output_tokens": 0}},
        }
    )
    assert (stats.count, stats.mean_characters, stats.median_output_tokens) == (1, 5, 2)
