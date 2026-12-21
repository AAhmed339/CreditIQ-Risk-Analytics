"""Integration tests that use the trained artifact; skipped if the pipeline has not run."""

import pytest

from creditiq.config import PATHS

pytestmark = pytest.mark.skipif(not PATHS.model_file.exists(), reason="run scripts/run_pipeline.py first")


@pytest.fixture(scope="module")
def artifact():
    from creditiq.scoring import load_model

    return load_model()


def test_risk_ordering_of_presets(artifact):
    from presets import PRESETS

    from creditiq.scoring import Applicant, score

    def run(key):
        p = PRESETS[key]
        return score(artifact, Applicant(p["limit"], p["education"], tuple(p["status"]), tuple(p["bill"]),
                                         tuple(p["pay"])))

    good, late = run("preset_good"), run("preset_late")
    assert 0 <= good["pd"] < late["pd"] <= 1
    assert good["tier"] in {"Low", "Medium"}
    assert len(late["drivers"]) == 6


@pytest.mark.parametrize("field, value", [("limit_bal", 0), ("education", 7), ("pay_status", (10,) * 6),
                                          ("pay_amt", (-1,) * 6), ("bill_amt", (1.0,) * 5)])
def test_invalid_inputs_rejected(artifact, field, value):
    from creditiq.scoring import Applicant, InvalidApplicantError, score

    base = dict(limit_bal=50_000, education=2, pay_status=(0,) * 6, bill_amt=(1_000.0,) * 6, pay_amt=(100.0,) * 6)
    base[field] = value
    with pytest.raises(InvalidApplicantError):
        score(artifact, Applicant(**base))


def test_artifact_excludes_protected_attributes(artifact):
    used = set(artifact["numeric_features"]) | set(artifact["categorical_features"])
    assert not used & {"sex", "marriage", "age"}


def test_i18n_keys_match():
    from i18n import STRINGS, TIER_LABELS

    assert STRINGS["ar"].keys() == STRINGS["en"].keys()
    assert TIER_LABELS["ar"].keys() == TIER_LABELS["en"].keys()


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_app_renders_and_scores(lang):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PATHS.reports_dir.parent / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value(lang).run()
    assert not at.exception
    at.sidebar.multiselect[0].set_value(["University"]).run()
    assert not at.exception
    at.button[-1].click().run()  # form submit on the scorer tab
    assert not at.exception
    assert any("%" in m.value for m in at.metric)
    from i18n import STRINGS

    assert any(STRINGS[lang]["reasons_title"] in m.value for m in at.markdown)
