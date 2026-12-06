from nia.observation.claims import check_claim
from nia.web.claims import extract_web_claims
from nia.web.html import WebPage
from nia.web.policy import WebPolicy
from nia.web.prose import extract_prose_claims


def _page(text: str) -> WebPage:
    return WebPage(
        url="https://example.org/article",
        final_url="https://example.org/article",
        title="Example",
        meta={},
        links=[],
        json_ld=[],
        tables=[],
        text_excerpt=text,
        content_type="text/html",
        sha256="a" * 64,
        fetched_at="2026-12-06T00:00:00Z",
    )


def test_prose_sensor_extracts_candidate_numeric_claims():
    page = _page(
        "The speed of sound in air is 343 m/s. "
        "The density of water is 1000 kg/m^3. "
        "Water boils at 100 °C.")
    claims = extract_prose_claims(page)
    extracted = {
        (claim.details["quantity"], claim.object, claim.unit)
        for claim in claims
    }
    assert ("speed of sound in air", 343.0, "m/s") in extracted
    assert ("density of water", 1000.0, "kg/m^3") in extracted
    assert ("Water boils", 100.0, "°C") in extracted
    for claim in claims:
        assert claim.kind == "record"
        assert claim.details["candidate"] is True
        assert claim.details["prose"] is True
        assert claim.confidence == 0.3
        assert claim.source == page.url
        assert claim.sha256 == page.sha256


def test_prose_sensor_ignores_text_without_units():
    claims = extract_prose_claims(_page("Water is wet. The sky is blue."))
    assert claims == []


def test_prose_sensor_respects_the_claim_budget():
    page = _page("Alpha is 1 m. Beta is 2 s. Gamma is 3 kg.")
    claims = extract_prose_claims(page, max_claims=2)
    assert len(claims) == 2


def test_web_claims_include_prose_candidates_but_not_as_knowledge():
    page = _page("The speed of sound in air is 343 m/s.")
    claims = extract_web_claims(page, WebPolicy(max_claims_per_page=20))
    prose = [claim for claim in claims if claim.details.get("prose")]
    assert prose
    result = check_claim(prose[0], {})
    assert result.status == "declared"
    assert "not knowledge" in prose[0].details["note"]


def test_prose_sensor_extracts_relation_claims():
    from nia.web.prose import extract_prose_relations

    page = _page(
        "Pressure increases temperature. Density decreases flow. "
        "Flow increases with pressure.")
    claims = extract_prose_relations(page)
    extracted = {
        (claim.subject, claim.object, claim.details["expected_sign"])
        for claim in claims
    }
    assert ("Pressure", "temperature", "+") in extracted
    assert ("Density", "flow", "-") in extracted
    assert ("pressure", "Flow", "+") in extracted
    for claim in claims:
        assert claim.kind == "relation"
        assert claim.details["candidate"] is True
