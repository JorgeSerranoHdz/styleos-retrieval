"""Research acquisition runs offline with injected API responses."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
probe = importlib.import_module("probe_cultural_sources")


def test_acquisition_requires_corroboration_and_preserves_original():
    query = "Show me clothes inspired by the Lantern Circle"

    def fixture(endpoint, params):
        if endpoint == probe.EDITORIAL:
            assert params["search"] == "lantern circle"
            return [
                {
                    "title": {"rendered": "The Lantern Circle"},
                    "link": "https://example.test/article",
                    "modified_gmt": "yesterday",
                    "content": {
                        "rendered": "<p>Its participants are frequently photographed in long cotton coats.</p>"
                    },
                }
            ]
        if params["action"] == "query":
            assert params["gsrsearch"] == "lantern circle fashion"
            return {
                "query": {
                    "pages": [{"lastrevid": 17, "index": 1, "title": "Lantern Circle"}]
                }
            }
        assert params["oldid"] == 17
        return {
            "parse": {
                "text": "<p>Observers associate the group with brightly painted coats.<sup>citation</sup></p>"
            }
        }

    result = probe.propose_reference(query, ["coat", "shirt"], fixture)
    assert result["status"] == "candidate" and result["query"] == query
    assert result["reference"]["shared_catalog_terms"] == ["coat"]
    assert all("citation" not in s["passage"] for s in result["reference"]["sources"])


def test_missing_or_unreachable_sources_do_not_generate_a_reference():
    def empty(endpoint, params):
        return [] if endpoint == probe.EDITORIAL else {}

    result = probe.propose_reference("A novel movement", ["coat"], empty)
    assert result["status"] == "insufficient" and result["reference"] is None

    def offline(endpoint, params):
        raise TimeoutError("network timeout")

    result = probe.propose_reference("A novel movement", ["coat"], offline)
    assert result["status"] == "incomplete" and result["reference"] is None


def test_different_topic_cannot_supply_garment_support():
    assert not probe.choose_passage(
        "Unrelated group",
        ["This entirely different group wears embroidered velvet coats."],
        ["lantern"],
        ["coat"],
    )
