"""Citation metadata (.zenodo.json, CITATION.cff, README) must agree on authors and the Zenodo DOI."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONCEPT_DOI = "10.5281/zenodo.25310671"  # Zenodo concept DOI: always resolves to the latest version
AUTHORS = [("Gorne", "Iris"), ("Silva", "Pilar"), ("Affonso", "Dalila")]


def test_zenodo_json_is_valid_and_lists_authors_in_order():
    meta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in meta["creators"]]
    assert names == [f"{family}, {given}" for family, given in AUTHORS]
    assert all(c["affiliation"] == "Universidade Federal de Juiz de Fora" for c in meta["creators"])


def test_citation_cff_has_concept_doi_and_same_authors():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["doi"] == CONCEPT_DOI
    assert [(a["family-names"], a["given-names"]) for a in cff["authors"]] == AUTHORS


def test_readme_cites_concept_doi():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"https://doi.org/{CONCEPT_DOI}" in readme
    assert "will be added when the repository is archived" not in readme
