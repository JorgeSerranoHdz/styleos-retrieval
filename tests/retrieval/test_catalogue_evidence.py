from styleos.retrieval.catalogue_evidence import combine, inventory_index, proposals


def test_scoped_style_and_exact_trace():
    body = (
        "People wear denim jackets and flannel shirts. They never wear leather boots."
    )

    def lookup(term):
        matches = (
            [{"description": body, "title": "Example"}] if term == "Example" else []
        )
        return {"source": "snapshot", "matches": matches}

    index = inventory_index(
        [
            {"canonical_id": str(i), "product_name": name, "product_type_name": kind}
            for i, (name, kind) in enumerate(
                [
                    ("Denim jacket", "Jacket"),
                    ("Flannel shirt", "Shirt"),
                    ("Leather boots", "Boots"),
                ]
            )
        ]
    )
    result = proposals("ideas", "Quiero un look Example.", lookup, index)
    assert [r["quote"] for r in result] == ["denim jackets", "flannel shirts"]
    assert all(body[r["start"] : r["end"]] == r["quote"] for r in result)
    assert combine(["4", "1", "2", "3"], result) == ["0", "1", "4", "2"]
    for mode, query in [
        ("item", "Example"),
        ("ideas", "Example without leather"),
        ("ideas", "Examples"),
    ]:
        assert combine(["3", "2"], proposals(mode, query, lookup, index)) == ["3", "2"]
