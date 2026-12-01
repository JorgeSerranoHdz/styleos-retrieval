import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
publisher = importlib.import_module("publisher_wardrobes")


def test_directory_preserves_editorial_role_boundary():
    film = "https://bamfstyle.com/2020/01/01/example/"
    show = "https://bamfstyle.com/2019/02/02/concert/"
    html = f"""<h2>Fiction</h2><a href="{film}">Film</a>
    <h2>Examples from real life</h2><ul>
    <li><a href="{film}"><strong>Jane Doe</strong> in town</a></li>
    <li><a href="{show}"><strong>Alex Silva</strong> at a concert</a></li></ul>
    <h2>Comments</h2><a href="{show}"><strong>Noise</strong></a>"""
    rows = publisher.directory(html.encode())
    assert [(r["subject"], r["cross_listed"]) for r in rows] == [
        ("Jane Doe", True),
        ("Alex Silva", False),
    ]


def test_multiple_outfit_lists_abstain():
    prefix = b"<h2>Vitals</h2><p>City, 1950</p><h2>How to Get the Look</h2>"
    one = b"<ul><li>Pale blue shirt</li></ul>"
    assert publisher.wardrobe(prefix + one) == (["City, 1950"], ["Pale blue shirt"])
    assert publisher.wardrobe(prefix + one + one) == (["City, 1950"], [])
