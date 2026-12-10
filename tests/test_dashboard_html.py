"""Static guards for dashboard.html that the API contract tests cannot see."""
import re
from pathlib import Path

import pytest

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard.html"

MINIMUM_PATCHED_MAPLIBRE = {5: (5, 24, 1), 6: (6, 4, 1)}


def attribute(tag, name):
    match = re.search(rf'\b{name}="([^"]*)"', tag)
    return match.group(1) if match else None


def tags_with_class(html, element, class_name):
    return [
        tag
        for tag in re.findall(rf"<{element}\b[^>]*>", html)
        if class_name in (attribute(tag, "class") or "").split()
    ]


@pytest.fixture(scope="module")
def html():
    return DASHBOARD.read_text(encoding="utf-8")


def test_every_tab_button_has_a_tab_panel(html):
    """The tab switcher only reveals elements with the tab-panel class and a tab-<name> id."""
    buttons = {attribute(tag, "data-tab") for tag in tags_with_class(html, "button", "tab-btn")}
    panels = {attribute(tag, "id") for tag in tags_with_class(html, "div", "tab-panel")}
    assert buttons, "no tab buttons found"
    missing = sorted(name for name in buttons if f"tab-{name}" not in panels)
    assert not missing, f"tab buttons without a tab-panel: {missing}"


def test_maplibre_is_pinned_to_a_patched_release(html):
    """CVE-2026-85061 affects maplibre-gl before 5.24.1, and before 6.4.1 on the 6.x line."""
    pins = set(re.findall(r"maplibre-gl@(\d+)\.(\d+)\.(\d+)/", html))
    assert pins, "maplibre-gl is not loaded from a pinned version"
    for pin in pins:
        version = tuple(int(part) for part in pin)
        minimum = MINIMUM_PATCHED_MAPLIBRE.get(version[0], (99, 0, 0))
        label = ".".join(map(str, version))
        assert version[0] > 6 or version >= minimum, f"maplibre-gl {label} is not patched (need 5.24.1+ or 6.4.1+)"
