"""Growth recovery must stay within one detail transaction."""

import pytest

from agent.arena_winrate._detail_effect_layout import GrowthObservation


@pytest.mark.parametrize("change", ["none", "reused", "late", "contact", "title", "source"])
def test_growth_needs_new_pixels_and_the_same_source_slot(change):
    first = GrowthObservation(object(), (object(), object()), 1, 1.0, (32, 18, 146, 22))
    second = first._replace(image=object(), captured=1.1, title=(33, 18, 146, 22))
    if change == "reused":
        second = second._replace(image=first.image)
    elif change == "late":
        second = second._replace(captured=first.captured)
    elif change == "contact":
        second = second._replace(contacts=2)
    elif change == "title":
        second = second._replace(title=(32, 80, 146, 22))
    elif change == "source":
        second = second._replace(sources=(object(), first.sources[1]))
    assert second.confirms(first) is (change == "none")
