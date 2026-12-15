"""Cost templates must not silently change when a face cost becomes typed."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.card_cost_template_derivation import validate_derivation


def test_retain_original_templates_and_exclude_the_new_stamina_cost():
    root = Path(__file__).resolve().parents[1] / "assets/resource/base/model/embedding/arena_card_cost_reference"
    manifest = json.loads((root / "manifest.json").read_bytes())
    with np.load(root / manifest["gallery"]["path"], allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    provenance = manifest["source"]["template_derivation"]
    assert provenance["removed_generic_ids"] == [47]
    assert 47 not in arrays["generic_card_ids"] and len(arrays["generic_card_ids"]) == 53
    validate_derivation(manifest, arrays)
    provenance["removed_generic_ids"] = [48]
    with pytest.raises(ValueError, match="unverified cost row removal"):
        validate_derivation(manifest, arrays)
    provenance["removed_generic_ids"] = [47]
    arrays["generic_card_ids"][0] += 1
    with pytest.raises(ValueError, match="frozen cost rows"):
        validate_derivation(manifest, arrays)
