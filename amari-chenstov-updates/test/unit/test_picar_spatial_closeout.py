import copy
import pytest

from numerical_experiment.picar_spatial_closeout import preserved_history, inspect


def test_history_check_allows_only_new_fix9_cells():
    history = {"cells": [{"source": "kept", "metadata": {}}], "metadata": {"kernel": "unchanged"}}
    current = copy.deepcopy(history)
    current["cells"].append({"source": "new", "metadata": {"plan19_phase3_fix9": True}})
    assert preserved_history(history, current) == 1
    current["cells"][0]["source"] = "changed"
    with pytest.raises(ValueError, match="historical"):
        preserved_history(history, current)


def test_incomplete_campaign_is_not_a_completion_proof(tmp_path):
    with pytest.raises(ValueError, match="not complete"):
        inspect(tmp_path/"run", tmp_path, tmp_path/"results.ipynb")
