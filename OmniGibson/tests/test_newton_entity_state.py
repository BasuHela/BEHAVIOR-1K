"""The simulation state contract works without a stage, simulator or scene paths."""

import pytest
import torch as th

import omnigibson as og
from omnigibson.entities.state import EntityState
from omnigibson.utils.python_utils import Serializable


class _Counter(EntityState):
    def _initialize(self):
        assert not self.initialized
        self.value = th.arange(self._load_config["width"])

    def _dump_state(self):
        assert self.initialized
        return {"value": self.value.clone()}

    def serialize(self, state):
        return state["value"]

    def deserialize(self, state):
        return {"value": state.clone()}, self.state_size

    def _load_state(self, state):
        self.value.copy_(state["value"])


def test_state_lifetime_without_simulator(monkeypatch):
    monkeypatch.setattr(og, "sim", None)
    entity = _Counter(name="probe", load_config={"width": 5})
    assert isinstance(entity, Serializable)
    assert not entity.loaded and not entity.initialized
    with pytest.raises(AssertionError, match="Scene"):
        _ = entity.scene
    entity._scene = None
    entity._loaded = True
    entity.initialize()
    assert entity.initialized and entity.loaded and entity.scene is None
    assert entity.state_size == 5
    saved = entity.dump_state(serialized=True)
    entity.value.zero_()
    entity.load_state(saved, serialized=True)
    assert th.equal(entity.value, th.arange(5))
    with pytest.raises(AssertionError, match="Already initialized"):
        entity.initialize()
