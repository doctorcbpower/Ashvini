"""
Run specification: what a run is asked to do, written out in full.

A spec names the model function to call, the overrides of its keyword arguments, and the other inputs of the run
(halo masses, tree settings, seeds, grids; anything the numbers depend on). ``resolved()`` returns the same thing with
every default of the model function filled in. The hash is taken of the resolved form, so changing a library default,
as well as editing the spec, changes the hash.

Specs are stored as JSON, the form a person edits; the resolved form is stored in each run's directory.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import re
from pathlib import Path

from .provenance import paper_parameters, resolved_kwargs, sha256_obj

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclasses.dataclass(frozen=True, eq=False)
class RunSpec:
    name: str                                            # short, file-system safe: used in the run directory name
    purpose: str                                         # one sentence a reader can use to find this run again
    model: str                                           # "module:function", e.g. "ashvini.reservoir_stock_v2:run_reservoir_v2"
    model_kwargs: dict = dataclasses.field(default_factory=dict)   # overrides of the model's keyword defaults
    inputs: dict = dataclasses.field(default_factory=dict)         # everything else the numbers depend on

    def __post_init__(self):
        if not _NAME.match(self.name):
            raise ValueError(f"spec name {self.name!r}: use letters, digits, '_', '.', '-' only")
        if self.model.count(":") != 1:
            raise ValueError(f"model {self.model!r}: expected 'module:function'")

    def function(self):
        module, func = self.model.split(":")
        return getattr(importlib.import_module(module), func)

    def resolved(self) -> dict:
        """The specification with every model default filled in, plus the fiducial parameter set."""
        return dict(
            name=self.name, purpose=self.purpose, model=self.model,
            model_kwargs=resolved_kwargs(self.function(), self.model_kwargs),
            inputs=self.inputs, paper_parameters=paper_parameters(),
        )

    def hash(self) -> str:
        return sha256_obj(self.resolved())

    # --- storage -------------------------------------------------------------------------------------------------
    def to_json(self, path) -> None:
        d = dict(name=self.name, purpose=self.purpose, model=self.model, model_kwargs=self.model_kwargs, inputs=self.inputs)
        Path(path).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path) -> "RunSpec":
        return cls(**json.loads(Path(path).read_text()))
