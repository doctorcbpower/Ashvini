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

from .provenance import fiducial_parameters, resolved_kwargs, sha256_obj

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclasses.dataclass(frozen=True, eq=False)
class RunSpec:
    name: str                                            # short, file-system safe: used in the run directory name
    purpose: str                                         # one sentence a reader can use to find this run again
    model: str                                           # "module:function", e.g. "ashvini.models.nuclear_reservoir:run"
    model_kwargs: dict = dataclasses.field(default_factory=dict)   # overrides of the model's keyword defaults
    inputs: dict = dataclasses.field(default_factory=dict)         # everything else the numbers depend on
    analysis: str | None = None                          # optional "module:function" run around the model, e.g. critical_seed_v2
    analysis_kwargs: dict = dataclasses.field(default_factory=dict)   # overrides of its named keyword arguments

    def __post_init__(self):
        if not _NAME.match(self.name):
            raise ValueError(f"spec name {self.name!r}: use letters, digits, '_', '.', '-' only")
        for label, path in (("model", self.model), ("analysis", self.analysis)):
            if path is not None and path.count(":") != 1:
                raise ValueError(f"{label} {path!r}: expected 'module:function'")

    @staticmethod
    def _load(path: str):
        module, func = path.split(":")
        return getattr(importlib.import_module(module), func)

    def function(self):
        return self._load(self.model)

    def analysis_function(self):
        return self._load(self.analysis)

    def resolved(self) -> dict:
        """The specification with every model default filled in, plus the fiducial parameter set."""
        d = dict(
            name=self.name, purpose=self.purpose, model=self.model,
            model_kwargs=resolved_kwargs(self.function(), self.model_kwargs),
            inputs=self.inputs, fiducial_parameters=fiducial_parameters(),
        )
        if self.analysis:
            # Only the analysis function's own named keywords are resolved here. Its **kwargs are the model's keywords,
            # which are already resolved above.
            d["analysis"] = self.analysis
            d["analysis_kwargs"] = resolved_kwargs(self.analysis_function(), self.analysis_kwargs)
        return d

    def hash(self) -> str:
        return sha256_obj(self.resolved())

    # --- storage -------------------------------------------------------------------------------------------------
    def to_json(self, path) -> None:
        d = dict(name=self.name, purpose=self.purpose, model=self.model, model_kwargs=self.model_kwargs, inputs=self.inputs,
                 analysis=self.analysis, analysis_kwargs=self.analysis_kwargs)
        Path(path).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path) -> "RunSpec":
        return cls(**json.loads(Path(path).read_text()))
