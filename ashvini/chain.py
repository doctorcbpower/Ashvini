"""
The process chain: physical processes applied one after another, in a loop.

A time integrator decides how time advances (a step on the merger-tree grid, a substep between supernovae, one explosion). What
happens in that interval is an ordered list of named processes, a `Chain`. Each process reads and writes a `Frame`, the quantities
of the interval (reservoir masses, rates, the halo's mass and redshift). The integrators build their chains from the same
components (star formation law, wind model, chemistry, black hole), and the chain is the same object in both:

    integrator = GridIntegrator(cfg)
    chain = integrator.build_chain(cosmic_time, n_halos)
    chain.names                                   # ['rates', 'black_hole', 'supernova_delay', 'gas_and_stars', 'metals', 'dust', 'floors']
    chain.replace("black_hole", MyBlackHole())    # swap one piece of physics
    chain.insert_after("gas_and_stars", MyProcess())

or, without building the chain yourself, give the integrator a function that edits each chain it builds:

    integrator.edit_chain = lambda chain: chain.remove("dust")

A process is any callable with a ``name`` that takes the frame; subclass `Process` to get the name and the `describe` text for free.
A process can end the interval early by setting ``frame.stop = True`` (a threshold that finds no star formation has nothing left to
do); the processes after it are skipped.

The order is the model's operator splitting, so it is part of the result: ``chain.describe()`` prints it, and the run record
(paper_drivers.hzbh.manifest) should store ``chain.names`` next to the configuration.
"""
from __future__ import annotations


class Frame:
    """
    The quantities of one interval, as attributes. A process reads what earlier processes left and sets what later ones need;
    which attributes each integrator provides is listed in the docstring of its ``build_chain``. ``stop`` ends the chain early.
    """

    def __init__(self, **fields):
        self.stop = False
        self.__dict__.update(fields)

    def __repr__(self):
        keys = ", ".join(sorted(k for k in self.__dict__ if not k.startswith("_")))
        return f"Frame({keys})"


class Process:
    """One physical process. Subclasses set ``name`` and implement ``__call__(frame)``; the docstring says what it does."""

    name = "process"

    def __call__(self, frame: Frame) -> None:
        raise NotImplementedError

    def describe(self) -> str:
        doc = (self.__doc__ or type(self).__name__).strip().splitlines()
        return doc[0] if doc else ""


class Chain:
    """An ordered list of processes, run in turn on a frame."""

    def __init__(self, processes=()):
        self._processes = []
        for p in processes:
            self._check(p)
            self._processes.append(p)
        self._require_unique()

    # --- running ---------------------------------------------------------------------------------

    def __call__(self, frame: Frame) -> Frame:
        frame.stop = False
        for process in self._processes:
            process(frame)
            if frame.stop:
                break
        return frame

    # --- reading ---------------------------------------------------------------------------------

    @property
    def names(self):
        return [p.name for p in self._processes]

    def __iter__(self):
        return iter(self._processes)

    def __len__(self):
        return len(self._processes)

    def __getitem__(self, name):
        return self._processes[self._index(name)]

    def __contains__(self, name):
        return name in self.names

    def describe(self) -> str:
        """The order of the processes, one per line, with the first line of each one's docstring."""
        width = max((len(n) for n in self.names), default=0)
        return "\n".join(f"{i + 1:2d}. {p.name:<{width}}  {p.describe() if hasattr(p, 'describe') else ''}"
                         for i, p in enumerate(self._processes))

    # --- editing ---------------------------------------------------------------------------------

    def replace(self, name, process):
        self._check(process)
        self._processes[self._index(name)] = process
        self._require_unique()
        return self

    def insert_before(self, name, process):
        self._check(process)
        self._processes.insert(self._index(name), process)
        self._require_unique()
        return self

    def insert_after(self, name, process):
        self._check(process)
        self._processes.insert(self._index(name) + 1, process)
        self._require_unique()
        return self

    def remove(self, name):
        del self._processes[self._index(name)]
        return self

    # --- internals -------------------------------------------------------------------------------

    def _index(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no process called {name!r} in the chain; it has {self.names}") from None

    @staticmethod
    def _check(process):
        if not callable(process) or not isinstance(getattr(process, "name", None), str):
            raise TypeError("a process must be callable and have a string attribute `name`")

    def _require_unique(self):
        names = self.names
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"process names in a chain must be unique; repeated: {dup}")

    def __repr__(self):
        return f"Chain({self.names})"
