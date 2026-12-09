Backends
~~~~~~~~~~~~~~~~~~~~~~~~~~

Importing ``glass_bbhx`` registers four backends with ``glass_gpubackendtools``: ``glass_bbhx_cpu``,
``glass_bbhx_cuda11x``, ``glass_bbhx_cuda12x`` and ``glass_bbhx_cuda13x``. Each backend combines three
native modules:

- the LISA Analysis Tools native module (``glass_lisatools_backend_<flavor>.pycppdetector``);
- the GPUBackendTools cubic-spline module (``glass_gbt_backend_<flavor>.interp``);
- BBHx's own nanobind module (``glass_bbhx_backend_<flavor>.cbbhx``).

The native modules are imported the first time a backend is loaded, not at
``import glass_bbhx``.

The CPU backend ships with the ``glass_bbhx`` package. The ``glass_bbhx-cuda11x`` and
``glass_bbhx-cuda12x`` plugin wheels add the CUDA backends. A source build with a CUDA toolkit
builds the backend of that toolkit's major version (``cuda11x``, ``cuda12x`` or
``cuda13x``).

Every compute class chooses its backend once, at construction, with ``force_backend``:

- ``"cpu"``, ``"cuda11x"``, ``"cuda12x"`` or ``"cuda13x"``;
- ``"cuda"`` or ``"gpu"``: the first available CUDA flavor;
- a full ``"glass_bbhx_<flavor>"`` name.

The default ``None`` takes the first loadable of ``cuda13x``, ``cuda12x``, ``cuda11x``
and ``cpu``. The exception is :class:`~glass_bbhx.likelihood.NewHeterodynedLikelihood`, which
needs an explicit CUDA backend. There is no per-call backend argument.

Package-level functions
************************

.. autofunction:: glass_bbhx.get_backend

.. autofunction:: glass_bbhx.has_backend

.. autofunction:: glass_bbhx.get_first_backend

Base class of the compute classes
**********************************

.. autoclass:: glass_bbhx.utils.parallelbase.BBHxParallelModule
    :members:
    :show-inheritance:

Backend classes
****************

.. automodule:: glass_bbhx.cutils
    :members:
    :show-inheritance:

Exceptions
***********

.. automodule:: glass_bbhx.utils.exceptions

.. autoexception:: glass_bbhx.utils.exceptions.BBHXException
    :show-inheritance:

.. autoexception:: glass_bbhx.utils.exceptions.CudaException
    :show-inheritance:

.. autoexception:: glass_bbhx.utils.exceptions.CuPyException
    :show-inheritance:

.. autoexception:: glass_bbhx.utils.exceptions.MissingDependency
    :show-inheritance:
