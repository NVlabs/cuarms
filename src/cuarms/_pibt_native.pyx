# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Native N=3/N=4 PIBT recursion over an immutable collision-table buffer.

The Python dispatcher admits only canonical inputs. ``try_run`` still validates
those inputs so direct callers cannot cross the GIL-free boundary unsafely.
"""
from cpython.buffer cimport Py_buffer, PyBUF_SIMPLE
from cpython.buffer cimport PyBuffer_Release, PyObject_GetBuffer
from cpython.float cimport PyFloat_AsDouble, PyFloat_Check
from cpython.list cimport PyList_Check
from cpython.long cimport PyLong_AsSsize_t, PyLong_CheckExact
from cpython.tuple cimport PyTuple_Check
from libc.limits cimport INT_MAX
from libc.math cimport isfinite


cdef struct RoundSpec:
    int num_agents
    Py_ssize_t width
    int counts[4]


cdef inline bint _is_sequence(object value):
    return PyList_Check(value) or PyTuple_Check(value)


cdef inline bint _collides(
    const unsigned char* blocked,
    RoundSpec* spec,
    int agent,
    int other,
    int candidate,
    int other_candidate,
) noexcept nogil:
    cdef Py_ssize_t index = (
        ((agent * spec.num_agents + other) * spec.width + candidate)
        * spec.width
        + other_candidate
    )
    return blocked[index] != 0


cdef inline bint _any_against(
    const unsigned char* blocked,
    RoundSpec* spec,
    int agent,
    int other,
    int candidate,
) noexcept nogil:
    cdef int other_candidate
    for other_candidate in range(spec.counts[other]):
        if _collides(blocked, spec, agent, other, candidate, other_candidate):
            return True
    return False


cdef inline bint _conflicts_committed(
    const unsigned char* blocked,
    RoundSpec* spec,
    int* committed,
    int agent,
    int candidate,
) noexcept nogil:
    cdef int other
    for other in range(spec.num_agents):
        if other != agent and committed[other] >= 0 and _collides(
            blocked, spec, agent, other, candidate, committed[other]
        ):
            return True
    return False


cdef bint _commit(
    const unsigned char* blocked,
    RoundSpec* spec,
    double* priorities,
    int* committed,
    unsigned int* open_mask,
    int agent,
) noexcept nogil:
    cdef int snapshot[4]
    cdef int inheritance_order[4]
    cdef unsigned int snapshot_mask
    cdef int candidate, count = 0, index, other, previous
    cdef bint success

    open_mask[0] &= ~(<unsigned int>1 << agent)
    snapshot_mask = open_mask[0]
    for index in range(spec.num_agents):
        snapshot[index] = committed[index]

    for other in range(spec.num_agents):
        if not (open_mask[0] & (<unsigned int>1 << other)):
            continue
        index = count
        while index > 0:
            previous = inheritance_order[index - 1]
            if priorities[previous] >= priorities[other]:
                break
            inheritance_order[index] = previous
            index -= 1
        inheritance_order[index] = other
        count += 1

    for candidate in range(spec.counts[agent]):
        if _conflicts_committed(blocked, spec, committed, agent, candidate):
            continue
        committed[agent] = candidate
        success = True
        for index in range(count):
            other = inheritance_order[index]
            if committed[other] >= 0:
                continue
            if not (open_mask[0] & (<unsigned int>1 << other)):
                continue
            if not _any_against(blocked, spec, agent, other, candidate):
                continue
            if not _commit(
                blocked, spec, priorities, committed, open_mask, other,
            ):
                success = False
                break
        if success:
            return True
        for index in range(spec.num_agents):
            committed[index] = snapshot[index]
        open_mask[0] = snapshot_mask
    open_mask[0] |= <unsigned int>1 << agent
    return False


cdef class RoundEngine:
    cdef Py_buffer _view
    cdef bint _has_view
    cdef RoundSpec _spec

    def __cinit__(self, object blocked, object counts, Py_ssize_t width):
        cdef Py_ssize_t cells, count, num_agents_size
        cdef int index, num_agents
        cdef object item
        num_agents_size = len(counts)
        if num_agents_size not in (3, 4) or width < 0:
            raise ValueError("native PIBT shape is invalid")
        num_agents = <int>num_agents_size
        self._has_view = False
        self._spec.num_agents = num_agents
        self._spec.width = width
        if PyObject_GetBuffer(blocked, &self._view, PyBUF_SIMPLE) < 0:
            raise BufferError("PIBT collision table does not export a flat buffer")
        self._has_view = True
        cells = self._view.len
        if width == 0:
            if cells != 0:
                raise ValueError("PIBT collision buffer has the wrong byte length")
        elif cells % width != 0 or (cells // width) % width != 0:
            raise ValueError("PIBT collision buffer has the wrong byte length")
        elif cells // width // width != num_agents * num_agents:
            raise ValueError("PIBT collision buffer has the wrong byte length")
        for index in range(num_agents):
            item = counts[index]
            if not PyLong_CheckExact(item):
                raise ValueError("PIBT candidate count is invalid")
            count = PyLong_AsSsize_t(item)
            if count < 0 or count > width or count > INT_MAX:
                raise ValueError("PIBT candidate count is invalid")
            self._spec.counts[index] = <int>count

    def __dealloc__(self):
        if self._has_view:
            PyBuffer_Release(&self._view)

    cpdef int try_run(
        self,
        object order,
        object priorities,
        object prefill_agents,
        object prefill_cands,
        object output,
    ):
        """Return native success/failure as 1/0, or -1 for Python fallback."""
        cdef int local_order[4]
        cdef double local_priorities[4]
        cdef int local_committed[4]
        cdef unsigned int open_mask, seen
        cdef Py_ssize_t prefill_count, value
        cdef int n = self._spec.num_agents
        cdef int index, agent, candidate, other
        cdef object item
        cdef bint success = True
        if not (_is_sequence(order) and _is_sequence(priorities)):
            return -1
        if not (_is_sequence(prefill_agents) and _is_sequence(prefill_cands)):
            return -1
        if not PyList_Check(output):
            return -1
        if len(order) != n or len(priorities) != n or len(output) != n:
            return -1
        prefill_count = len(prefill_agents)
        if prefill_count != len(prefill_cands) or prefill_count > n:
            return -1
        seen = 0
        for index in range(n):
            item = order[index]
            if not PyLong_CheckExact(item) or item < 0 or item >= n:
                return -1
            value = PyLong_AsSsize_t(item)
            agent = <int>value
            if seen & (<unsigned int>1 << agent):
                return -1
            seen |= <unsigned int>1 << agent
            local_order[index] = agent

            item = priorities[index]
            if not PyFloat_Check(item):
                return -1
            local_priorities[index] = PyFloat_AsDouble(item)
            if not isfinite(local_priorities[index]):
                return -1
            for other in range(index):
                if local_priorities[other] == local_priorities[index]:
                    return -1

        seen = 0
        open_mask = (<unsigned int>1 << n) - 1
        for index in range(n):
            local_committed[index] = -1
        for index in range(prefill_count):
            item = prefill_agents[index]
            if not PyLong_CheckExact(item) or item < 0 or item >= n:
                return -1
            value = PyLong_AsSsize_t(item)
            agent = <int>value
            if seen & (<unsigned int>1 << agent):
                return -1
            seen |= <unsigned int>1 << agent
            item = prefill_cands[index]
            if (
                not PyLong_CheckExact(item)
                or item < 0
                or item >= self._spec.counts[agent]
            ):
                return -1
            value = PyLong_AsSsize_t(item)
            candidate = <int>value
            local_committed[agent] = candidate
            open_mask &= ~(<unsigned int>1 << agent)

        with nogil:
            for index in range(n):
                agent = local_order[index]
                if local_committed[agent] < 0 and not _commit(
                    <const unsigned char*>self._view.buf,
                    &self._spec,
                    local_priorities,
                    local_committed,
                    &open_mask,
                    agent,
                ):
                    success = False
                    break

        for index in range(n):
            output[index] = (
                None if local_committed[index] < 0 else local_committed[index]
            )
        return 1 if success else 0
