# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The edit refiner: hill climbing with batched shortcut edits.

Each iteration proposes many local edits to the current plan, certifies them against the
other robots in one GPU batch, and accepts the best disjoint set that lowers the exact cost.
Cached timings only rank the edits; the exact cost decides.
"""
from __future__ import annotations

from typing import Optional

import torch

from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase
from cuarms.refine import ragged
from cuarms.refine.certify import continuity_ok
from cuarms.refine.geometry import certify_edits
from cuarms.refine.loop import (
    Incumbent,
    Loop,
    Step,
    StepResult,
    run_refiners,
)
from cuarms.refine.moves import shortcut
from cuarms.refine.moves.base import (
    Edit,
    completion_shifts,
    materialize_cert_rows,
    splice,
)
from cuarms.refine.schedule import schedule_ok
from cuarms.refine.score import price_edit_replacements
from cuarms.refine.select import select_sets
from cuarms.refine.stats import RefineStats, bump, plan_cost
from cuarms.roadmap import ValidityFn
from cuarms.segments import ManipSeg, Segment, assemble_segments
from cuarms.solve import Result
from cuarms.spheres import PAD_RADIUS, pad_to_width

EMPTY_LIMIT = 5
DRY_LIMIT = 12


def _propose_priced(
    incumbent: Incumbent,
    generator: torch.Generator,
    meta: dict,
    pools: dict,
) -> list[Edit]:
    """Propose and price one shortcut batch."""
    problem = incumbent.problem
    with phase("refine/propose:shortcut"):
        edits = shortcut.propose(
            problem, incumbent.state, generator, meta, pools=pools
        )
    with phase("refine/score"):
        price_edit_replacements(problem, incumbent.plan, edits)
    return edits


def _edit_shifts(
    problem: Problem, robot: int, sequence: list[Segment], edit: Edit
) -> dict:
    """Completion-tick shifts one edit causes. Window-local edits relocate
    nothing — only manip-carrying replacements pay a splice here."""
    if not any(isinstance(s, ManipSeg) for s in edit.replacement):
        return {}
    return completion_shifts(
        problem, robot, sequence, splice(problem, robot, sequence, edit)
    )


# The delta-priced gate drifts ~1e-6 relative from plan_cost's association;
# accepts below this margin are float noise that would churn the caches.
ACCEPT_EPS = 1e-6


def _gate_cost(
    incumbent: Incumbent,
    new_plan,
    changed: set[int],
    distance_deltas: Optional[dict[int, float]] = None,
) -> float:
    """Price the plan without repeating distance FK.

    Unchanged robots reuse incumbent totals; changed robots apply the exact
    deltas returned by select.set_costs, with per-path recomputation only
    when a refiner cannot supply a delta.
    """
    from cuarms.retime import plan_seconds, weighted_cost

    problem = incumbent.problem
    models = [spec.cost for spec in problem.agents]
    weights = models[0].config.weights
    makespan, soc = plan_seconds(new_plan, models)
    sod = 0.0
    if weights[2]:
        totals = getattr(incumbent.state, "_sod_totals", None)
        if totals is None:
            totals = [
                model.path_distance(path)
                for path, model in zip(incumbent.plan.paths, models)
            ]
            incumbent.state._sod_totals = totals
        deltas = distance_deltas or {}
        for robot, (path, model) in enumerate(zip(new_plan.paths, models)):
            if robot not in changed:
                sod += totals[robot]
            elif robot in deltas:
                sod += totals[robot] + deltas[robot]
            else:
                sod += model.path_distance(path)
    return weighted_cost(weights, makespan, soc, sod)


def _other_robot_spheres(
    per_tick: torch.Tensor,
    spheres: torch.Tensor,
    tick_of: torch.Tensor,
    row_robot: torch.Tensor,
    row_member: torch.Tensor,
    members: torch.Tensor,
) -> torch.Tensor:
    """The spheres each new row of a candidate must clear at ticks t-1, t, and t+1, gathered for
    all rows at once -> [rows, 3 W, 4].

    A new row of a candidate's member i is checked against the incumbent's robots (per_tick
    [T, N, S, 4]) without its own robot, and without each other member's robot inside that
    member's edit span, plus the new rows of members 0..i-1 at the same tick (so each pair of new
    rows is checked once).
    `members` [rows, M, 4] holds, per row, its candidate's members as (robot, first tick,
    length, offset of the member's rows in `spheres`), robot -1 past the last member."""
    count, (n, s) = tick_of.numel(), per_tick.shape[1:3]
    pad = per_tick.new_tensor([0.0, 0.0, 0.0, PAD_RADIUS])
    own = torch.nn.functional.one_hot(row_robot, n).bool()
    slots = torch.arange(members.shape[1], device=tick_of.device)
    horizon = per_tick.shape[0] - 1
    ticks = torch.stack(
        [(tick_of - 1).clamp(min=0), tick_of, (tick_of + 1).clamp(max=horizon)], dim=1
    )  # [rows, 3]
    members = members.unsqueeze(1)  # [rows, 1, M, 4]
    pos = ticks.unsqueeze(2) - members[..., 1]  # [rows, 3, M]
    inside = (members[..., 0] >= 0) & (pos >= 0) & (pos < members[..., 2])
    vacated = inside & (slots != row_member[:, None, None])
    gone = own.unsqueeze(1) | (
        torch.nn.functional.one_hot(members[..., 0].clamp(min=0), n).bool()
        & vacated.unsqueeze(-1)
    ).any(2)  # [rows, 3, N]
    base = torch.where(gone[..., None, None], pad, per_tick[ticks])
    block = [base.reshape(count, 3, n * s, 4)]
    for slot in range(members.shape[2] - 1):  # earlier members' new rows
        take = inside[..., slot] & (slot < row_member).unsqueeze(1)
        index = (members[..., slot, 3] + pos[..., slot]).clamp(0, spheres.shape[0] - 1)
        block.append(torch.where(take[..., None, None], spheres[index], pad))
    return torch.cat(block, dim=2).reshape(count, -1, 4)


def _certify_candidate_batch(
    incumbent: Incumbent,
    edits: list[Edit],
    candidates: list[list[int]],
) -> list[bool]:
    """Certify every candidate in one launch.

    Each member opposes the incumbent world. A co-member is vacated only
    inside its edit span; prior members' new rows are folded into shared
    ticks, covering each new-row pair once without erasing incumbents.
    The opposing rows of all members come from one batched gather.
    """
    problem = incumbent.problem
    state = incumbent.state
    geometry = state.geometry
    per_tick = geometry.per_tick  # [T, N, S, 4] on the geometry device
    device = per_tick.device
    if not candidates:
        return []

    group_candidate = [c for c, members in enumerate(candidates) for _ in members]
    group_member = [i for members in candidates for i in range(len(members))]
    group_edits = [edits[k] for members in candidates for k in members]
    certs = [materialize_cert_rows(edit) for edit in group_edits]
    group_shifts = [
        _edit_shifts(problem, edit.robot, incumbent.sequences[edit.robot], edit)
        for edit in group_edits
    ]
    group_robot = torch.tensor([edit.robot for edit in group_edits])

    lengths = torch.tensor([cert.ticks.numel() for cert in certs])
    with phase("refine/batch_rows"):
        spheres = pad_to_width([cert.spheres.to(device) for cert in certs])
        owner, _ = ragged.owners(lengths)
        edit_of = owner.to(device)
        ticks = torch.cat([cert.ticks for cert in certs])
        offsets = ragged.starts(lengths)
        manip_op = torch.full((ticks.numel(),), -1, dtype=torch.long)
        for cert, start in zip(certs, offsets.tolist()):
            if cert.manip_op is not None:
                manip_op[start : start + cert.manip_op.numel()] = cert.manip_op
        tick_of, manip_op = ticks.to(device), manip_op.to(device)
        row_robot = group_robot[owner]
        # Each candidate's members as (robot, first tick, length, row offset), one row per row.
        width = max(len(members) for members in candidates)
        table = torch.full((len(candidates), width, 4), -1, dtype=torch.long)
        table[..., 2] = 0  # no rows past the last member
        table[group_candidate, group_member] = torch.stack(
            [group_robot, ticks[offsets], lengths, offsets], dim=1
        )
        candidate_of = torch.tensor(group_candidate)[owner]
        others = _other_robot_spheres(
            per_tick, spheres, tick_of, row_robot.to(device),
            torch.tensor(group_member)[owner].to(device),
            table.to(device)[candidate_of.to(device)],
        )
    with phase("refine/certify_edits"):
        ok_groups = certify_edits(
            geometry, -1, spheres, edit_of, tick_of, len(certs),
            problem.config.table.margin,
            member_margin=problem.config.preflight.member_margin,
            manip_op=manip_op, completion_shifts=group_shifts,
            frozen_rows=others, row_robot=row_robot,
        ).cpu().tolist()  # ONE sync for the whole iteration
    ok = [True] * len(candidates)
    for c, good in zip(group_candidate, ok_groups):
        ok[c] = ok[c] and bool(good)
    return ok


def certify_candidates(
    incumbent: Incumbent,
    edits: list[Edit],
    candidates: list[list[int]],
) -> list[bool]:
    """Certify candidates in bounded, order-preserving launches."""
    size = incumbent.problem.config.refine.proposals_per_batch
    assert size > 0
    return [
        ok
        for first in range(0, len(candidates), size)
        for ok in _certify_candidate_batch(
            incumbent, edits, candidates[first:first + size]
        )
    ]


def _accept_sets(
    incumbent: Incumbent,
    edits: list[Edit],
    ok_mask: list[bool],
    generator: torch.Generator,
    meta: dict,
) -> tuple[Optional[tuple], int]:
    """Price certified disjoint sets and exact-gate them in ranked order."""
    problem = incumbent.problem
    state = incumbent.state
    all_candidates = meta.pop("candidates", None)
    if all_candidates is None:  # non-sampler proposers (tests, references)
        all_candidates = [[k] for k in range(len(edits))]
    ok = certify_candidates(incumbent, edits, all_candidates)
    ok_mask.clear()
    ok_mask.extend(ok[: len(edits)])
    candidates = [cand for cand, good in zip(all_candidates, ok) if good]
    bump(meta, "atoms_certified",
         sum(1 for cand, good in zip(all_candidates, ok)
             if good and len(cand) > 1))
    with phase("refine/select"):
        ranked = select_sets(
            problem, state.times, incumbent.plan, incumbent.sequences,
            edits, candidates, generator, meta,
        )
    mispredicted = 0
    meta["improving_predicted"] = bool(
        ranked and ranked[0][1] < incumbent.cost - ACCEPT_EPS
    )
    for members, predicted, deltas in ranked:
        if predicted >= incumbent.cost - ACCEPT_EPS:
            break  # ranked by predicted cost: nothing further can pass
        candidate = list(incumbent.sequences)
        changed: set[int] = set()
        with phase("refine/splice"):
            for j in members:
                edit = edits[j]
                candidate[edit.robot] = splice(
                    problem, edit.robot, candidate[edit.robot], edit
                )
                changed.add(edit.robot)
        with phase("refine/assemble"):
            new_plan = assemble_segments(problem, candidate)
        if not all(continuity_ok(problem, new_plan.paths[r]) for r in changed):
            mispredicted += 1
            continue
        with phase("refine/schedule_ok"):
            if not all(
                schedule_ok(problem, state.geometry, candidate, r,
                            incumbent.plan, new_plan,
                            problem.config.preflight.member_margin)
                for r in changed
            ):
                mispredicted += 1
                continue
        with phase("refine/plan_cost"):
            new_cost = _gate_cost(incumbent, new_plan, changed, deltas)
        if new_cost < incumbent.cost - ACCEPT_EPS:
            for j in members:
                shortcut.own_replacement(edits[j])
            meta["batch_accepted"] = len(members)
            variants: dict[str, int] = {}
            for j in members:
                name = edits[j].meta.get("variant", "path")
                variants[name] = variants.get(name, 0) + 1
            meta["batch_variants"] = variants
            robot = next(iter(changed)) if len(changed) == 1 else None
            robots = frozenset(changed) if robot is None else None
            best_meta = {
                k: v for k, v in edits[members[0]].meta.items()
                if k in ("variant", "pacing")
            }
            return (
                (robot, robots, candidate, new_plan, new_cost,
                 best_meta),
                mispredicted,
            )
        mispredicted += 1
    return None, mispredicted


def _assert_shortcut_windows_safe(problem: Problem) -> None:
    """Reject domains where shortcut windows can delete a travel goal."""
    for robot, spec in enumerate(problem.agents):
        for idx, stage in enumerate(spec.stages[:-1]):
            if not stage.manips:
                raise NotImplementedError(
                    f"robot {robot} stage {idx} is a non-final TRAVEL stage:"
                    " shortcut windows split only at ManipSegs, so a splice"
                    " could delete this stage's goal visit and ship a cheaper"
                    " task-invalid plan (score.cost_lower_bound docstring);"
                    " pin the visit with a still-trace primitive (a dwell > 0"
                    " or a goal-configuration primitive) or drop 'shortcut' from"
                    " refine.moves"
                )


class EditRefiner:
    """Refine an incumbent with shortcut edits."""

    label = "refine"
    log_stem = "refine"
    needs_times = True
    eager_moves = ()  # edit registers MoveStats lazily, per attempted move

    def __init__(self, problem: Problem, fk: Optional[FkFn]) -> None:
        config = problem.config.refine
        if "shortcut" in config.moves:
            _assert_shortcut_windows_safe(problem)
        self.config = config
        self.fk = fk
        self.enabled = "shortcut" in config.moves
        self._empty_iterations = 0
        self._dry_iterations = 0
        self._pools: dict = {}
        self.generator = torch.Generator().manual_seed(config.seed)
        self._header = {
            "config": {
                "moves": list(config.moves),
                "budget_seconds": config.budget_seconds,
                "budget_iterations": config.budget_iterations,
                "seed": config.seed,
                "weights": list(problem.config.cost.weights),
            }
        }

    def header(self) -> dict:
        return self._header

    def bound_is_certificate(self) -> bool:
        return True

    def exhausted(self, loop: Loop) -> bool:
        return False  # edit signals exhaustion in-step (post-increment)

    def on_accept(self, loop: Loop, step: Step, own: bool) -> None:
        self._empty_iterations = 0
        self._dry_iterations = 0
        if step.robot is not None:
            self._pools.pop(step.robot, None)
        elif step.robots is not None:
            for robot in step.robots:
                self._pools.pop(robot, None)
        else:
            self._pools.clear()

    def step(self, loop: Loop) -> StepResult:
        incumbent = loop.incumbent
        if not self.enabled:
            return StepResult("", exhausted=True)
        if self._empty_iterations >= EMPTY_LIMIT:
            return StepResult("", exhausted=True)

        label = "shortcut"
        meta: dict = {}
        edits = _propose_priced(
            incumbent, self.generator, meta, self._pools
        )
        self._empty_iterations = self._empty_iterations + 1 if not edits else 0

        ok_mask: list[bool] = []
        winner, mispredicted = None, 0
        if edits:
            winner, mispredicted = _accept_sets(
                incumbent, edits, ok_mask, self.generator, meta
            )
        meta["mispredicted"] = mispredicted
        if winner is None:
            self._dry_iterations += 1
            if self._dry_iterations >= DRY_LIMIT:
                return StepResult(label, proposed=len(edits),
                                  certified=sum(ok_mask),
                                  improving=len(edits), meta=meta,
                                  exhausted=True)
        step = None
        if winner is not None:
            robot, robots, candidate, new_plan, new_cost, best_meta = winner
            meta.update(best_meta)
            step = Step(problem=incumbent.problem, sequences=candidate,
                        plan=new_plan, cost=new_cost, robot=robot,
                        robots=robots)
        return StepResult(label, step=step, proposed=len(edits),
                          certified=sum(ok_mask), improving=len(edits), meta=meta)


def refine(
    problem: Problem,
    result: Result,
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
    run_id: str = "",
    verbose: bool = True,
) -> tuple[Result, RefineStats]:
    """Run the edit refiner directly."""
    return run_refiners(problem, result, [EditRefiner(problem, fk)], fk=fk,
                        validity=validity, run_id=run_id, verbose=verbose)
