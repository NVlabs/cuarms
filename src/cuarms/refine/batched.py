# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The batched refiner (refine.algorithm "batched"): refine k copies of a travel-only plan
together on the tick grid (k = refine.batched_population).

A chord replaces a window of ticks in a plan with a straight joint-space segment between the
window's end configurations. Each round proposes, for every plan at once, single-robot chords
(timed slow, late, or ride) and composite chords (every robot straight in lockstep, dropping the
ticks saved), checks them and computes their exact cost in one pass, and splices a greedy set of
improving chords into each plan; a plan keeps its splice iff its exact cost drops.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Optional

import torch

from cuarms.overlap import overlap_pairs
from cuarms.problem import FkFn, Problem
from cuarms.refine import ragged
from cuarms.refine.engine import DRY_LIMIT
from cuarms.refine.geometry import pack_robot_geometry
from cuarms.refine.loop import Incumbent, Loop, Step, StepResult
from cuarms.refine.moves.shortcut import midpoint_rows, ride_fractions, static_valid
from cuarms.refine.score import time_maxima
from cuarms.refine.stats import plan_cost
from cuarms.retime import TickPlan, weighted_cost
from cuarms.roadmap import ValidityFn
from cuarms.segments import Free, Hold, Segment, assemble_segments
from cuarms.spheres import pad_rows, swept_envelope

@dataclass
class _Candidates:
    """One round's chords, all plans: each candidate replaces the ticks [first, last] of one plan
    with a straight joint-space segment per moved robot.

    Candidates [C]: plan, window [first, last], new tick count over the window, robot (-1: a
    composite, which moves every robot). Segments [G]: one straight line per candidate and moved
    robot, in candidate order, sampled in consecutive runs (samples [Q, dof]). Rows [R]: each segment's new ticks,
    `pos` ticks from first, `source` the sample each is (a hold repeats one)."""

    plan: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    ticks: torch.Tensor
    robot: torch.Tensor
    samples: torch.Tensor
    sample_segment: torch.Tensor
    segment_owner: torch.Tensor
    segment_robot: torch.Tensor
    segment: torch.Tensor
    owner: torch.Tensor
    pos: torch.Tensor
    source: torch.Tensor

    @functools.cached_property
    def host(self) -> list[tuple[int, ...]]:
        """Each candidate's (plan, first, last, ticks, robot, first row), on the host."""
        rows = torch.bincount(self.segment_owner, minlength=self.plan.numel()) * (self.ticks + 1)
        columns = (self.plan, self.first, self.last, self.ticks, self.robot, ragged.starts(rows))
        return list(zip(*(column.tolist() for column in columns)))


class BatchedRefiner:
    """Refine k copies of the target trajectories together; each step offers the best."""

    label = "batched"
    log_stem = "batched"
    needs_times = False
    eager_moves = ("batched",)

    def __init__(self, problem: Problem, fk: Optional[FkFn], validity: Optional[list[ValidityFn]]) -> None:
        if fk is None or validity is None:
            raise ValueError("refine.algorithm 'batched' needs the fk and validity callbacks")
        if any(len(spec.stages) > 1 or spec.stages[0].manips for spec in problem.agents):
            raise NotImplementedError("refine.algorithm 'batched' refines one travel stage per robot:"
                                      " no manipulation, and no intermediate goal a chord could skip")
        if any(member.produced_by is not None or member.removed_by is not None for member in problem.members):
            raise NotImplementedError("refine.algorithm 'batched' checks resting objects only")
        model = problem.agents[0].cost
        if any(spec.cost.config != model.config or not torch.equal(spec.cost.velocity_limits, model.velocity_limits)
               or (model.w_sod and spec.cost.distance_fn is not None) for spec in problem.agents):
            raise NotImplementedError("refine.algorithm 'batched' prices every robot with one joint-space cost model")
        config = problem.config.refine
        self.problem, self.fk, self.validity, self.model = problem, fk, validity, model
        self.tick_step = problem.config.roadmap.tick_step
        self.margin = problem.config.table.margin
        self.member_margin = problem.config.preflight.member_margin
        self.min_saving = config.min_saving
        self.population, self.chords, self.composites = (
            config.batched_population, config.batched_chords, config.batched_composites)
        self.generator = torch.Generator().manual_seed(config.seed)
        self.device = problem.agents[0].spheres.device
        self.members = (torch.cat([member.spheres for member in problem.members]).to(self.device).unsqueeze(0)
                        if problem.members else None)
        self.paths: Optional[torch.Tensor] = None  # seeded from the incumbent at the first step
        self.dry = 0

    # -- the Refiner protocol ------------------------------------------------------------------

    def header(self) -> dict:
        return {"algo": "batched", "population": self.population}

    def bound_is_certificate(self) -> bool:
        return True

    def exhausted(self, loop: Loop) -> bool:
        return self.dry >= DRY_LIMIT

    def on_accept(self, loop: Loop, step: Step, own: bool) -> None:
        if not own:
            self._seed(loop.incumbent)

    def step(self, loop: Loop) -> StepResult:
        if self.paths is None:
            self._seed(loop.incumbent)
        improved, counts = self._round()
        self.dry = 0 if improved else self.dry + 1
        k = min(range(self.population), key=self.costs.__getitem__)
        step = None
        if self.costs[k] < loop.incumbent.cost:
            sequences = self._sequences(k)
            plan = assemble_segments(self.problem, sequences)
            step = Step(problem=self.problem, sequences=sequences, plan=plan, cost=plan_cost(self.problem, plan))
        return StepResult("batched", step=step, proposed=counts.pop("proposed", 0),
                          certified=counts.pop("certified", 0), improving=counts.pop("improving", 0),
                          meta={**counts, "improved_plans": len(improved)})

    def _seed(self, incumbent: Incumbent) -> None:
        """k copies of the incumbent: paths [K, N, T, dof] and robot spheres
        [K, T, N, S, 4], each padded past its plan's length by its last tick."""
        self.head = [sequence[0] for sequence in incumbent.sequences]  # the start holds
        paths = torch.stack(list(incumbent.plan.paths)).to(self.device)
        spheres = pack_robot_geometry([self.fk(r, path)[0] for r, path in enumerate(paths)])
        self.paths = paths.unsqueeze(0).repeat(self.population, 1, 1, 1)
        self.spheres = spheres.unsqueeze(0).repeat(self.population, 1, 1, 1, 1)
        self.lengths = torch.full((self.population,), paths.shape[1], dtype=torch.long)
        self.costs = [incumbent.cost] * self.population
        self.dry = 0

    def _sequences(self, k: int) -> list[list[Segment]]:
        """Plan k as segment sequences (copies; the population keeps changing): each robot's start
        hold while the robot is still at its start, then explicit configs."""
        length = int(self.lengths[k])
        paths = self.paths[k, :, :length].to("cpu", copy=True)
        sequences = []
        for r, head in enumerate(self.head):
            still = int((paths[r] == paths[r, 0]).all(-1).int().cumprod(0).sum())  # chords may start inside it
            held = min(still, head.ticks, length - 1) if isinstance(head, Hold) else 0
            tail = Free(q_ticks=paths[r, held:], spheres=self.spheres[k, held:length, r].clone())
            sequences.append([dataclasses.replace(head, ticks=held), tail] if held else [tail])
        return sequences

    # -- one round -----------------------------------------------------------------------------

    def _round(self) -> tuple[list[int], dict]:
        """Propose, check, price, and splice for every plan -> (the plans that improved, counts)."""
        times = self.model.segment_time(self.paths[:, :, :-1], self.paths[:, :, 1:])  # [K, N, T-1]
        base, _, others = time_maxima(times.transpose(0, 1))  # [K, T-1] and, without each robot, [N, K, T-1]
        candidates = self._propose(others)
        if candidates is None:
            return [], {}
        ok, spheres = self._scene_ok(candidates)
        ok &= self._peers_ok(candidates, spheres)
        gain = self._gain(candidates, base, others)
        usable = ok & (gain > self.min_saving)
        chosen = self._select(candidates, usable, gain)
        improved, conflicts = self._commit(candidates, spheres, chosen)
        return improved, {"proposed": ok.numel(), "certified": int(ok.sum()), "improving": int(usable.sum()),
                          "chosen": sum(map(len, chosen)), "conflicts": conflicts}

    def _sample(self, plan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A window [a, b] inside each listed plan, 1 <= a, b - a >= 2, b <= length - 1."""
        length = self.lengths[plan]
        a = 1 + (torch.rand(plan.numel(), generator=self.generator) * (length - 3)).long()
        b = a + 2 + (torch.rand(plan.numel(), generator=self.generator) * (length - a - 2)).long()
        return a, b.clamp(max=length - 1)

    def _ride(self, others: torch.Tensor, plan: torch.Tensor, robot: torch.Tensor, first: torch.Tensor,
              span: torch.Tensor, q_a: torch.Tensor, q_b: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """RIDE pacing of single-robot chords with the other robots (ride_fractions) -> (rides,
        [C, W + 1] fraction of the chord at each tick, 1 from arrival on, ticks to arrival)."""
        arc = (q_b - q_a).abs().amax(-1).double()
        pace = self.model.segment_time(q_a, q_b).double() / arc.clamp(min=1e-12)
        cols = torch.arange(int(span.max()) if span.numel() else 0, device=span.device)
        step = (first[:, None] + cols).clamp(max=others.shape[2] - 1)
        free = torch.where(cols < span[:, None], others[robot[:, None], plan[:, None], step], 0.0)
        rides, fraction, arrive = ride_fractions(arc, pace, free, span, self.tick_step)
        arrived = torch.arange(fraction.shape[1], device=span.device) >= arrive[:, None]
        return rides, torch.where(arrived, 1.0, fraction).float(), arrive

    def _propose(self, others: torch.Tensor) -> Optional[_Candidates]:
        """This round's single-robot chords (late, slow, ride) and composites."""
        device = self.paths.device
        k, n = self.paths.shape[:2]
        plan = torch.cat([torch.arange(k).repeat_interleave(n * self.chords),
                          torch.arange(k).repeat_interleave(self.composites)])
        robot = torch.cat([torch.arange(n).repeat_interleave(self.chords).repeat(k),
                           torch.full((k * self.composites,), -1)])
        keep = self.lengths[plan] >= 4
        plan, robot = plan[keep], robot[keep]
        if not plan.numel():
            return None
        first, last = self._sample(plan)
        plan, robot, first, last = (x.to(device) for x in (plan, robot, first, last))
        # Each robot's ticks to its chord at full speed, a composite's those of its farthest-moving robot.
        q_a, q_b = self.paths[plan, :, first], self.paths[plan, :, last]  # [D, N, dof]
        need = ((q_b - q_a).abs().amax(-1) / self.tick_step).ceil().long().clamp(min=1)  # [D, N]
        composite = robot < 0
        steps = torch.where(composite, need.amax(-1), need.gather(1, robot.clamp(min=0)[:, None]).squeeze(1))
        span = last - first
        slow = ((steps <= span) & ~composite).nonzero().squeeze(1)
        late = slow[steps[slow] < span[slow]]  # else the slow chord is the same
        composites = ((steps <= span) & composite).nonzero().squeeze(1)
        rides, ride_fraction, ride_steps = self._ride(
            others, plan[slow], robot[slow], first[slow], span[slow], q_a[slow, robot[slow]], q_b[slow, robot[slow]])
        ride = slow[rides]
        singles = late.numel() + slow.numel() + ride.numel()
        draw = torch.cat([late, slow, ride, composites])
        ticks = torch.cat([span[late], span[slow], span[ride], steps[composites]])
        # Segments in candidate order, sampled uniformly over their chords (a late chord at full
        # speed, a slow one over its window, a composite's robots in lockstep) or at RIDE fractions.
        arange = functools.partial(torch.arange, device=device)
        segment_owner = torch.cat([arange(singles), arange(singles, draw.numel()).repeat_interleave(n)])
        segment_robot = torch.cat([robot[draw[:singles]], arange(n).repeat(composites.numel())])
        segment_steps = torch.cat([steps[late], span[slow], ride_steps[rides], steps[composites].repeat_interleave(n)])
        segment, index = ragged.owners(segment_steps + 1)
        alpha = index.float() / segment_steps[segment].float()
        first_ride = late.numel() + slow.numel()  # the ride chords' first segment
        on_ride = (segment >= first_ride) & (segment < singles)
        alpha[on_ride] = ride_fraction[rides][segment[on_ride] - first_ride, index[on_ride]]
        chord = (draw[segment_owner], segment_robot)
        samples = torch.lerp(q_a[chord][segment], q_b[chord][segment], alpha.unsqueeze(-1))  # exact at both ends
        # Rows: each segment's new ticks, a late chord holding its first sample `lead` ticks.
        lead = torch.zeros_like(segment_owner)
        lead[: late.numel()] = (span - steps)[late]
        row_segment, pos = ragged.owners(ticks[segment_owner] + 1)
        source = ragged.starts(segment_steps + 1)[row_segment] + torch.minimum(
            (pos - lead[row_segment]).clamp(min=0), segment_steps[row_segment])
        return _Candidates(plan=plan[draw], first=first[draw], last=last[draw], ticks=ticks, robot=robot[draw],
                           samples=samples, sample_segment=segment, segment_owner=segment_owner,
                           segment_robot=segment_robot, segment=row_segment, owner=segment_owner[row_segment],
                           pos=pos, source=source)

    def _scene_ok(self, c: _Candidates) -> tuple[torch.Tensor, torch.Tensor]:
        """Each candidate clear of the fixed scene (static_valid over its segments' samples and the
        midpoints between them) and of the resting objects -> (ok per candidate, [2Q, S, 4] sample
        spheres, then the same swept to their neighbors)."""
        q_count, width = c.samples.shape[0], self.spheres.shape[3]
        bad = torch.zeros(c.plan.numel(), dtype=torch.int32, device=self.device)
        spheres = pad_rows(2 * q_count, width, self.device)
        sample_robot = c.segment_robot[c.sample_segment]
        for r, validity in enumerate(self.validity):
            mine = (sample_robot == r).nonzero().squeeze(1)
            if not mine.numel():
                continue
            segment = c.sample_segment[mine]
            segments, sizes = torch.unique_consecutive(segment, return_counts=True)
            probes, probe_sizes = midpoint_rows(c.samples[mine], sizes, torch.ones_like(sizes, dtype=torch.bool))
            valid, arm, _ = static_valid(validity, self.fk, r, probes, probe_sizes)
            local = torch.arange(mine.numel(), device=self.device)
            run = (segment.diff(prepend=segment[:1]) != 0).cumsum(0)  # each sample's segment of the robot's
            raw = arm.to(self.device)[2 * local - run]  # the samples' probes (no midpoints)
            swept = swept_envelope(raw, sizes.tolist())
            bad.index_add_(0, c.segment_owner[segments], (~valid).int())
            if self.members is not None:
                hit = overlap_pairs(swept, self.members, local, torch.zeros_like(local), self.member_margin)
                bad.index_add_(0, c.segment_owner[segment], hit.int())
            spheres[mine, : raw.shape[1]], spheres[q_count + mine, : raw.shape[1]] = raw, swept
        return bad == 0, spheres

    def _world(self, windows: torch.Tensor) -> torch.Tensor:
        """The robot pool rows are checked against: every plan's ticks [K * T, N, S, 4], then the
        new rows `windows[0]` [W, N, S, 4]; then the same swept to their adjacent ticks."""
        k, t, n, s = self.spheres.shape[:4]
        swept = swept_envelope(self.spheres.transpose(1, 2).reshape(-1, s, 4), [t] * (k * n))
        swept = swept.reshape(k, n, t, s, 4).transpose(1, 2).reshape(k * t, n, s, 4)
        return torch.cat([self.spheres.reshape(k * t, n, s, 4), windows[0], swept, windows[1]])

    def _peers_ok(self, c: _Candidates, spheres: torch.Tensor) -> torch.Tensor:
        """Every row against its world's other robots: a single-robot chord's world is its plan's
        ticks, a composite's its own new rows. The worlds stack into one pool, so one paired
        kernel covers the round."""
        k, t, n, s = self.spheres.shape[:4]
        q_count = spheres.shape[0] // 2
        composite = c.robot < 0
        count = int(composite.sum())
        local = torch.cumsum(composite.long(), 0) - 1  # each composite's window
        width = int(c.ticks[composite].max()) + 1 if count else 1
        windows = pad_rows(2 * count * width * n, s, self.device).view(2, count * width, n, s, 4)
        rows = composite[c.owner].nonzero().squeeze(1)
        row_robot = c.segment_robot[c.segment]
        at = (local[c.owner[rows]] * width + c.pos[rows], row_robot[rows])
        windows[0][at], windows[1][at] = spheres[c.source[rows]], spheres[q_count + c.source[rows]]
        slot = torch.where(composite[c.owner], k * t + local[c.owner] * width + c.pos,
                           c.plan[c.owner] * t + c.first[c.owner] + c.pos)
        interior = ((c.pos > 0) & (c.pos < c.ticks[c.owner])).nonzero().squeeze(1)
        return self._certify(self._world(windows), spheres, c.source, row_robot, slot, c.owner, interior,
                             c.plan.numel())

    def _certify(self, world: torch.Tensor, spheres: torch.Tensor, sample: torch.Tensor, robot: torch.Tensor,
                 slot: torch.Tensor, owner: torch.Tensor, interior: torch.Tensor, count: int) -> torch.Tensor:
        """Rows clear of their world's other robots -> ok per owner. The pools hold spheres, then
        the same swept to their neighbors: `spheres` [2Q, S, 4] (`sample` each row's) and `world`
        [2W, N, S, 4] (`slot` each row's tick). Every row is checked swept against the others swept
        at its tick (so the steps between ticks are clear), the `interior` rows also unswept at
        t-1/t/t+1 (the slack a fixed-precedence TPG needs), by pair index into the pools."""
        n, w, q_count, device = world.shape[1], world.shape[0] // 2, spheres.shape[0] // 2, slot.device
        others = (robot[:, None] + torch.arange(1, n, device=device)) % n  # [R, N-1]
        near = (slot[interior, None] + torch.arange(-1, 2, device=device)).clamp(0, w - 1)  # [I, 3]
        row = torch.cat([interior.repeat_interleave(3 * (n - 1)),
                         torch.arange(slot.numel(), device=device).repeat_interleave(n - 1)])
        a = torch.cat([sample[interior].repeat_interleave(3 * (n - 1)), (q_count + sample).repeat_interleave(n - 1)])
        b = torch.cat([(near[:, :, None] * n + others[interior, None, :]).reshape(-1),
                       ((w + slot[:, None]) * n + others).reshape(-1)])
        hit = overlap_pairs(spheres, world.reshape(-1, *world.shape[2:]), a, b, self.margin)
        return torch.zeros(count, dtype=torch.int32, device=device).index_add_(0, owner[row], hit.int()) == 0

    def _gain(self, c: _Candidates, base: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
        """Each candidate's exact cost saving in plan_cost's terms: makespan, each robot's
        completion (its last moving tick), and distance. A new tick lasts as long as its slowest
        robot, a single-robot chord's others at their incumbent pace."""
        weights, length = self.model.config.weights, self.paths.shape[2]
        cumulative = torch.nn.functional.pad(base.double().cumsum(-1), (1, 0))  # [K, T]
        moving = (c.pos > 0).nonzero().squeeze(1)
        q_from, q_to = c.samples[c.source[moving - 1]], c.samples[c.source[moving]]
        tick_start = ragged.starts(c.ticks)
        new = torch.zeros(int(c.ticks.sum()), device=self.device).scatter_reduce_(
            0, tick_start[c.owner[moving]] + c.pos[moving] - 1, self.model.segment_time(q_from, q_to), "amax")
        tick_owner, tick_pos = ragged.owners(c.ticks)
        robot = c.robot[tick_owner]
        unmoved = others[robot.clamp(min=0), c.plan[tick_owner], c.first[tick_owner] + tick_pos]
        new = torch.maximum(new, torch.where(robot < 0, 0.0, unmoved)).double()
        window = torch.nn.functional.pad(new.cumsum(0), (1, 0))  # new seconds, all candidates in a row
        delta_time = (window[tick_start + c.ticks] - window[tick_start]
                      - (cumulative[c.plan, c.last] - cumulative[c.plan, c.first]))
        delta_soc = delta_distance = 0.0
        if weights[1]:
            # Each robot's last moving tick before every tick; a moved robot's last moving row in
            # its new window, an unmoved one's where it was.
            stepped = (self.paths[:, :, 1:] - self.paths[:, :, :-1]).abs().amax(-1) > 0  # [K, N, T-1]
            marks = torch.where(stepped, torch.arange(1, length, device=self.device), 0)
            before = torch.nn.functional.pad(marks.cummax(-1).values, (1, 0))  # [K, N, T]
            done = before[c.plan, :, -1]  # [C, N]
            last_row = torch.zeros(c.segment_owner.numel(), dtype=torch.long, device=self.device).scatter_reduce_(
                0, c.segment[moving], torch.where((q_to - q_from).abs().amax(-1) > 0, c.pos[moving], 0), "amax")
            reached = torch.minimum((done - c.first[:, None]).clamp(min=0), c.ticks[:, None])
            reached[c.segment_owner, c.segment_robot] = last_row
            plan = c.plan[:, None]
            new_done = torch.where(
                done > c.last[:, None], cumulative[plan, done] + delta_time[:, None],
                torch.where(reached > 0,
                            cumulative[plan, c.first[:, None]] + window[tick_start[:, None] + reached]
                            - window[tick_start[:, None]],
                            cumulative[plan, before[c.plan, :, c.first]]))
            delta_soc = (new_done - cumulative[plan, done]).sum(1)
        if weights[2]:
            distances = self.model.segment_distance(self.paths[:, :, :-1], self.paths[:, :, 1:]).double()
            old = torch.nn.functional.pad(distances.cumsum(-1), (1, 0))  # [K, N, T]
            g, r = c.segment_owner, c.segment_robot
            delta_distance = torch.zeros_like(delta_time).index_add_(
                0, c.owner[moving], self.model.segment_distance(q_from, q_to).double()).index_add_(
                0, g, old[c.plan[g], r, c.first[g]] - old[c.plan[g], r, c.last[g]])
        return -weighted_cost(weights, delta_time, delta_soc, delta_distance)

    def _select(self, c: _Candidates, usable: torch.Tensor, gain: torch.Tensor) -> list[list[int]]:
        """Each plan's greedy set of usable candidates, best gain first: a robot's windows share at
        most an end tick, a composite's window holds no other candidate."""
        usable = usable.nonzero().squeeze(1)
        order = usable[gain[usable].argsort(descending=True)].tolist()
        n = self.paths.shape[1]
        taken = [[bytearray(t) for _ in range(n)] for t in self.lengths.tolist()]  # [plan][robot] steps
        chosen = [[] for _ in taken]
        for i in order:
            k, a, b, _, robot, _ = c.host[i]
            robots = range(n) if robot < 0 else (robot,)
            if not any(any(taken[k][r][a:b]) for r in robots):
                for r in robots:
                    taken[k][r][a:b] = bytes([1]) * (b - a)
                chosen[k].append(i)
        return chosen

    def _commit(self, c: _Candidates, spheres: torch.Tensor, chosen: list[list[int]]) -> tuple[list[int], int]:
        """Splice each plan's chosen candidates; a plan whose single-robot chords collide with each
        other in the plan they make is spliced again without them; keep a plan's splice iff its
        exact cost drops -> (the plans that improved, the chords dropped)."""
        touched = [k for k, picks in enumerate(chosen) if picks]
        saved = {k: (self.paths[k].clone(), self.spheres[k].clone(), int(self.lengths[k])) for k in touched}
        pending, dropped = touched, 0
        while pending:
            placed = {}
            for k in pending:
                placed.update(self._apply(c, spheres, k, chosen[k]))
            failed = self._conflicts(c, spheres, placed)
            pending = sorted({c.host[i][0] for i in failed})
            for k in pending:
                self.paths[k], self.spheres[k], self.lengths[k] = saved[k]
                chosen[k] = [i for i in chosen[k] if i not in failed]
            dropped += len(failed)
        paths = self.paths.cpu()
        improved = []
        for k in touched:
            cost = plan_cost(self.problem, TickPlan(paths=list(paths[k, :, : int(self.lengths[k])])))
            if cost < self.costs[k] - 1e-9:
                self.costs[k] = cost
                improved.append(k)
            else:
                self.paths[k], self.spheres[k], self.lengths[k] = saved[k]
        return improved, dropped

    def _apply(self, c: _Candidates, spheres: torch.Tensor, k: int, picks: list[int]) -> dict[int, int]:
        """Splice candidates `picks` into plan k, right to left (a composite shifts the ticks after
        it) -> each single-robot chord's first tick in the new plan."""
        n = self.paths.shape[1]
        order = sorted(picks, key=lambda i: c.host[i][1])
        placed, shift = {}, 0
        for i in order:
            _, a, b, ticks, robot, _ = c.host[i]
            if robot >= 0:
                placed[i] = a - shift
            shift += b - a - ticks
        for i in reversed(order):
            _, a, b, ticks, robot, row = c.host[i]
            source = c.source[row: row + (n if robot < 0 else 1) * (ticks + 1)]
            self._splice(k, a, b, ticks, robot, c.samples[source], spheres[source])
        return placed

    def _splice(self, k: int, a: int, b: int, ticks: int, robot: int, rows: torch.Tensor,
                spheres: torch.Tensor) -> None:
        """Plan k's window [a, b] becomes `ticks` ticks of the given rows (robot -1: all)."""
        length, shift = int(self.lengths[k]), b - a - ticks
        if shift:  # the ticks after b move up; the padding repeats the new last tick
            self.paths[k, :, a + ticks: length - shift] = self.paths[k, :, b:length].clone()
            self.spheres[k, a + ticks: length - shift] = self.spheres[k, b:length].clone()
            self.paths[k, :, length - shift:] = self.paths[k, :, length - shift - 1: length - shift]
            self.spheres[k, length - shift:] = self.spheres[k, length - shift - 1: length - shift]
            self.lengths[k] = length - shift
        moved = slice(None) if robot < 0 else slice(robot, robot + 1)
        self.paths[k, moved, a: a + ticks + 1] = rows.view(-1, ticks + 1, rows.shape[-1])
        self.spheres[k, a: a + ticks + 1, moved] = spheres.view(-1, ticks + 1, *spheres.shape[1:]).transpose(0, 1)

    def _conflicts(self, c: _Candidates, spheres: torch.Tensor, placed: dict[int, int]) -> set[int]:
        """Every placed single-robot chord certified again in its plan's new ticks (where chords
        of different robots overlap, their rows meet there) -> those that collide."""
        if not placed:
            return set()
        t, n, s = self.spheres.shape[1:4]
        ids = torch.tensor(list(placed), device=self.device)
        new_first = torch.zeros_like(c.first)
        new_first[ids] = torch.tensor(list(placed.values()), device=self.device)
        rows = torch.isin(c.owner, ids).nonzero().squeeze(1)
        owner, source, pos = c.owner[rows], c.source[rows], c.pos[rows]
        interior = ((pos > 0) & (pos < c.ticks[owner])).nonzero().squeeze(1)
        world = self._world(self.spheres.new_zeros(2, 0, n, s, 4))
        ok = self._certify(world, spheres, source, c.segment_robot[c.segment[rows]],
                           c.plan[owner] * t + new_first[owner] + pos, owner, interior, c.plan.numel())
        return set(ids[~ok[ids]].tolist())
