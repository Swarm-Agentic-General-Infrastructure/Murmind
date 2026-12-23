"""Decision records: what each agent saw, what its model was asked and answered, and what came of it.

The cognition layer writes one JSON line per decision (also for answers that failed parsing or
validation). Later lines report how each skill call it started ended. Together they are replay
data, the evidence for skill summarization, and fine-tuning data (murmind.dataset).

Line types (rows without "type" are decisions; their first keys are the original log format):

    decision  t, agent, event, prompt, answer, error, decision,
              id, obs (local observation), controller, kind, model, version, backend,
              latency, tokens [prompt, output], messages (chat input), images (count),
              adapter and base (a LoRA adapter served on a base model, if the backend says so),
              logprobs (per output token, if the backend returned them),
              playbooks (names offered, if any), playbook_text (names whose full text was in the input:
              all offered in full mode, the ones read in progressive mode); decision.read_skill (asked to read),
              decision.share_skill (skills sent to neighbors, murmind.skilllearn.SkillTransfer)
    outcome   type "outcome", id (of the decision), agent, step (index in its plan, composite skills
              expanded through every level), skill and args (as called), composite (the composite skill
              the step belongs to, if any, as the model called it) and call (that call's index in the
              decision), runs and params (the registered skill that ran and its kernel parameters),
              t0, t, duration, status (done, failed, timeout, replaced, died, unfinished),
              delta (local metrics at the end minus at the start)
    model     type "model": controller, kind, model, version, backend, system (first use of each)
    switch    type "switch": t, agents, controller, pending (drop / land), dropped (agents)
    meta      type "meta": what the run was (e.g. "scene", the environment parameters); first line, if given

Local metrics are the agent's own position and neighbor count by default; `metrics(cog, agent)
-> dict` adds more. They label outcomes only and never enter the model input.

Outcome lines are the evidence for skill summarization (11.10): every skill execution with its
parameters, duration, end status and local metric change, linked by `id` to the decision and the
local observation it was made from.
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

from murmind import skillkit
from murmind.agents import Decision, SkillCall
from murmind.skillkit import Status


def describe(controller) -> dict:
    """Labels of a controller for the records."""
    if controller is None:
        return {"controller": None, "kind": None, "model": None, "version": None, "backend": None}
    info = getattr(controller, "info", None)
    if isinstance(info, dict):
        return info
    kind = getattr(controller, "kind", None)
    return {"controller": getattr(controller, "name", None) or type(controller).__name__, "kind": kind,
            "model": getattr(controller, "model", None), "version": getattr(controller, "version", None), "backend": None}


class DecisionLog:
    """Writes decision, outcome, model and switch records as JSON lines.

    observations=False leaves out the local observation (smaller logs; the prompt is kept).
    path=None keeps the records in memory, in `rows` (e.g. for murmind.finetune).
    """

    def __init__(self, path: str | None, metrics: Callable | None = None, observations: bool = True, outcomes: bool = True,
                 meta: dict | None = None):
        self.path = path
        self.rows: list[dict] | None = None if path is not None else []
        self.f = open(path, "a") if path is not None else None
        if meta is not None:  # run description, e.g. {"scene": {...}} (the scene descriptor for skill summarization)
            self.write({"type": "meta", **meta})
        self.metrics = metrics
        self.observations = observations
        self.outcomes = outcomes
        self.cog = None
        self.next_id = 0
        self.seen_models: set = set()
        self.woke: dict[int, tuple] = {}  # agent -> (obs dict, ticket or None) of its latest wake
        self.woke_playbooks: dict[int, tuple] = {}  # agent -> (offered, shown in full) of its latest wake

    def bind(self, cog) -> None:
        self.cog = cog
        n = cog.world.n
        self.open_id = np.full(n, -1, np.int64)  # decision whose skill call is running
        self.open_step = np.zeros(n, np.int64)
        self.open_tick = np.full(n, -1, np.int64)
        self.open_t0 = np.zeros(n)
        self.open_deadline = np.full(n, np.inf)
        self.open_start: dict[int, dict] = {}
        self.open_runs: dict[int, tuple] = {}
        self.plan: dict[int, list] = {}  # agent -> skill calls of its open decision
        self.seen_tick = cog.assign_tick.copy()

    def write(self, row: dict) -> None:
        if self.rows is not None:
            self.rows.append(json.loads(json.dumps(row, default=float)))
        else:
            self.f.write(json.dumps(row, default=float) + "\n")

    # ---- hooks called by Cognition -----------------------------------------------------------
    def woken(self, a: int, obs, out) -> None:
        """An agent was woken and asked its controller; `out` is a Decision or a pending answer."""
        ticket = getattr(out, "ticket", None)
        self.woke[a] = (obs.to_dict() if self.observations else None, ticket)
        pbs = getattr(obs, "playbooks", None)
        if pbs:
            shown = [p["name"] for p in pbs if "instructions" in p] + list(obs.playbook_text or {})
            self.woke_playbooks[a] = ([p["name"] for p in pbs], shown)
        else:
            self.woke_playbooks.pop(a, None)
        src = ticket.source if ticket is not None and ticket.source else None
        if src is not None:
            key = tuple(src.get(k) for k in ("controller", "model", "version", "backend"))
            if key not in self.seen_models:
                self.seen_models.add(key)
                c = self.cog.controllers[self.cog.ctrl[a]] if self.cog is not None else None
                gw = getattr(c, "gateway", None)
                self.write({"type": "model", **src, "system": getattr(gw, "system", None)})

    def decision(self, a: int, ev, prompt, answer, dec: Decision | None, err: str | None) -> None:
        cog = self.cog
        row = {"t": round(cog.world.time, 3), "agent": a, "event": ev.to_dict(), "prompt": prompt, "answer": answer, "error": err}
        if dec is not None:
            row["decision"] = {"skill_calls": [c.__dict__ for c in dec.skill_calls], "messages": [m.__dict__ for m in dec.messages],
                               "memory": dec.memory_update}
            if getattr(dec, "read", None):
                row["decision"]["read_skill"] = list(dec.read)
            if getattr(dec, "share", None):
                row["decision"]["share_skill"] = [m.__dict__ for m in dec.share]
        rid = self.next_id
        self.next_id += 1
        obs, ticket = self.woke.get(a, (None, None))
        row["id"] = rid
        if self.observations:
            row["obs"] = obs
        if a in self.woke_playbooks:
            row["playbooks"], row["playbook_text"] = self.woke_playbooks[a]
        if ticket is not None:
            row.update(ticket.source or {})
            r = ticket.request
            row["latency"] = round(float(ticket.latency), 4)
            row["tokens"] = [int(r.prompt_tokens), int(ticket.output_tokens)]
            if r.messages is not None:
                row["messages"] = r.messages
            if r.images:
                row["images"] = len(r.images)
            if getattr(ticket, "logprobs", None) is not None:
                row["logprobs"] = ticket.logprobs
        else:
            row.update(describe(cog.controllers[cog.ctrl[a]] if cog.ctrl[a] >= 0 else None))
        self.write(row)
        if self.outcomes and dec is not None and err is None and cog.assign_tick[a] != self.seen_tick[a]:
            self._close(a, None)
            self._open(a, rid, 0, self._steps(dec.skill_calls))

    def switched(self, row: dict) -> None:
        for a in row.get("dropped", []):
            self.woke.pop(a, None)
        self.write({"type": "switch", **row})

    def died(self, agents) -> None:
        """These agents died (or their slots were given to newborns): their running calls end as "died"."""
        for a in np.asarray(agents, int).tolist():
            self.woke.pop(a, None)
            self.woke_playbooks.pop(a, None)
            if self.outcomes and self.open_id[a] >= 0:
                self._close(a, "died")
            self.plan.pop(a, None)

    def on_check(self) -> None:
        """End of a cognition check: close calls that ended, open follow-on calls of plans."""
        if not self.outcomes:
            return
        cog = self.cog
        w = cog.world
        o = np.nonzero(self.open_id >= 0)[0]
        if len(o):
            st = cog.s_status[o]
            fresh = w.last_sense_tick >= self.open_tick[o]
            end = (fresh & ((st == Status.DONE) | (st == Status.FAILED))) | (w.time >= self.open_deadline[o])
            for a in o[end]:
                self._close(int(a), None)
        moved = np.nonzero(cog.assign_tick != self.seen_tick)[0]
        for a in moved:  # a follow-on step of a plan (or a call started without a decision record)
            a = int(a)
            self._close(a, None)
            skipped = cog.skipped.pop(a, 0)  # steps of a nested composite left out when its time was up
            rid, step = (self.plan[a][0], self.plan[a][1] + 1 + skipped) if a in self.plan else (-1, 0)
            calls = self.plan[a][2] if a in self.plan else []
            self._open(a, rid, step, calls)

    # ---- outcome bookkeeping -----------------------------------------------------------------
    @staticmethod
    def _steps(calls) -> list[tuple]:
        """The plan as cognition runs it: (call, composite name or None) with composite skills expanded (through every
        level); a step of a composite carries `call`, the index of the composite call in the decision."""
        out = []
        for i, c in enumerate(calls):
            sub = skillkit.expand_calls([c], lambda s, a, t, o: SkillCall(s, a, t))
            if sub != [c]:
                for x in sub:
                    x.call = i
            out += [(x, None if sub == [c] else c.skill) for x in sub]
        return out

    def _local(self, a: int) -> dict:
        cog = self.cog
        s = cog.world_state()
        m = {"x": float(s["pos"][a][0]), "y": float(s["pos"][a][1]), "neighbors": int(cog.s_count[a])}
        if self.metrics is not None:
            m.update(self.metrics(cog, a))
        return m

    def _open(self, a: int, rid: int, step: int, calls: list) -> None:
        cog = self.cog
        self.seen_tick[a] = cog.assign_tick[a]
        self.open_id[a] = rid
        self.open_step[a] = step
        self.open_tick[a] = cog.assign_tick[a]
        self.open_t0[a] = cog.world.time
        self.open_deadline[a] = cog.deadline[a]
        self.plan[a] = (rid, step, calls)
        cur = cog.current.get(a)
        self.open_runs[a] = (skillkit.name_of(cur[0]), [round(x, 4) for x in cur[1]]) if cur else (None, None)
        self.open_start[a] = self._local(a)

    def _close(self, a: int, status: str | None) -> None:
        if self.open_id[a] < 0:
            return
        cog = self.cog
        w = cog.world
        if status is None:
            st = cog.s_status[a] if w.last_sense_tick >= self.open_tick[a] else Status.RUNNING
            status = ("done" if st == Status.DONE else "failed" if st == Status.FAILED
                      else "timeout" if w.time >= self.open_deadline[a] else "replaced")
        start = self.open_start.pop(a)
        end = self._local(a)
        rid, step, calls = self.plan.get(a, (-1, 0, []))
        call, comp = calls[step] if step < len(calls) else (None, None)
        runs, params = self.open_runs.pop(a, (None, None))
        row = {"type": "outcome", "id": int(self.open_id[a]), "agent": a, "step": int(self.open_step[a]),
               "skill": call.skill if call is not None else None, "args": call.args if call is not None else None,
               "composite": comp}
        if comp is not None and getattr(call, "call", None) is not None:
            row["call"] = call.call
        row.update({"runs": runs, "params": params, "t0": round(float(self.open_t0[a]), 3), "t": round(w.time, 3),
                    "duration": round(float(w.time - self.open_t0[a]), 3), "status": status,
                    "delta": {k: round(v - start[k], 4) for k, v in end.items()
                              if k in start and isinstance(v, (int, float)) and isinstance(start[k], (int, float))}})
        self.write(row)
        self.open_id[a] = -1

    def close(self) -> None:
        if self.f is None and (self.rows is None or self.cog is None):
            return
        if self.cog is not None and self.outcomes:
            for a in np.nonzero(self.open_id >= 0)[0]:
                self._close(int(a), "unfinished")
        if self.f is not None:
            self.f.close()
            self.f = None
        self.cog = None
