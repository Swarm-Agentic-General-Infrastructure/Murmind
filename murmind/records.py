"""Decision records: what each agent saw, what its model was asked and answered, and what came of it.

The cognition layer writes one JSON line per decision (also for answers that failed parsing or
validation). Later lines report how each skill call it started ended. Together they are replay
data, the evidence for skill summarization, and fine-tuning data (murmind.dataset).

Line types (rows without "type" are decisions; their first keys are the original log format):

    decision  t, agent, event, prompt, answer, error, decision,
              id, obs (local observation), controller, kind, model, version, backend,
              latency, tokens [prompt, output], messages (chat input), images (their count, or with
              images="inline" / "files" a data URL or a PNG path relative to the log, one per image),
              tools and schema (keys of the tools / schema rows: the tool definitions and the decoding
              schema the request carried, e.g. the skills offered to this agent at this decision),
              adapter and base (a LoRA adapter served on a base model, if the backend says so),
              library (the agent's skill-library version, with a controller routed by library),
              born (the time a newborn took the agent's slot; only in slots that have had a birth),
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
    tools     type "tools": key, tools (tool definitions, OpenAI format; first use of each)
    schema    type "schema": key, schema (JSON schema for constrained decoding; first use of each)
    switch    type "switch": t, agents, controller, pending (drop / land), dropped (agents)
    meta      type "meta": what the run was (e.g. "scene", the environment parameters); first line, if given

Local metrics are the agent's own position and neighbor count by default; `metrics(cog, agent)
-> dict` adds more. They label outcomes only and never enter the model input.

Outcome lines are the evidence for skill summarization (11.10): every skill execution with its
parameters, duration, end status and local metric change, linked by `id` to the decision and the
local observation it was made from.
"""

from __future__ import annotations

import hashlib
import json
import os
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


class _Keys(set):
    """A set that iterates in a fixed order (checkpoints list it; string hashes differ between processes)."""

    def __iter__(self):
        return iter(sorted(set.__iter__(self), key=lambda k: json.dumps(k, default=str)))


def _plain(x):
    """x as json.loads(json.dumps(x, default=float)) gives it back: plain values as they are, containers rebuilt, anything
    else through JSON."""
    t = type(x)
    if t is str or t is int or t is float or t is bool or x is None:
        return x
    if t is dict:
        if all(type(k) is str for k in x):
            return {k: _plain(v) for k, v in x.items()}
    elif t is list or t is tuple:
        return [_plain(v) for v in x]
    return json.loads(json.dumps(x, default=float))


class DecisionLog:
    """Writes decision, outcome, model and switch records as JSON lines.

    observations=False leaves out the local observation (smaller logs; the prompt is kept).
    path=None keeps the records in memory, in `rows` (e.g. for murmind.finetune).
    images: what a decision keeps of the images its request carried: "count" (their number), "inline"
    (each as a data URL in the row) or "files" (each as a PNG in `image_dir`, default <log name>_images
    beside the log, named by its content, so an image seen twice is stored once; the row holds the path
    relative to the log's folder, or with records in memory to the folder that holds `image_dir`).
    Images given as URLs or data URLs are kept as they are.
    """

    def __init__(self, path: str | None, metrics: Callable | None = None, observations: bool = True, outcomes: bool = True,
                 meta: dict | None = None, images: str = "count", image_dir: str | None = None):
        if images not in ("count", "inline", "files"):
            raise ValueError("images must be 'count', 'inline' or 'files'")
        if images == "files" and image_dir is None and path is None:
            raise ValueError("images='files' with records in memory needs an image_dir")
        self.images = images
        self.image_dir = image_dir if image_dir is not None or path is None else os.path.splitext(path)[0] + "_images"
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
        self.seen_models = set()  # keys of the model rows written, and ("tools" | "schema", key) of those rows
        self._keys: dict = {}  # id of a tool list or schema -> (the object, its key)
        self.woke: dict[int, tuple] = {}  # agent -> (obs dict, ticket or None) of its latest wake
        self.woke_playbooks: dict[int, tuple] = {}  # agent -> (offered, shown in full) of its latest wake
        self.born: dict[int, float] = {}  # slot -> birth time of its occupant, for slots that have had a birth

    @property
    def seen_models(self) -> set:
        return self._seen

    @seen_models.setter
    def seen_models(self, keys) -> None:  # e.g. from a checkpoint
        self._seen = _Keys(keys)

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
            self.rows.append(_plain(row))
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
        if a in self.born:
            row["born"] = self.born[a]
        if self.observations:
            row["obs"] = obs
        if a in self.woke_playbooks:
            row["playbooks"], row["playbook_text"] = self.woke_playbooks[a]
        if ticket is not None:
            row.update(ticket.source or {})
            r = ticket.request
            row["latency"] = round(float(ticket.latency), 4)
            row["tokens"] = [int(r.prompt_tokens), int(ticket.output_tokens)]
            if getattr(ticket, "cached_tokens", None) is not None:
                row["cached_tokens"] = int(ticket.cached_tokens)
            if r.messages is not None:
                row["messages"] = r.messages
            if r.images:
                row["images"] = len(r.images) if self.images == "count" else [self._image(im) for im in r.images]
            if r.tools:
                row["tools"] = self._define("tools", r.tools)
            if r.schema is not None:
                row["schema"] = self._define("schema", r.schema)
            if getattr(ticket, "logprobs", None) is not None:
                row["logprobs"] = ticket.logprobs
        else:
            row.update(describe(cog.controllers[cog.ctrl[a]] if cog.ctrl[a] >= 0 else None))
        self.write(row)
        if self.outcomes and dec is not None and err is None and cog.assign_tick[a] != self.seen_tick[a]:
            self._close(a, None)
            self._open(a, rid, 0, self._steps(dec.skill_calls))

    def _define(self, kind: str, value) -> str:
        """The key of a tool list or schema (a hash of its content); its row is written on first use."""
        hit = self._keys.get(id(value))
        if hit is not None and hit[0] is value:
            key = hit[1]
        else:
            key = hashlib.sha1(json.dumps(value, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()[:12]
            self._keys[id(value)] = (value, key)
        if (kind, key) not in self.seen_models:
            self.seen_models.add((kind, key))
            self.write({"type": kind, "key": key, kind: value})
        return key

    def _image(self, im) -> str:
        """An image of a request as kept in the row: a data URL, or the path of its PNG file (see `images`)."""
        from murmind.inference import image_url

        if isinstance(im, str) or self.images == "inline":
            return image_url(im)
        if isinstance(im, (bytes, bytearray)):
            raw, data = bytes(im), bytes(im)
        else:
            a = np.ascontiguousarray(im)
            raw, data = a.tobytes() + repr((a.shape, a.dtype.str)).encode(), None
        name = hashlib.sha1(raw).hexdigest()[:16] + (".jpg" if data is not None and data[:3] == b"\xff\xd8\xff" else ".png")
        full = os.path.join(self.image_dir, name)
        if not os.path.exists(full):
            os.makedirs(self.image_dir, exist_ok=True)
            if data is None:
                import io

                from murmind._optional import need

                Image = need("PIL.Image", "viz", "writing camera images")

                buf = io.BytesIO()
                Image.fromarray(np.asarray(im)).save(buf, format="PNG")
                data = buf.getvalue()
            with open(full + ".tmp", "wb") as f:
                f.write(data)
            os.replace(full + ".tmp", full)
        base = self.path if self.path is not None else self.image_dir
        return os.path.relpath(full, os.path.dirname(os.path.abspath(base)))

    def switched(self, row: dict) -> None:
        for a in row.get("dropped", []):
            self.woke.pop(a, None)
        self.write({"type": "switch", **row})

    def spawned(self, agents, t: float) -> None:
        """Newborns took these slots at time t: their decisions carry `born`."""
        for a in np.asarray(agents, int).tolist():
            self.born[a] = round(float(t), 3)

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
        s = cog._full_state() if hasattr(cog, "_full_state") else cog.world_state()
        m = {"x": float(s["pos"][a][0]), "y": float(s["pos"][a][1]), "neighbors": int(cog.s_count[a])}
        if self.metrics is not None:
            m.update(self.metrics(cog, a))
        return m

    def _open(self, a: int, rid: int, step: int, calls: list) -> None:
        cog = self.cog
        g = getattr(cog, "genes", None)
        if g is not None and a in g.leaf:  # a skill run by a gene's block (murmind.genes)
            call, comp, _ = g.leaf[a]
            calls, step = [(call, comp)], step if rid == self.plan.get(a, (None,))[0] else 0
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
        if len(calls) == 1 and getattr(calls[0][0], "block", None) is not None:  # a gene's block: the one call it ran
            step = 0
        call, comp = calls[step] if step < len(calls) else (None, None)
        runs, params = self.open_runs.pop(a, (None, None))
        row = {"type": "outcome", "id": int(self.open_id[a]), "agent": a, "step": int(self.open_step[a]),
               "skill": call.skill if call is not None else None, "args": call.args if call is not None else None,
               "composite": comp}
        if comp is not None and getattr(call, "call", None) is not None:
            row["call"] = call.call
        if getattr(call, "block", None) is not None:
            row["block"] = call.block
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
