"""Scenario files: a whole experiment described declaratively, then built and run from that one file.

    from murmind import scenario
    sc = scenario.load("examples/scenarios/flocking.yaml", overrides={"vars.n": 2000})
    run = sc.build()             # world, sensors, controllers, recorder, ... (a Run)
    result = sc.run(out="runs/flocking")   # the time series and final numbers, as murmind.bench returns them

or from the command line: `murmind run flocking.yaml --set vars.n=2000 --out runs/flocking` (see murmind.cli).

A scenario is YAML (with PyYAML installed) or JSON. Everything that has a registry name (scene
generators, field generators, placements, skills, sensors, extensions, channels, backends, latency
models, formatters, parsers, controllers, wake events, metrics, library operators, selection rules
and scores) is referred to by that name, so third-party plugins listed under `plugins` work
without code changes. Unknown keys and names are errors, with a suggestion.

Values: `vars` holds named values; any string "${expr}" elsewhere is replaced by the value of the
arithmetic expression (vars, `seed`, pi, sqrt, min, max, radians, ...). Overrides are dotted keys
into the file (`vars.n`, `environment.resources.length`, `agents.0.count` or `agents.flock.count`).

Expressions may build lists: `[[x - 0.6, 5.0, x + 0.6, 30.0] for x in rack_x]`, slices, len, sum, range.

Random draws use one generator, numpy.random.default_rng(seed), in a fixed order: for each agent
group in turn, first the `fraction` subsets (one rng.random(count) each), then random initial skill
parameters, then the placement, then the `count` subsets (rng.choice), then the group's `draws`
(per-agent values, in order); then for each object set its placement and its subsets (a
permutation each, unless the subset has its own `seed`); objects built later with `{call: ...}` that
take an `rng` argument get this generator (and the `run` while it is built, if they take it). Scene,
resource and placement generators get `seed` unless it is given.

Per-agent values: body values, type_id and skill parameters (list form) may be `{each: expr}`, an
expression evaluated elementwise over the group's draws, `index`, `count`, the body values and vars,
e.g. `radius: {each: "[0.10, 0.15, 0.22][kind] * jitter"}` (functions: where, min, max, sqrt, ...).

Build order: scene and resources, agents, the world, fields, initial skills, objects, regions,
extensions, sensors, lifecycle, libraries, controllers and cognition (backends, channel, wake
events), recorder, hooks.

Generations (`generations`): the episode runs `count` times with seeds from an expression, sharing
the backends and the per-agent skill libraries (`libraries`); between episodes each agent slot gets
a parent by a selection rule on a per-agent score, inherits its library and operators vary it.
Checkpoints (`checkpoint`) are saved after measurements; `murmind run --resume` continues from one
(murmind.checkpoint saves the world and what is attached to it; hooks are saved if they have
state_dict / load_state_dict).

Models (`models`): which agents ask which model of their backend, e.g. a LoRA adapter for a subset from
the start and for everyone later: `[{agents: [scouts], model: forager-lora-v1}, {at: 60, model:
forager-lora-v1}]`. A switch keeps each agent's formatter and parser and is written to the decision log.

Schedule (`schedule`): timed actions by name (kind action): obstacle (switch an obstacle on or off),
skill, kill, spawn, field, objects (add a set or remove one), region (add, change, remove), controller,
call. They apply at the first step boundary at or after their time, before the hooks.

Populations (`populations`): several variants of the scenario (each with its own dotted overrides) run
side by side in one process, each with its own world and output subfolder, sharing the backends;
paired populations use the same seeds, and so the same layouts, in every episode.

What does not fit a declarative file goes into a hook (`hooks`): a Python object with optional
`every` (simulated seconds) and `on_step(run)`, `sample(run) -> dict` (added to each measurement),
`result(run) -> dict` (added to the final numbers) and `close(run)`.
"""

from __future__ import annotations

import ast
import copy
import difflib
import importlib
import importlib.util
import inspect
import json
import math
import operator
import re
import sys
import types
import typing
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Union

import numpy as np

from murmind import registry


class ScenarioError(ValueError):
    """A scenario that cannot be built: unknown key or name, wrong type, bad value."""


def _hint(name, options) -> str:
    options = [str(o) for o in options]
    m = difflib.get_close_matches(str(name), options, n=1, cutoff=0.5)
    if m:
        return f"; did you mean {m[0]!r}?"
    return f"; expected one of: {', '.join(sorted(options))}" if options else ""


def _doc(default=MISSING, doc: str = "", factory=None):
    meta = {"doc": doc}
    if factory is not None:
        return field(default_factory=factory, metadata=meta)
    return field(default=default, metadata=meta)


# ---- schema ------------------------------------------------------------------------------------
@dataclass
class Component:
    """A registered plugin by name, with its options: `name` or `{type: name, option: value, ...}`.

    Options are the factory's keyword arguments, checked against its signature. An option value
    `{call: "module:attr", ...}` is replaced by the result of calling that object with the other
    keys (and `rng` if it takes one); `{ref: "module:attr"}` by the object itself. An option
    `<name>_file` reads a text file into option `<name>` (path relative to the scenario file,
    one trailing newline removed).
    """

    type: str
    options: dict = field(default_factory=dict)


@dataclass
class Obstacle:
    box: list = _doc(doc="[x0, y0, x1, y1]")
    name: str | None = _doc(None, "default obstacle<k>")
    active: bool = _doc(True, "false: switched off at the start")


@dataclass
class Environment:
    scene: Component | None = _doc(None, "scene generator (kind scene: open_arena, pillars, wall_with_gaps, ...); "
                                         "gets half_size and seed")
    boxes: list = _doc(doc="extra obstacles [[x0, y0, x1, y1], ...]", factory=list)
    resources: Component | None = _doc(None, "resource field for the ecology (kind field: uniform_resources, "
                                             "random_resources, patchy_resources; short: uniform, random, patchy)")
    obstacles: list[Obstacle] = _doc(doc="named boxes after `boxes`, which may start switched off and be switched by "
                                         "the schedule (action obstacle)", factory=list)
    navigation: dict | None = _doc(None, "shortest-path fields to goals: {goals: [[x, y] or [[x, y], ...], ...], cell, "
                                         "clearance, maps}; maps: lists of obstacle names, one map each (scene boxes "
                                         "and boxes are on every map); field k * len(goals) + g leads to goal g on map "
                                         "k; default one map with every box")


@dataclass
class FieldSpec:
    type: str = _doc(doc="field generator (kind field); returns values (h, w) or a ResourceField")
    cell: float = _doc(1.0, "cell size [m] when the generator returns plain values")
    update_hz: float | None = _doc(None, "how often a time-varying field is updated (default the generator's)")
    writable: bool = _doc(False, "agents may change it (field_add)")
    description: str = _doc("", "")
    options: dict = _doc(doc="generator options (any other key)", factory=dict)


@dataclass
class Body:
    """Each value may be per agent: {each: expr} (see agents[].draws)."""

    radius: float | dict = 0.15
    mass: float | dict = 1.0
    sense_radius: float | dict = 3.0
    turn_rate: float | dict = _doc(3.0, "max heading change [rad/s]")
    k_nearest: int | dict = 7


@dataclass
class Placement:
    shape: str = _doc("uniform", "uniform | disc | free | points | a registered placement (kind placement: sunflower, "
                                 "distribution, scatter, random_field, piles)")
    extent: float = _doc(1.0, "uniform: square of this fraction of half_size")
    box: list | None = _doc(None, "uniform / free: [x0, y0, x1, y1] instead")
    center: list = _doc(doc="disc / free: center [x, y]", factory=lambda: [0.0, 0.0])
    radius: float | None = _doc(None, "disc / free: radius")
    clearance: float = _doc(0.3, "free: distance kept from obstacles and walls")
    points: list | str | None = _doc(None, "points: [[x, y], ...] or a .npy file")
    options: dict = _doc(doc="registered placement: its options (any other key); it gets n, half_size, seed and rng "
                             "unless given", factory=dict)


@dataclass
class ObjectSet:
    count: int = _doc(doc="objects in this set")
    name: str | None = _doc(None, "default objects<k>; run.objects[name] holds their indices")
    shape: str = _doc("disc", "disc | box | a registered object shape (kind object_shape)")
    shape_args: dict = _doc(doc="options of a registered object shape", factory=dict)
    radius: float | list = _doc(0.2, "disc radius [m] (one value or one per object)")
    size: list | None = _doc(None, "box half extents [hx, hy] (or one pair per object)")
    mass: float | list = _doc(1.0, "[kg]")
    friction: float | list = _doc(0.5, "Coulomb coefficient against the ground")
    damping: float | list = _doc(1.0, "viscous [1/s]")
    angle: float | list = _doc(0.0, "[rad]")
    fixed: bool = _doc(False, "fixed objects do not move")
    type_id: int | list = _doc(0, "object type (regions and sensors can tell types apart)")
    placement: Placement = _doc(doc="as for agents; drawn after the agents' placements", factory=Placement)
    subsets: list[ObjectSubset] = _doc(doc="objects of this set with other properties (e.g. heavy ones), picked after "
                                           "its placement, in order", factory=list)


@dataclass
class ObjectSubset:
    name: str = _doc(doc="run.objects[name] holds their indices")
    count: int | None = _doc(None, "this many objects of the set")
    fraction: float | None = _doc(None, "round(fraction * count) objects of the set")
    select: str = _doc("random", "random (the first of a random permutation) | first")
    seed: int | None = _doc(None, "draw from default_rng(seed) instead of the scenario's generator")
    radius: float | None = None
    size: list | None = None
    mass: float | None = None
    friction: float | None = None
    damping: float | None = None
    angle: float | None = None
    type_id: int | None = None


@dataclass
class RegionArea:
    name: str = _doc(doc="unique")
    center: list = _doc(doc="disc center [x, y]", factory=lambda: [0.0, 0.0])
    radius: float = _doc(1.0, "disc radius [m]")
    box: list | None = _doc(None, "[x0, y0, x1, y1]: a box instead of a disc")
    polygon: list | None = _doc(None, "[[x, y], ...], or a list of such rings (even-odd rule: inner rings are holes)")
    shape: str | None = _doc(None, "a registered region shape (kind region_shape), with its options in args")
    args: dict = _doc(doc="options of a registered region shape", factory=dict)
    deliver: str | None = _doc(None, "null | count (count objects that enter) | remove (count and remove them)")
    released: bool = _doc(False, "deliver only objects nobody holds")
    types: list | None = _doc(None, "object types delivered (default all)")


@dataclass
class RegionsSpec:
    areas: list[RegionArea] = _doc(doc="the regions (a list given for `regions` is this list)", factory=list)
    credit_window: float = _doc(2.0, "a delivery is credited to the agents that held the object this recently [s]")
    log_capacity: int = _doc(1 << 16, "deliveries logged on the device between reads")


@dataclass
class SkillRef:
    name: str = _doc(doc="registered skill, preset (or model-facing tool name)")
    params: list | dict | str | None = _doc(None, "list (positional, rest 0), dict by name (rest default), "
                                                  "'genome' (random from the lifecycle genome) or {sample: file.npz, key}")


@dataclass
class Controller:
    type: str = _doc("model", "model | rule | a registered controller (kind controller; its options are the other "
                              "keys, and it gets run if it takes it)")
    backend: str | Component | None = _doc(None, "model: name in `backends` or a backend {type: mock|openai|function, ...}")
    formatter: Component | None = _doc(None, "model: observation formatter (kind formatter: json, text, chat); default "
                                             "json; chat takes images: <sensor name> (e.g. an image_camera)")
    parser: Component | None = _doc(None, "model: decision parser (kind parser: json, tool_calls); default plain JSON")
    max_tokens: int = 128
    model: str | None = _doc(None, "model: which model of the backend")
    name: str | None = _doc(None, "label in decision records")
    version: str | None = None
    call: str | None = _doc(None, "rule: 'module:fn', fn(agent_id, event, obs) -> Decision")
    skill: str | None = _doc(None, "rule: always answer with this skill call")
    options: dict = _doc(doc="registered controller: its options (any other key)", factory=dict)


@dataclass
class Subset:
    name: str = _doc(doc="name, usable in sensors.agents, failures.agents and hooks (run.groups)")
    count: int | None = _doc(None, "this many agents of the parent")
    fraction: float | None = _doc(None, "each agent of the group with this probability (groups only)")
    select: str = _doc("random", "count: random (rng.choice) | first (the parent's first ones, in its order)")
    type_id: int | dict | None = _doc(None, "a type or {each: expr}")
    body: dict = _doc(doc="body overrides", factory=dict)
    skill: str | SkillRef | None = None
    sensors: list = _doc(doc="sensors on these agents", factory=list)
    controller: Controller | None = None
    memory: dict | None = _doc(None, "initial memory of model-controlled agents")
    subsets: list[Subset] = _doc(doc="nested subsets", factory=list)


@dataclass
class Group:
    count: int = _doc(doc="agent slots")
    name: str | None = _doc(None, "default group<k>")
    alive: int | None = _doc(None, "alive at the start (the rest are free slots, e.g. for offspring); default all")
    type_id: int | dict | None = _doc(None, "default: the group's index; or {each: expr}")
    body: Body = _doc(doc="values or {each: expr}", factory=Body)
    placement: Placement = _doc(doc="", factory=Placement)
    draws: dict = _doc(doc="per-agent random values, name -> {uniform: [lo, hi]} | {normal: [mean, sd]} | "
                           "{integers: [lo, hi]} | {choice: [values], p: [weights]}, drawn in order after the "
                           "placement and the count subsets; {each: expr} values (body, type_id, skill params) "
                           "use them", factory=dict)
    skill: str | SkillRef = _doc("stop", "initial skill")
    sensors: list = _doc(doc="sensors (names or components) on these agents", factory=list)
    controller: Controller | None = _doc(None, "none: the agents just run their skill")
    memory: dict | None = None
    subsets: list[Subset] = _doc(doc="", factory=list)


@dataclass
class Skills:
    learned: list = _doc(doc="murmind.learned.learned_skill arguments: {name, policy (a policy file), params, description, "
                             "scale, termination, executor}; registered first, so presets may use them", factory=list)
    presets: list = _doc(doc="skillkit.preset arguments: {name, base, values, description, expose}", factory=list)
    composites: list = _doc(doc="skillkit.composite arguments: {name, steps, params, description}; a step may name a composite listed before it", factory=list)
    library: list = _doc(doc="skill library files (JSON lines, skillkit.save_library)", factory=list)
    playbooks: list = _doc(doc="skillkit.playbook arguments: {name, description, instructions, uses}", factory=list)
    folders: list = _doc(doc="Agent Skills folders (SKILL.md): a folder of skill folders, one skill folder or a SKILL.md",
                         factory=list)


@dataclass
class Cognition:
    mode: str = "async"
    check_hz: float = 10.0
    heartbeat: float = 10.0
    heartbeat_max: float | None = None
    heartbeat_growth: float = 2.0
    cooldown: float = 1.0
    neighbor_change: int = 3
    max_retries: int = 2
    max_neighbors_in_obs: int = 8
    log: bool | str | dict = _doc(False, "decision log: true (decisions.jsonl in the output dir), a path, or {path, "
                                         "observations, outcomes, meta, images: count | inline | files} "
                                         "(records.DecisionLog)")
    channel: dict | None = _doc(None, "message channel: comm.ChannelConfig fields (range, delay, drop, max_tokens), or "
                                      "{type: <kind channel>, ...}; it gets n_agents and seed")
    max_speed: float = 1.0
    skill_defaults: dict = _doc(doc="skill -> parameters used when a model omits them", factory=dict)
    observe_sensors: list = _doc(doc="sensors whose readings go into observations", factory=list)
    events: list = _doc(doc="wake sources (kind event: regions, object_seen, ...), in order; each gets run; `kind`: the "
                            "event kind they raise (default sensed)", factory=list)
    event_kinds: list = _doc(doc="event kinds to define: names, or {name, priority, description} "
                                 "(murmind.agents.event_kind)", factory=list)
    offer: dict | None = _doc(None, "skills offered per decision: {call: ...} or {ref: ...}, fn(agent, obs, event) -> "
                                    "names; default every tool, or the agent's library (libraries)")
    playbooks: str = _doc("full", "offered playbooks: full (their text) | progressive (read_skill on request)")
    playbook_keep: float = _doc(0.0, "progressive: seconds a read playbook stays in observations")


@dataclass
class PopulationRule:
    mode: str = _doc(doc="fixed (keep the number alive at size) | floor (refill below size) | cap (no births above "
                         "size) | logistic (growth r * N * (1 - N / size) per second, refilled where earned births "
                         "fall short)")
    size: int | None = _doc(None, "the target, minimum, maximum or capacity; fixed: default the number alive at the "
                                  "start")
    growth: float = _doc(0.05, "logistic: growth rate r [1/s]")
    parent: Component | None = _doc(None, "refill parent rule (kind parent: uniform, fitness {score}, tournament "
                                          "{score, k}, local {radius}); score: an attribute name or {type: <kind "
                                          "score>, ...}; default uniform")


@dataclass
class Lifecycle:
    genome: str | dict = _doc("forage", "'forage', 'declared' (the skill's declared parameters and bounds), "
                                        "{sigma_scale, fixed, bounds} (the same with options) or {call: 'module:fn', ...} "
                                        "returning an evolution.Genome")
    genomes: dict | None = _doc(None, "one genome per skill for a population running several skills: {skill: genome "
                                      "as above}")
    ready: str | dict | None = _doc(None, "reproduction rule (default energy >= reproduce_at): {attribute, at_least}, "
                                          "'module:fn' or {call: ...} / {ref: ...}: fn(world) -> (N,) bool")
    offspring_skill: str | dict | None = _doc(None, "the children's skill (default `skill`): 'inherit' (the parent's), "
                                                    "'module:fn' or {call: ...} / {ref: ...}: fn(world, parents, rng) -> "
                                                    "skill per child")
    skill: str = "forage"
    reproduce_at: float = 4.0
    birth_radius: float = 0.6
    rate_hz: float = 2.0
    reproduce: str | dict | None = _doc(None, "{call: ...} or 'module:fn': (params, energy, rng) -> (child, e_child, e_parent)")
    log: bool | str = _doc(False, "birth log: true (births.jsonl in the output dir) or a path")
    population: PopulationRule | str | None = _doc(None, "population policy (evolution.PopulationPolicy): a mode name "
                                                         "or {mode, size, growth, parent}; refilled births are logged "
                                                         "with refill: true")


@dataclass
class Metrics:
    every: float = _doc(1.0, "simulated seconds between measurements")
    log: list = _doc(doc="metrics (kind metric: order, groups, lifecycle, food, cognition, goal, ...)",
                     factory=lambda: ["order"])
    summary: dict = _doc(doc="final numbers: name -> last | mean | tail_mean | max | min | "
                             "{metric, reduce} | {metric, time_to: x}; default: last of every metric", factory=dict)


@dataclass
class Record:
    fps: float = 25.0
    fields: list | None = _doc(None, "recorded fields (default: recording.DEFAULT_FIELDS and recorded attributes)")
    sensors: list = _doc(doc="sensors whose outputs are recorded", factory=list)
    path: str = _doc("run.mrec", "relative to the output dir")
    maps: list = _doc(doc="world fields snapshotted (float16) with the frames", factory=list)
    map_every: int = _doc(1, "a map snapshot every this many frames")


@dataclass
class Failure:
    at: float = _doc(doc="simulated time [s]")
    fraction: float = _doc(doc="share of the agents that fail")
    agents: list | None = _doc(None, "group or subset names (default all)")
    action: str = _doc("stop", "stop (skill STOP) | kill")


@dataclass
class Action:
    at: float = _doc(doc="simulated time [s]; applied at the first step boundary at or after it, before the hooks")
    do: str = _doc(doc="action (kind action): obstacle, skill, kill, spawn, field, objects, region, controller, call")
    options: dict = _doc(doc="the action's options (any other key)", factory=dict)


@dataclass
class Population:
    name: str = _doc(doc="output subfolder and prefix of its final numbers")
    set: dict = _doc(doc="dotted overrides of the scenario for this population (as --set)", factory=dict)


@dataclass
class Populations:
    members: list[Population] = _doc(doc="the populations (a list given for `populations` is this list)", factory=list)
    paired: bool = _doc(True, "the same seed (and so the same layouts) for every population in every episode; "
                              "false: population k runs with seed + k")


@dataclass
class Transfer:
    enabled: bool = _doc(True, "false: no skill transfer (the section is kept)")
    triggers: list = _doc(doc="who sends (kind transfer_trigger): model (a share_skill tool for model controllers), "
                              "periodic {every, pick}", factory=lambda: ["model"])
    accept: Component | None = _doc(None, "acceptance rule (kind transfer_accept): lru {evict}, higher_score {margin}, "
                                          "probability {p}; default lru")
    max_tokens: int = _doc(512, "a skill whose message is longer is not sent")
    per_decision: int = _doc(1, "skills one decision (or one trigger) sends per agent")
    cooldown: float = _doc(0.0, "simulated seconds between two sends of an agent")
    wake: bool = _doc(False, "an accepted skill wakes the receiver (a message event)")
    score: Component | None = _doc(None, "each agent's own score, carried in its skill messages (kind score; for "
                                         "higher_score); default libraries.score, else deliveries")
    seed: int | None = _doc(None, "random draws of triggers and acceptance (default the episode seed)")


@dataclass
class ModelSwitch:
    agents: list | None = _doc(None, "group or subset names (default every agent with a model controller)")
    model: str | None = _doc(None, "a model of the agents' backend (e.g. a LoRA adapter, backends.<name>.adapters); "
                                   "null: the model the controller was declared with")
    version: str | None = _doc(None, "label in decision records")
    at: float = _doc(0.0, "simulated time [s]; 0: from the start")
    pending: str = _doc("drop", "answers in flight at the switch: drop (asked again) | land")
    wake: bool = _doc(False, "wake the switched agents at once")


@dataclass
class Libraries:
    base: list = _doc(doc="tools and playbooks every agent is offered")
    initial: list = _doc(doc="learned skills every library starts with", factory=list)
    max_skills: int = _doc(8, "most learned skills per library")
    memory: int = _doc(2, "generations of a lineage's own evidence the operators see")
    operators: list | None = _doc(None, "variation operators (kind operator: forget, summarize, chain), applied in "
                                        "order; default [forget, summarize, chain]")
    selection: Component | None = _doc(None, "generations: parent selection (kind selection: tournament, truncation); "
                                             "default tournament (k 3)")
    score: Component | None = _doc(None, "generations: each agent's score (kind score: deliveries, attribute); "
                                         "default deliveries")
    seed: int | None = _doc(None, "random draws of selection and operators (default the scenario seed)")
    near: float = _doc(0.05, "proposals closer than this to a registered skill are duplicates")
    bounds: dict | None = _doc(None, "parameter bounds for validating proposals")
    max_name: int = 64
    prune: bool = _doc(True, "unregister skills no library holds")
    log: bool | str = _doc(True, "one line per generation: true (generations.jsonl in the output dir), a path or false")
    tree: bool | str = _doc(True, "every skill that enters the pool: true (skill_tree.jsonl), a path or false")
    limits: dict | None = _doc(None, "bounds of new composites: max_blocks, max_alts, max_conds, max_repeat, max_depth, "
                                     "min_length, max_length, length (blocks | primitives), max_loop_time (seconds a "
                                     "loop runs at most); bounds above the global ones raise those "
                                     "(murmind.skilllearn.phases.limits)")
    transfer: Transfer | None = _doc(None, "skills sent between neighbors over the channel "
                                           "(murmind.skilllearn.SkillTransfer); needs cognition.channel")


@dataclass
class Generations:
    count: int = _doc(doc="episodes; libraries are selected, inherited and varied between them")
    seed: str | int = _doc("seed * 100000 + generation", "episode seed, an expression over seed, generation and vars")
    keep: bool = _doc(False, "write each episode's outputs (record, decision log) to g<k>/ in the output dir")


@dataclass
class Checkpoint:
    every: float | None = _doc(None, "save every this many simulated seconds (a multiple of metrics.every)")
    at: list = _doc(doc="save at these simulated times (multiples of metrics.every)", factory=list)
    path: str = _doc("checkpoints/t{t}.mckpt", "relative to the output dir; {t} is the time in seconds")
    in_flight: str = _doc("error", "model requests in flight at a real backend: error | drop (murmind.checkpoint)")


@dataclass
class Outputs:
    dir: str | None = _doc(None, "output directory (the CLI's --out)")
    metrics: str = "metrics.jsonl"
    result: str = "result.json"
    state: bool = _doc(False, "save the final agent state (state.npz)")
    skills: bool = _doc(False, "save the skill library (skills.jsonl)")


@dataclass
class Spec:
    world: dict = _doc(doc="WorldConfig fields except seed and ecology: half_size (required), physics_hz, skill_hz, "
                           "neighbor_capacity, k_contact, c_contact, k_drive, ground_damping, device, cuda_graph")
    agents: list[Group] = _doc(doc="agent groups, in id order")
    duration: float = _doc(doc="simulated seconds")
    name: str = "scenario"
    description: str = ""
    seed: int = 0
    vars: dict = _doc(doc="named values for ${expressions}", factory=dict)
    plugins: list = _doc(doc="modules (or .py files) to import first; they register their plugins", factory=list)
    environment: Environment = _doc(doc="", factory=Environment)
    fields: dict[str, FieldSpec] = _doc(doc="extra fields over the arena, name -> field", factory=dict)
    objects: list[ObjectSet] = _doc(doc="objects agents push, grasp and carry (murmind.objects), in index order",
                                    factory=list)
    object_config: dict | None = _doc(None, "objects.ObjectConfig fields (capacity defaults to the objects declared)")
    regions: RegionsSpec | None = _doc(None, "named areas with membership events and object delivery (murmind.regions); "
                                             "a list is the areas")
    extensions: list = _doc(doc="world extensions (kind extension), installed in order; each gets run if it takes it",
                            factory=list)
    skills: Skills = _doc(doc="learned skills, presets, composites and libraries to register", factory=Skills)
    sensors: list = _doc(doc="sensors; components with extra keys agents (names) or types (type ids)", factory=list)
    backends: dict[str, Component] = _doc(doc="named model backends shared by controllers", factory=dict)
    cognition: Cognition | None = _doc(None, "event-driven controllers (created when some agents have a controller)")
    ecology: dict | None = _doc(None, "ecology.EcologyConfig fields (energy); {} for the defaults")
    lifecycle: Lifecycle | None = None
    libraries: Libraries | None = _doc(None, "per-agent skill libraries (murmind.skilllearn.SkillLibraries), offered "
                                             "to the model controllers; inherited at births with a lifecycle")
    generations: Generations | None = _doc(None, "repeat the episode; libraries evolve between episodes")
    checkpoint: Checkpoint | None = _doc(None, "save the world at measurement times (murmind.checkpoint); "
                                               "`murmind run --resume` continues from one")
    metrics: Metrics = _doc(doc="", factory=Metrics)
    record: Record | None = None
    failures: list[Failure] = _doc(doc="", factory=list)
    models: list[ModelSwitch] = _doc(doc="which agents use which model of their backend, from the start and at given times "
                                         "(in order; a later entry wins)", factory=list)
    schedule: list[Action] = _doc(doc="timed actions, in time order (entries at the same time in file order)",
                                  factory=list)
    populations: Populations | None = _doc(None, "several populations of this scenario run side by side in one "
                                                 "process, sharing the backends; a list is the members")
    hooks: list = _doc(doc="'module', 'module:factory' or {call: ..., options}; see the module docstring", factory=list)
    outputs: Outputs = _doc(doc="", factory=Outputs)


# ---- validation --------------------------------------------------------------------------------
def _tname(tp) -> str:
    if isinstance(tp, type):
        return tp.__name__
    return str(tp).replace("typing.", "")


def _kind(v) -> str:
    return {dict: "a mapping", list: "a list", str: "a string", bool: "a boolean", type(None): "null"}.get(
        type(v), "a number" if isinstance(v, (int, float)) else type(v).__name__)


def _check(tp, v, path: str):
    if tp is Any:
        return v
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (Union, types.UnionType):
        if v is None:
            if type(None) in args:
                return None
            raise ScenarioError(f"{path}: must not be null")
        arms = [a for a in args if a is not type(None)]
        def fits(a):
            o = typing.get_origin(a) or a
            if isinstance(v, dict):
                return o is dict or (isinstance(o, type) and hasattr(o, "__dataclass_fields__"))
            if isinstance(v, list):
                return o is list
            if isinstance(v, bool):
                return o is bool
            if isinstance(v, (int, float)):
                return o in (int, float)
            return o is str or (o is Component and isinstance(v, str))
        for a in arms:
            if fits(a):
                return _check(a, v, path)
        raise ScenarioError(f"{path}: expected {' or '.join(_tname(a) for a in arms)}, got {_kind(v)} ({v!r})")
    if tp is Component:
        return _component(v, path)
    if isinstance(tp, type) and hasattr(tp, "__dataclass_fields__"):
        return _make(tp, v, path)
    if origin is list or tp is list:
        if not isinstance(v, list):
            raise ScenarioError(f"{path}: expected a list, got {_kind(v)}")
        return [_check(args[0], x, f"{path}.{i}") for i, x in enumerate(v)] if args else v
    if origin is dict or tp is dict:
        if not isinstance(v, dict):
            raise ScenarioError(f"{path}: expected a mapping, got {_kind(v)}")
        return {k: _check(args[1], x, f"{path}.{k}") for k, x in v.items()} if args else v
    if tp is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ScenarioError(f"{path}: expected a number, got {_kind(v)} ({v!r})")
        return v
    if tp is int:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ScenarioError(f"{path}: expected an integer, got {_kind(v)} ({v!r})")
        return v
    if tp in (str, bool) and not isinstance(v, tp):
        raise ScenarioError(f"{path}: expected {'a string' if tp is str else 'true or false'}, got {_kind(v)} ({v!r})")
    return v


def _join(path: str, k) -> str:
    return f"{path}.{k}" if path else str(k)


def _make(cls, d, path: str):
    if not isinstance(d, dict):
        raise ScenarioError(f"{path or 'scenario'}: expected a mapping, got {_kind(d)} ({d!r})")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    d = dict(d)
    if "options" in names and cls is not Component:  # free keys go to options
        d["options"] = {**d.get("options", {}), **{k: d.pop(k) for k in list(d) if k not in names}}
    for k in d:
        if k not in names:
            raise ScenarioError(f"{path or 'scenario'}: unknown key {k!r}{_hint(k, names)}")
    for f in fields(cls):
        if f.name not in d and f.default is MISSING and f.default_factory is MISSING:
            raise ScenarioError(f"{path or 'scenario'}: missing required key {f.name!r}")
    obj = cls(**{k: _check(hints[k], v, _join(path, k)) for k, v in d.items()})
    obj.__dict__["_given"] = tuple(d)  # the keys the file gave (not defaults)
    return obj


def _component(v, path: str) -> Component:
    if isinstance(v, str):
        return Component(v)
    if not isinstance(v, dict) or "type" not in v:
        raise ScenarioError(f"{path}: expected a name or a mapping with 'type', got {v!r}")
    d = dict(v)
    t = d.pop("type")
    if not isinstance(t, str):
        raise ScenarioError(f"{path}.type: expected a name, got {t!r}")
    return Component(t, d)


def _accepts(fn) -> tuple[set, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return set(), True
    ps = sig.parameters.values()
    return {p.name for p in ps if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}, \
        any(p.kind == p.VAR_KEYWORD for p in ps)


def _check_options(fn, options: dict, path: str, injected: tuple = ()) -> None:
    names, anything = _accepts(fn)
    if anything:
        return
    names -= set(injected)
    for k in options:
        base = k[:-5] if k.endswith("_file") and k not in names else k
        if base not in names:
            raise ScenarioError(f"{path}: {getattr(fn, '__name__', fn)} has no option {k!r}{_hint(k, sorted(names))}")


def _lookup(kind: str, name: str, path: str, aliases: tuple = ()):
    for n in (name, *(a.format(name) for a in aliases)):
        if registry.has(kind, n):
            return registry.get(kind, n)
    raise ScenarioError(f"{path}: no {kind} named {name!r}{_hint(name, registry.names(kind))}")


def _import(target: str, path: str, base: Path | None = None):
    mod, _, attr = target.partition(":")
    if mod.endswith(".py"):  # a file, relative to the scenario file
        _import_plugin(mod, base or Path.cwd(), path)
        m = sys.modules[f"murmind_plugin_{Path(mod).stem}"]
    else:
        try:
            m = importlib.import_module(mod)
        except ImportError as e:
            raise ScenarioError(f"{path}: cannot import {mod!r} ({e})") from None
    if not attr:
        return m
    obj = m
    for a in attr.split("."):
        if not hasattr(obj, a):
            raise ScenarioError(f"{path}: {mod} has no {attr!r}{_hint(a, [x for x in dir(obj) if not x.startswith('_')])}")
        obj = getattr(obj, a)
    return obj


def _import_plugin(p: str, base: Path, path: str) -> None:
    if p.endswith(".py"):
        f = (base / p).resolve()
        if not f.exists():
            raise ScenarioError(f"{path}: no file {f}")
        name = f"murmind_plugin_{f.stem}"
        if name in sys.modules:
            return
        spec = importlib.util.spec_from_file_location(name, f)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    else:
        _import(p, path)


# ---- expressions -------------------------------------------------------------------------------
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "atan2", "exp", "log", "log10", "radians",
                                        "degrees", "floor", "ceil", "hypot")}
_FUNCS.update(min=min, max=max, abs=abs, round=round, int=int, float=float, len=len, range=range, sum=sum)
# per-agent values ({each: expr}): the same names, elementwise over arrays
_NP_FUNCS = {**{k: getattr(np, k) for k in ("sqrt", "sin", "cos", "tan", "exp", "log", "log10", "radians", "degrees",
                                           "floor", "ceil", "hypot", "abs", "round", "where", "clip")},
             "atan2": np.arctan2, "min": np.minimum, "max": np.maximum, "len": len, "range": range, "sum": sum,
             "int": lambda x: np.asarray(x).astype(np.int64), "float": lambda x: np.asarray(x, np.float64)}
_CONST = {"pi": math.pi, "e": math.e, "inf": math.inf}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Eq: operator.eq, ast.NotEq: operator.ne,
        ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def evaluate(expr: str, names: dict, path: str = "expression", funcs: dict | None = None):
    """Value of an arithmetic expression over `names` (no attribute access, no other calls). Lists, list
    comprehensions ([2 * x for x in range(4) if x != 1]), indexing and slicing are allowed; a list indexed by an
    array gives an array. `funcs` replaces the functions (e.g. elementwise ones for per-agent values)."""
    funcs = _FUNCS if funcs is None else funcs
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ScenarioError(f"{path}: cannot parse {expr!r} ({e.msg})") from None

    def bind(t, v, scope):
        if isinstance(t, ast.Name):
            scope[t.id] = v
        elif isinstance(t, (ast.Tuple, ast.List)):
            vs = list(v)
            if len(vs) != len(t.elts):
                raise ScenarioError(f"{path}: cannot unpack {v!r} into {ast.unparse(t)!r}")
            for a, b in zip(t.elts, vs):
                bind(a, b, scope)
        else:
            raise ScenarioError(f"{path}: {ast.unparse(t)!r} is not allowed as a loop variable")

    def ev(n, scope):
        if isinstance(n, ast.Expression):
            return ev(n.body, scope)
        if isinstance(n, ast.Constant) and (n.value is None or isinstance(n.value, (int, float, str, bool))):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in scope:
                return scope[n.id]
            if n.id in _CONST:
                return _CONST[n.id]
            raise ScenarioError(f"{path}: unknown name {n.id!r} in {expr!r}{_hint(n.id, [*scope, *_CONST])}")
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left, scope), ev(n.right, scope))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand, scope))
        if isinstance(n, ast.BoolOp):
            vals = [ev(x, scope) for x in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare) and all(type(o) in _OPS for o in n.ops):
            left, out = ev(n.left, scope), True
            for o, c in zip(n.ops, n.comparators):
                right = ev(c, scope)
                r = _OPS[type(o)](left, right)
                if isinstance(r, np.ndarray):  # elementwise (per-agent values)
                    out = r if out is True else out & r
                elif not r:
                    return False
                left = right
            return out
        if isinstance(n, ast.IfExp):
            return ev(n.body, scope) if ev(n.test, scope) else ev(n.orelse, scope)
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x, scope) for x in n.elts]
        if isinstance(n, ast.ListComp):
            out = []

            def gen(k, sc):
                if k == len(n.generators):
                    out.append(ev(n.elt, sc))
                    return
                g = n.generators[k]
                for v in ev(g.iter, sc):
                    inner = dict(sc)
                    bind(g.target, v, inner)
                    if all(ev(c, inner) for c in g.ifs):
                        gen(k + 1, inner)

            gen(0, scope)
            return out
        if isinstance(n, ast.Slice):
            return slice(*(None if x is None else ev(x, scope) for x in (n.lower, n.upper, n.step)))
        if isinstance(n, ast.Subscript):
            v, i = ev(n.value, scope), ev(n.slice, scope)
            if isinstance(v, list) and isinstance(i, np.ndarray):
                return np.asarray(v)[i]
            return v[i]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id not in funcs:
                raise ScenarioError(f"{path}: unknown function {n.func.id!r}{_hint(n.func.id, funcs)}")
            return funcs[n.func.id](*[ev(a, scope) for a in n.args])
        raise ScenarioError(f"{path}: {ast.unparse(n)!r} is not allowed in an expression")

    try:
        return ev(tree, dict(names))
    except ScenarioError:
        raise
    except (TypeError, ValueError, IndexError, KeyError, ZeroDivisionError, OverflowError) as e:
        raise ScenarioError(f"{path}: {expr!r}: {e}") from None


_FULL = re.compile(r"^\$\{(.*)\}$", re.S)
_PART = re.compile(r"\$\{(.*?)\}")


def _substitute(v, names: dict, path: str):
    if isinstance(v, dict):
        return {k: _substitute(x, names, f"{path}.{k}" if path else str(k)) for k, x in v.items()}
    if isinstance(v, list):
        return [_substitute(x, names, f"{path}.{i}") for i, x in enumerate(v)]
    if isinstance(v, str) and "${" in v:
        m = _FULL.match(v)
        if m:
            return evaluate(m.group(1), names, path)
        return _PART.sub(lambda mm: str(evaluate(mm.group(1), names, path)), v)
    return v


def resolve(raw: dict) -> tuple[dict, dict]:
    """Vars in order (each may use `seed` and earlier vars), then every ${expr} in the rest."""
    seed = raw.get("seed", 0)
    names = {"seed": seed}
    vs = raw.get("vars") or {}
    if not isinstance(vs, dict):
        raise ScenarioError("vars: expected a mapping")
    for k, v in vs.items():
        names[k] = _substitute(v, names, f"vars.{k}")
    out = {k: (v if k in ("vars", "populations") else _substitute(v, names, k)) for k, v in raw.items()}
    out["vars"] = {k: names[k] for k in vs}
    return out, names


# ---- files and overrides -----------------------------------------------------------------------
def _yaml():
    try:
        import yaml
    except ImportError:
        raise ScenarioError("reading YAML needs PyYAML (pip install 'murmind[yaml]'); JSON files always work") from None

    class Loader(yaml.SafeLoader):
        pass

    # YAML 1.1 reads 1e-3 or 2.0e4 as strings; read them as numbers
    Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(
        r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)(?:[eE][-+]?[0-9]+)$|^[-+]?(?:[0-9][0-9_]*)\.[0-9_]*$"
        r"|^[-+]?\.[0-9_]+$|^[-+]?\.(?:inf|Inf|INF)$|^\.(?:nan|NaN|NAN)$"), list("-+0123456789."))
    return yaml, Loader


def read(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        yaml, loader = _yaml()
        d = yaml.load(text, Loader=loader)
    else:
        d = json.loads(text)
    if not isinstance(d, dict):
        raise ScenarioError(f"{p}: a scenario is a mapping at the top level")
    return d


def parse_value(s: str):
    """A command-line value: JSON if it parses (numbers, true, [1, 2], {...}), else the string."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {"none": None, "null": None}.get(s.lower(), s) if s.lower() in ("none", "null") else s


def _step_into(node, part: str, key: str, create: bool):
    if isinstance(node, list):
        if part.lstrip("-").isdigit():
            i = int(part)
            if not -len(node) <= i < len(node):
                raise ScenarioError(f"override {key!r}: no item {i} (the list has {len(node)})")
            return i
        named = [x.get("name") for x in node if isinstance(x, dict)]
        if part in named:
            return named.index(part)
        raise ScenarioError(f"override {key!r}: no item named {part!r}{_hint(part, [n for n in named if n])}")
    if isinstance(node, dict):
        if part not in node and create:
            node[part] = {}
        return part
    raise ScenarioError(f"override {key!r}: cannot go into {_kind(node)} at {part!r}")


def set_key(raw: dict, key: str, value) -> None:
    parts = key.split(".")
    node = raw
    for part in parts[:-1]:
        k = _step_into(node, part, key, True)
        if node[k] is None:
            node[k] = {}
        node = node[k]
    node[_step_into(node, parts[-1], key, False)] = value


def get_key(raw: dict, key: str, default=None):
    node = raw
    for part in key.split("."):
        try:
            node = node[_step_into(node, part, key, False)]
        except (ScenarioError, KeyError, TypeError):
            return default
    return node


# ---- scenario ----------------------------------------------------------------------------------
def load(src: str | Path | dict, overrides: dict | None = None) -> Scenario:
    """A scenario from a file (YAML or JSON) or a dict, with dotted-key overrides; validated. A name that is not a
    file, such as "flocking", is looked up among the scenarios that ship with Murmind (murmind.scenarios)."""
    if not isinstance(src, dict) and not Path(src).exists():
        from murmind import scenarios

        found = scenarios.find(str(src))
        if found is None and not Path(src).suffix and len(Path(src).parts) == 1:
            raise FileNotFoundError(f"no scenario file or bundled scenario {str(src)!r} "
                                    f"(bundled: {', '.join(scenarios.names())})")
        src = found or src
    if isinstance(src, dict):
        raw, base, source = copy.deepcopy(src), Path.cwd(), None
    else:
        raw, base, source = read(src), Path(src).resolve().parent, str(src)
    return Scenario(raw, base, source, overrides)


class Scenario:
    def __init__(self, raw: dict, base_dir: Path, source: str | None = None, overrides: dict | None = None):
        raw = copy.deepcopy(raw)
        for k, v in (overrides or {}).items():
            set_key(raw, k, v)
        self.raw, self.base_dir, self.source = raw, Path(base_dir), source
        _builtins()
        for i, p in enumerate(raw.get("plugins") or []):
            _import_plugin(p, self.base_dir, f"plugins.{i}")
        values, self.names = resolve(raw)
        if isinstance(values.get("regions"), list):
            values["regions"] = {"areas": values["regions"]}
        if isinstance(values.get("populations"), list):
            values["populations"] = {"members": values["populations"]}
        self.spec: Spec = _make(Spec, values, "")
        _validate(self)
        self.populations: list[tuple[str, Scenario]] = []
        if self.spec.populations is not None:
            self.populations = _populations(self)

    @property
    def name(self) -> str:
        return self.spec.name

    def get(self, key: str, default=None):
        return get_key(self.raw, key, default)

    def with_overrides(self, overrides: dict) -> Scenario:
        return Scenario(self.raw, self.base_dir, self.source, overrides)

    def path(self, p: str) -> Path:
        return (self.base_dir / p) if not Path(p).is_absolute() else Path(p)

    def build(self, out: str | Path | None = None, write: bool = True) -> Run:
        """The world and everything attached to it. With `write`, the files of `outputs`, `record`,
        `cognition.log` and `lifecycle.log` go to `out` (default outputs.dir, else the current dir)."""
        return Run(self, out if out is not None else self.spec.outputs.dir, write)

    def task(self, keys=()) -> ScenarioTask:
        return ScenarioTask(self, keys)

    def run(self, out: str | Path | None = None, device: str | None = None, verbose: bool = False,
            resume: str | Path | None = None) -> dict:
        """Run once (murmind.bench.run) and return its time series and final numbers; with `out`, write them.
        With `generations`, run every generation (see run_generations); with `populations`, every population side by
        side (see run_populations). `resume`: a checkpoint to continue from."""
        from murmind import bench

        out = out if out is not None else self.spec.outputs.dir
        device = device or self.spec.world.get("device", "cuda:0")
        if self.populations:
            if resume is not None:
                raise ScenarioError("resume: not with populations (resume each population's checkpoint with its "
                                    "overrides)")
            return self.run_populations(out, device, verbose)
        if self.spec.generations is not None:
            if resume is not None:
                raise ScenarioError("resume: not with generations")
            return self.run_generations(out, device, verbose)
        task = ScenarioTask(self, (), out=out)
        if resume is not None:
            r = task.resume(str(resume), device, verbose)
        else:
            r = bench.run(task, {}, seed=self.spec.seed, device=device, sample_every=self.spec.metrics.every,
                          verbose=verbose)
        if out is not None:
            self._write(Path(out), r)
        return r

    def _write(self, o: Path, r: dict) -> None:
        o.mkdir(parents=True, exist_ok=True)
        with open(o / self.spec.outputs.metrics, "w") as f:
            for row in r["series"]:
                f.write(json.dumps(row) + "\n")
        (o / self.spec.outputs.result).write_text(json.dumps({k: v for k, v in r.items() if k != "series"}, indent=1))
        (o / "scenario.json").write_text(json.dumps(self.raw, indent=1))

    def run_generations(self, out: str | Path | None = None, device: str = "cuda:0", verbose: bool = False) -> dict:
        """Episodes one after the other (generations.count), each with seed generations.seed, sharing the backends and
        the per-agent skill libraries. After each: every agent's decisions join its lineage's evidence, one line goes
        to the libraries' log (the episode's final numbers as `metric`, decisions, wakes, scores, timing), and each
        agent slot of the next episode gets a parent by `libraries.selection` on `libraries.score`, inherits its
        library and the operators vary it."""
        import time

        from murmind import bench

        t_run = time.perf_counter()
        ev = _Evolution(self, out, {})
        try:
            for g in range(self.spec.generations.count):
                t0 = time.perf_counter()
                task, seed_g = ev.task(g)
                r = bench.run(task, {}, seed=seed_g, device=device, sample_every=self.spec.metrics.every)
                ev.after(g, r, time.perf_counter() - t0, verbose)
        finally:
            ev.close()
            ev.close_backends()
        return ev.finish(time.perf_counter() - t_run)

    def run_populations(self, out: str | Path | None = None, device: str = "cuda:0", verbose: bool = False) -> dict:
        """Every population (`populations`) in this process, side by side: each has its own world and output
        subfolder <out>/<name>, all share the backends (one instance per backend, so the model servers see the load
        of every population). The population furthest behind in simulated time takes the next step (one measurement
        interval). With generations, every generation runs the populations side by side, each with its own
        libraries. Returns the final numbers as <name>/<metric> and each population's own result."""
        import time

        o = Path(out) if out is not None else None
        if o is not None:
            o.mkdir(parents=True, exist_ok=True)
            (o / "scenario.json").write_text(json.dumps(self.raw, indent=1))
        pops = self.populations
        backends: dict = {}
        specs: dict = {}  # backend name -> configuration, shared by the populations
        t_run = time.perf_counter()
        results: dict = {}
        if pops[0][1].spec.generations is None:
            tasks = []
            for name, psc in pops:
                shared = {"backends": backends, "backend_specs": specs, "seed": self.spec.seed, "population": name}
                tasks.append((ScenarioTask(psc, (), out=(o / name) if o is not None else None, shared=shared),
                              psc.spec.seed, psc.spec.metrics.every))
            try:
                rs = _lockstep(tasks, device, verbose, [n for n, _ in pops])
                for (name, psc), (task, _, _), r in zip(pops, tasks, rs):
                    run = task.last_run
                    if run.libraries is not None:
                        run.libraries.close()
                    results[name] = r
                    if o is not None:
                        psc._write(o / name, r)
            finally:
                _close_backends(backends)
        else:
            evs = [_Evolution(psc, (o / name) if o is not None else None, backends, name, specs) for name, psc in pops]
            try:
                for g in range(pops[0][1].spec.generations.count):
                    t0 = time.perf_counter()
                    tasks = [(*ev.task(g), psc.spec.metrics.every) for ev, (_, psc) in zip(evs, pops)]
                    rs = _lockstep(tasks, device, False, [n for n, _ in pops])
                    for ev, r in zip(evs, rs):
                        ev.after(g, r, time.perf_counter() - t0, verbose)
            finally:
                for ev in evs:
                    ev.close()
                _close_backends(backends)
            wall = time.perf_counter() - t_run
            results = {name: ev.finish(wall) for (name, _), ev in zip(pops, evs)}
        wall = time.perf_counter() - t_run
        flat = {f"{name}/{k}": v for name, r in results.items() for k, v in r["result"].items()}
        sim = sum(r.get("generations", 1) * psc.spec.duration for (_, psc), r in zip(pops, results.values()))
        out_r = {"task": self.name, "seed": self.spec.seed, "result": flat,
                 "series": [{"population": name, **row} for name, r in results.items() for row in r["series"]],
                 "populations": {name: {k: v for k, v in r.items() if k != "series"} for name, r in results.items()},
                 "wall_s": round(wall, 2), "realtime_factor": round(sim / max(wall, 1e-9), 2)}
        if o is not None:
            (o / self.spec.outputs.result).write_text(json.dumps({k: v for k, v in out_r.items() if k != "series"},
                                                                 indent=1, default=float))
        return out_r


def _close_backends(backends: dict) -> None:
    for b in backends.values():
        if hasattr(b, "close"):
            b.close()


def _lockstep(tasks: list, device: str, verbose: bool, names: list) -> list[dict]:
    """Run episodes side by side, as murmind.bench.run runs one: tasks are (task, seed, sample_every); the episode
    furthest behind in simulated time steps next, one measurement interval."""
    import time

    from murmind.bench.core import _round

    eps = []
    for task, seed, every in tasks:
        ep = task.build({}, seed, device)
        eps.append({"ep": ep, "seed": seed, "every": every, "task": task})
    for e in eps:
        w = e["ep"].world
        w.step(1)
        w.sync()
        e["series"] = [{"t": 0.0, **_round(e["ep"].sample())}]
    t0 = time.perf_counter()
    while True:
        left = [e for e in eps if e["ep"].world.time < e["ep"].seconds - 1e-9]
        if not left:
            break
        e = min(left, key=lambda x: x["ep"].world.time)
        ep, w = e["ep"], e["ep"].world
        dt = min(e["every"], ep.seconds - w.time)
        (ep.step or (lambda dt: w.step(int(round(dt * w.cfg.physics_hz)))))(dt)
        w.sync()
        row = {"t": round(w.time, 3), **_round(ep.sample())}
        e["series"].append(row)
        if verbose:
            print(json.dumps({"population": names[eps.index(e)], **row}), flush=True)
    wall = time.perf_counter() - t0
    out = []
    for e in eps:
        ep = e["ep"]
        result = _round(ep.summarize(e["series"]))
        if ep.close:
            ep.close()
        out.append({"task": e["task"].name, "params": {"fail_fraction": 0.0, "fail_at": 0.0}, "seed": e["seed"],
                    "result": result, "series": e["series"], "wall_s": round(wall, 2),
                    "realtime_factor": round(ep.seconds / max(wall, 1e-9), 2), **ep.info})
    return out


class _Evolution:
    """The generations of one scenario: libraries, selection, the per-generation log and the curve."""

    def __init__(self, sc: Scenario, out, backends: dict, population: str | None = None, specs: dict | None = None):
        s = sc.spec
        self.sc, self.s = sc, s
        self.o = o = Path(out) if out is not None else None
        if o is not None:
            o.mkdir(parents=True, exist_ok=True)
            (o / "scenario.json").write_text(json.dumps(sc.raw, indent=1))
        n = sum(g.count for g in s.agents)
        self.libs = make_libraries(sc, n, o)
        sel = s.libraries.selection
        self.select = registry.get("selection", sel.type)(**_resolve_options(sc, sel.options, None)) if sel is not None \
            else registry.get("selection", "tournament")()
        self.shared = {"libraries": self.libs, "backends": backends, "seed": s.seed}
        if population is not None:
            self.shared.update(population=population, backend_specs=specs if specs is not None else {})
        self.curve, self.r, self.task_g = [], None, None

    def task(self, g: int):
        seed_g = _episode_seed(self.sc, g)
        self.shared["generation"] = g
        self.seed_g = seed_g
        o, keep = self.o, self.s.generations.keep
        self.task_g = ScenarioTask(self.sc, (), out=(o / f"g{g:04d}") if (o is not None and keep) else None,
                                   shared=self.shared)
        return self.task_g, seed_g

    def after(self, g: int, r: dict, wall: float, verbose: bool) -> None:
        s, libs = self.s, self.libs
        self.r = r
        run = self.task_g.last_run
        scores = np.asarray(_score(self.sc, run), float)
        cog = run.cognition
        stats = dict(cog.stats) if cog is not None else {}
        if run.decision_log is not None and run.decision_log.rows is not None:
            libs.observe(run.decision_log.rows)
        timing = next((b.timing for b in self.shared["backends"].values() if hasattr(b, "timing")), None)
        alive = run.world.alive.numpy() > 0
        calls = np.asarray(cog.calls, float) if cog is not None else None
        self.trade = tradeoff(s.duration, wall, calls, alive, libs)
        calls_row = call_numbers(s.duration, calls, alive) if calls is not None else {}
        row = libs.record(metric=r["result"], **calls_row, decisions=stats.get("decisions"), wakes=stats.get("wakes"),
                          invalid=stats.get("invalid"), by_event=stats.get("by_event"),
                          score={"mean": round(float(scores.mean()), 3), "max": float(scores.max()) if
                                 not float(scores.max()).is_integer() else int(scores.max()),
                                 "zero": int((scores == 0).sum())},
                          sim_seconds=s.duration, wall_s=round(wall, 2), timing=timing)
        self.curve.append({"generation": g, "seed": self.seed_g, **r["result"], "decisions": stats.get("decisions"),
                           "distinct_skills": row["library"]["distinct"], "mean_library": row["library"]["mean_size"]})
        if verbose:
            pre = {"population": self.shared["population"]} if "population" in self.shared else {}
            print(json.dumps({**pre, "generation": g, **r["result"], "library": row["library"]["mean_size"],
                              "distinct": row["library"]["distinct"], "new": len(row["new"])}), flush=True)
        if g < s.generations.count - 1:
            libs.next_generation(scores, self.select, calls=calls)

    def close(self) -> None:
        self.libs.close()

    def close_backends(self) -> None:
        _close_backends(self.shared["backends"])

    def finish(self, wall: float) -> dict:
        s, libs, o, G = self.s, self.libs, self.o, self.s.generations
        summary = {"generations": G.count, "curve": self.curve, "final_library": dict(libs.frequencies().most_common()),
                   "pool": len(libs.pool)}
        r = self.r
        res = {**r["result"], **(getattr(self, "trade", None) or {})}
        summary["tradeoff"] = getattr(self, "trade", None)
        if o is not None:
            (o / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
            (o / s.outputs.result).write_text(json.dumps({"result": res, **summary}, indent=1, default=float))
        return {"task": self.sc.name, "seed": s.seed, "result": res, "series": self.curve,
                "generations": G.count, "wall_s": round(wall, 2),
                "realtime_factor": round(G.count * s.duration / max(wall, 1e-9), 2)}


def call_numbers(sim_s: float, calls, alive) -> dict:
    """Model calls per living robot per simulated minute, and simulated seconds per call of one robot."""
    alive = np.asarray(alive, bool)[: len(calls)]
    c = np.asarray(calls, float)[alive]
    total = float(c.sum())
    return {"calls_per_min": round(60.0 * total / max(len(c), 1) / sim_s, 4) if sim_s > 0 else None,
            "call_interval_s": round(sim_s * len(c) / total, 3) if total else None}


def tradeoff(sim_s: float, wall_s: float, calls, alive, libs=None) -> dict:
    """The numbers of the score-versus-calls trade-off of one episode or window: model calls per robot per simulated
    minute, simulated seconds per call of one robot (call_interval_s), wall-clock speed (realtime_factor), the share
    of living robots holding a skill judged worse than its reference (bad_share, with a SkillValue) and the
    effective number of library genotypes (with libraries)."""
    out = call_numbers(sim_s, calls, alive) if calls is not None else {}
    out["realtime_factor"] = round(sim_s / wall_s, 3) if wall_s > 0 else None
    if libs is not None:
        ids = [a for a in range(libs.n) if a < len(alive) and alive[a]]
        val = getattr(libs, "value", None)
        if val is not None and ids:
            out["bad_share"] = round(sum(1 for a in ids if any(val.worse(a, k) for k in libs.libs[a])) / len(ids), 4)
        if libs.diversity:
            from murmind.skilllearn.diversity import diversity

            out["effective_genotypes"] = diversity(libs, alive[: libs.n])["effective_genotypes"]
    return out


def make_libraries(sc: Scenario, n: int, out: Path | None):
    """The per-agent skill libraries of the `libraries` section (murmind.skilllearn.SkillLibraries)."""
    from murmind.skilllearn import SkillLibraries

    L = sc.spec.libraries
    ops = None
    if L.operators is not None:
        ops = []
        for o in L.operators:
            c = _check(Component, o, "operator")
            ops.append(registry.get("operator", c.type)(**_resolve_options(sc, c.options, None)))

    def path(v, default):
        if not v or out is None and not (isinstance(v, str) and Path(v).is_absolute()):
            return None
        p = default if v is True else v
        out.mkdir(parents=True, exist_ok=True)
        return str(out / p) if not Path(p).is_absolute() else p

    return SkillLibraries(n, L.base, operators=ops, max_skills=L.max_skills, memory=L.memory,
                          seed=sc.spec.seed if L.seed is None else L.seed, initial=L.initial, near=L.near, bounds=L.bounds,
                          log_path=path(L.log, "generations.jsonl"), tree_path=path(L.tree, "skill_tree.jsonl"),
                          max_name=L.max_name, prune=L.prune, limits=L.limits)


def make_transfer(sc: Scenario, libs, run):
    """The skill transfer of `libraries.transfer` for one run (murmind.skilllearn.SkillTransfer), or None."""
    from murmind.skilllearn import SkillTransfer

    T = sc.spec.libraries.transfer
    if T is None or not T.enabled:
        return None
    trig = []
    for j, t in enumerate(T.triggers):
        c = _check(Component, t, f"libraries.transfer.triggers.{j}")
        trig.append(registry.get("transfer_trigger", c.type)(**_resolve_options(sc, c.options, None, run)))
    acc = None
    if T.accept is not None:
        acc = registry.get("transfer_accept", T.accept.type)(**_resolve_options(sc, T.accept.options, None, run))
    score = None
    if T.score is not None or getattr(acc, "needs_score", False):
        c = T.score or sc.spec.libraries.score or Component("deliveries")
        fn, opts = registry.get("score", c.type), _resolve_options(sc, c.options, None, run)
        cache: dict = {}

        def score(a: int) -> float:  # each agent's own score, computed once per tick
            if cache.get("tick") != run.world.tick:
                cache["tick"], cache["v"] = run.world.tick, np.asarray(fn(run, **opts), float)
            return float(cache["v"][a])
    return SkillTransfer(libs, triggers=trig, accept=acc, max_tokens=T.max_tokens, per_decision=T.per_decision,
                         cooldown=T.cooldown, score=score, wake=T.wake, seed=run.seed if T.seed is None else T.seed)


def _score(sc: Scenario, run) -> np.ndarray:
    c = sc.spec.libraries.score or Component("deliveries")
    fn = registry.get("score", c.type)
    return fn(run, **_resolve_options(sc, c.options, None, run))


def _builtins() -> None:
    import murmind.inference  # noqa: F401  (registers backends)
    import murmind.models  # noqa: F401  (formatters, parsers)
    import murmind.scenes  # noqa: F401
    import murmind.sensors  # noqa: F401
    import murmind.world  # noqa: F401  (skills, ecology)
    import murmind.comm  # noqa: F401  (channels)
    import murmind.placement  # noqa: F401  (placements)
    import murmind.regions  # noqa: F401
    import murmind.evolution  # noqa: F401  (parent rules of population policies)


def _skill(ref, path: str):
    from murmind import skillkit

    name = ref if isinstance(ref, str) else ref.name
    try:
        return skillkit.get(name)
    except skillkit.SkillError:
        raise ScenarioError(f"{path}: unknown skill {name!r}{_hint(name, list(skillkit.REGISTRY))}") from None


def _walk_groups(spec: Spec):
    """(path, group or subset, depth) for every group and subset, depth first."""
    def sub(s, path, depth):
        yield path, s, depth
        for j, c in enumerate(s.subsets):
            yield from sub(c, f"{path}.subsets.{j}", depth + 1)
    for i, g in enumerate(spec.agents):
        yield from sub(g, f"agents.{i}", 0)


def _validate(sc: Scenario) -> None:
    from murmind import skillkit
    from murmind.ecology import EcologyConfig
    from murmind.world import WorldConfig

    s = sc.spec
    world_keys = [f.name for f in fields(WorldConfig) if f.name not in ("seed", "ecology")]
    for k in s.world:
        if k not in world_keys:
            raise ScenarioError(f"world: unknown key {k!r}{_hint(k, world_keys)}")
    if "half_size" not in s.world:
        raise ScenarioError("world: missing required key 'half_size'")
    if s.ecology is not None:
        _check_options(EcologyConfig, s.ecology, "ecology")
    if s.duration <= 0:
        raise ScenarioError("duration: must be positive")
    if not s.agents:
        raise ScenarioError("agents: at least one group is needed")
    env = s.environment
    if env.scene is not None:
        _check_options(_lookup("scene", env.scene.type, "environment.scene.type"), env.scene.options,
                       "environment.scene", ("half_size",))
    if env.resources is not None:
        _check_options(_lookup("field", env.resources.type, "environment.resources.type", ("{}_resources",)),
                       env.resources.options, "environment.resources", ("half_size",))
    for name, f in s.fields.items():
        _check_options(_lookup("field", f.type, f"fields.{name}.type", ("{}_resources",)), f.options, f"fields.{name}",
                       ("half_size",))
    for i, ls in enumerate(s.skills.learned):
        from murmind import learned

        _check_options(learned.learned_skill, ls, f"skills.learned.{i}")
        for k in ("name", "policy"):
            if k not in ls:
                raise ScenarioError(f"skills.learned.{i}: missing required key {k!r}")
        try:
            learned.learned_skill(**{**ls, "policy": str(sc.path(ls["policy"]))})
        except (skillkit.SkillError, OSError, KeyError) as e:
            raise ScenarioError(f"skills.learned.{i}: {e}") from None
    for i, p in enumerate(s.skills.presets):
        _check_options(skillkit.preset, p, f"skills.presets.{i}")
        skillkit.preset(**p)
    for i, c in enumerate(s.skills.composites):
        _check_options(skillkit.composite, c, f"skills.composites.{i}")
        skillkit.composite(**c)
    for i, lib in enumerate(s.skills.library):
        skillkit.load_library(str(sc.path(lib)))
    for i, pb in enumerate(s.skills.playbooks):
        _check_options(skillkit.playbook, pb, f"skills.playbooks.{i}")
        for k in ("name", "description", "instructions"):
            if k not in pb:
                raise ScenarioError(f"skills.playbooks.{i}: missing required key {k!r}")
        try:
            skillkit.playbook(**pb)
        except skillkit.SkillError as e:
            raise ScenarioError(f"skills.playbooks.{i}: {e}") from None
    for i, folder in enumerate(s.skills.folders):
        _register_folders(sc.path(folder), f"skills.folders.{i}")
    names = set()
    for path, g, depth in _walk_groups(s):
        if depth == 0:
            if g.alive is not None and not 0 <= g.alive <= g.count:
                raise ScenarioError(f"{path}.alive: must be between 0 and count ({g.count})")
            _validate_placement(g.placement, f"{path}.placement")
            for f in fields(Body):
                _each(getattr(g.body, f.name), f"{path}.body.{f.name}")
            _validate_draws(g.draws, f"{path}.draws")
        else:
            if (g.count is None) == (g.fraction is None):
                raise ScenarioError(f"{path}: give count or fraction")
            if g.fraction is not None and depth > 1:
                raise ScenarioError(f"{path}: fraction subsets only directly under a group")
            if g.select not in ("random", "first"):
                raise ScenarioError(f"{path}.select: {g.select!r}{_hint(g.select, ['random', 'first'])}")
            _check_options(Body, g.body, f"{path}.body")
            for k, v in g.body.items():
                _each(v, f"{path}.body.{k}")
        _each(g.type_id, f"{path}.type_id")
        name = g.name
        if name is not None:
            if name in names:
                raise ScenarioError(f"{path}.name: {name!r} is used twice")
            names.add(name)
        if g.skill is not None:
            spec = _skill(g.skill, f"{path}.skill")
            if isinstance(g.skill, SkillRef):
                if isinstance(g.skill.params, dict) and "sample" not in g.skill.params:
                    bad = sorted(set(g.skill.params) - set(spec.runs.params))
                    if bad:
                        raise ScenarioError(f"{path}.skill.params: {spec.runs.name} has no parameter {bad[0]!r}"
                                            f"{_hint(bad[0], spec.runs.params)}")
                if g.skill.params == "genome" and s.lifecycle is None:
                    raise ScenarioError(f"{path}.skill.params: 'genome' needs a lifecycle section")
                if isinstance(g.skill.params, str) and g.skill.params != "genome":
                    raise ScenarioError(f"{path}.skill.params: expected a list, a mapping or 'genome'")
                if isinstance(g.skill.params, list):
                    for k, v in enumerate(g.skill.params):
                        _each(v, f"{path}.skill.params.{k}")
                elif isinstance(g.skill.params, dict) and "sample" not in g.skill.params:
                    for k, v in g.skill.params.items():
                        if isinstance(v, dict):
                            raise ScenarioError(f"{path}.skill.params.{k}: per-agent values ({{each: expr}}) in the "
                                                "list form of params")
                if depth and isinstance(g.skill.params, (str, dict)) and (g.skill.params == "genome" or "sample" in g.skill.params):
                    raise ScenarioError(f"{path}.skill.params: random initial parameters only for whole groups")
        for j, x in enumerate(g.sensors):
            _sensor_component(x, f"{path}.sensors.{j}", group=True)
        if g.controller is not None:
            _validate_controller(sc, g.controller, f"{path}.controller")
    _validate_world_parts(sc)
    for j, x in enumerate(s.sensors):
        c = _sensor_component(x, f"sensors.{j}")
        for a in c.options.get("agents") or []:
            if a not in names:
                raise ScenarioError(f"sensors.{j}.agents: no group or subset {a!r}{_hint(a, names)}")
    for k, b in s.backends.items():
        _validate_backend(sc, b, f"backends.{k}")
    for j, m in enumerate(s.metrics.log):
        c = _check(Component, m, f"metrics.log.{j}")
        _check_options(_lookup("metric", c.type, f"metrics.log.{j}"), c.options, f"metrics.log.{j}", ("run",))
    for j, f in enumerate(s.failures):
        if f.action not in ("stop", "kill"):
            raise ScenarioError(f"failures.{j}.action: {f.action!r}{_hint(f.action, ['stop', 'kill'])}")
        for a in f.agents or []:
            if a not in names:
                raise ScenarioError(f"failures.{j}.agents: no group or subset {a!r}{_hint(a, names)}")
    _validate_schedule(sc, names)
    for j, m in enumerate(s.models):
        if m.pending not in ("drop", "land"):
            raise ScenarioError(f"models.{j}.pending: {m.pending!r}{_hint(m.pending, ['drop', 'land'])}")
        if m.at < 0:
            raise ScenarioError(f"models.{j}.at: a time >= 0")
        for a in m.agents or []:
            if a not in names:
                raise ScenarioError(f"models.{j}.agents: no group or subset {a!r}{_hint(a, names)}")
    if s.cognition is not None:
        from murmind.comm import ChannelConfig

        if s.cognition.channel is not None and "type" not in s.cognition.channel:
            _check_options(ChannelConfig, s.cognition.channel, "cognition.channel")
        if s.cognition.mode not in ("async", "sync"):
            raise ScenarioError(f"cognition.mode: {s.cognition.mode!r}{_hint(s.cognition.mode, ['async', 'sync'])}")
        for k in s.cognition.skill_defaults:
            _skill(k, f"cognition.skill_defaults.{k}")
        _validate_cognition(sc, s.cognition)
    if s.lifecycle is not None:
        _skill(s.lifecycle.skill, "lifecycle.skill")
        lc = s.lifecycle
        for k in lc.genomes or {}:
            _skill(k, f"lifecycle.genomes.{k}")
        if isinstance(lc.ready, dict) and not ({"call", "ref"} & set(lc.ready)):
            if set(lc.ready) != {"attribute", "at_least"}:
                raise ScenarioError("lifecycle.ready: expected {attribute, at_least}, 'module:fn', {call: ...} or {ref: ...}")
        if isinstance(lc.offspring_skill, dict) and not ({"call", "ref"} & set(lc.offspring_skill)):
            raise ScenarioError("lifecycle.offspring_skill: expected 'inherit', 'module:fn', {call: ...} or {ref: ...}")
        if lc.population is not None:
            _validate_population(lc)
    _validate_learning(sc)
    for j, h in enumerate(s.hooks):
        _hook_target(sc, h, f"hooks.{j}")


def _validate_population(lc) -> None:
    from murmind.evolution import POPULATION_MODES

    if isinstance(lc.population, str):
        lc.population = PopulationRule(lc.population)
    P, path = lc.population, "lifecycle.population"
    if P.mode not in POPULATION_MODES:
        raise ScenarioError(f"{path}.mode: {P.mode!r}{_hint(P.mode, POPULATION_MODES)}")
    if P.size is None and P.mode != "fixed":
        raise ScenarioError(f"{path}.size: mode {P.mode} needs a size")
    if P.size is not None and P.size < 0:
        raise ScenarioError(f"{path}.size: must be at least 0")
    if P.mode == "logistic" and not P.growth > 0:
        raise ScenarioError(f"{path}.growth: must be positive")
    if P.parent is not None:
        _check_options(_lookup("parent", P.parent.type, f"{path}.parent.type"), P.parent.options, f"{path}.parent")
        sc_ = P.parent.options.get("score")
        if isinstance(sc_, dict) and not ({"call", "ref"} & set(sc_)):
            c = _check(Component, sc_, f"{path}.parent.score")
            _check_options(_lookup("score", c.type, f"{path}.parent.score.type"), c.options, f"{path}.parent.score",
                           ("run",))
        elif sc_ is not None and not isinstance(sc_, (str, dict)):
            raise ScenarioError(f"{path}.parent.score: expected an attribute name or {{type: <kind score>, ...}}")


_SHAPES = ("uniform", "disc", "free", "points")


def _placement_options(p: Placement) -> dict:
    """A registered placement's options: the keys the file gave (besides shape) and the free ones."""
    return {**{k: getattr(p, k) for k in getattr(p, "_given", ()) if k not in ("shape", "options")}, **p.options}


def _validate_placement(p: Placement, path: str) -> None:
    if p.shape in _SHAPES:
        if p.options:
            k = next(iter(p.options))
            raise ScenarioError(f"{path}: unknown key {k!r}{_hint(k, [f.name for f in fields(Placement) if f.name != 'options'])}")
        return
    if not registry.has("placement", p.shape):
        raise ScenarioError(f"{path}.shape: {p.shape!r}{_hint(p.shape, [*_SHAPES, *registry.names('placement')])}")
    _check_options(registry.get("placement", p.shape), _placement_options(p), path, ("n", "half_size", "boxes"))


def _each(v, path: str) -> bool:
    """True for a per-agent value {each: expr}; other mappings are an error."""
    if not isinstance(v, dict):
        return False
    if set(v) != {"each"} or not isinstance(v["each"], str):
        raise ScenarioError(f"{path}: expected a value or {{each: expr}}, got {v!r}")
    return True


_DRAWS = {"uniform": 2, "normal": 2, "integers": 2, "choice": None}


def _validate_draws(draws: dict, path: str) -> None:
    taken = {f.name for f in fields(Body)} | {"type_id", "index", "count"}
    for name, d in draws.items():
        p = f"{path}.{name}"
        if name in taken:
            raise ScenarioError(f"{p}: {name!r} is taken (body values, type_id, index and count are names in "
                                "per-agent expressions)")
        if not isinstance(d, dict) or not d:
            raise ScenarioError(f"{p}: expected {{uniform: [lo, hi]}}, {{normal: [mean, sd]}}, {{integers: [lo, hi]}} "
                                "or {choice: [values], p: [weights]}")
        kinds = [k for k in d if k in _DRAWS]
        extra = [k for k in d if k not in _DRAWS and not (k == "p" and kinds == ["choice"])]
        if len(kinds) != 1 or extra:
            k = (extra or list(d))[0]
            raise ScenarioError(f"{p}: one of {', '.join(_DRAWS)} (choice may have p), got {k!r}{_hint(k, _DRAWS)}")
        args = d[kinds[0]]
        if not isinstance(args, list) or (_DRAWS[kinds[0]] and len(args) != _DRAWS[kinds[0]]) or not args:
            raise ScenarioError(f"{p}.{kinds[0]}: expected a list of {_DRAWS[kinds[0]] or 'values'}")


def _draw(rng, d: dict, n: int) -> np.ndarray:
    if "uniform" in d:
        return rng.uniform(*d["uniform"], n)
    if "normal" in d:
        return rng.normal(*d["normal"], n)
    if "integers" in d:
        return rng.integers(*d["integers"], n)
    return rng.choice(np.asarray(d["choice"]), n, p=d.get("p"))


def _per_agent(v, names: dict, n: int, path: str, dtype=np.float64) -> np.ndarray:
    """A value or {each: expr} as an array of n values."""
    if isinstance(v, dict):
        v = evaluate(v["each"], names, path, _NP_FUNCS)
    a = np.asarray(v)
    try:
        return np.broadcast_to(a, (n,)).astype(dtype)
    except ValueError:
        raise ScenarioError(f"{path}: expected one value or {n}, got shape {a.shape}") from None


def _validate_objects(s: Spec) -> None:
    for j, o in enumerate(s.objects):
        for k, sub in enumerate(o.subsets):
            p = f"objects.{j}.subsets.{k}"
            if (sub.count is None) == (sub.fraction is None):
                raise ScenarioError(f"{p}: give count or fraction")
            if sub.select not in ("random", "first"):
                raise ScenarioError(f"{p}.select: {sub.select!r}{_hint(sub.select, ['random', 'first'])}")
            m = sub.count if sub.count is not None else int(round(sub.fraction * o.count))
            if not 0 <= m <= o.count:
                raise ScenarioError(f"{p}: {m} objects of a set of {o.count}")
            if sub.size is not None and o.shape != "box":
                raise ScenarioError(f"{p}.size: only for boxes")


def _obstacle_names(s: Spec) -> list:
    return [o.name or f"obstacle{k}" for k, o in enumerate(s.environment.obstacles)]


def _validate_environment(s: Spec) -> None:
    env = s.environment
    names = _obstacle_names(s)
    for k, o in enumerate(env.obstacles):
        if len(o.box) != 4:
            raise ScenarioError(f"environment.obstacles.{k}.box: expected [x0, y0, x1, y1]")
        if names.count(names[k]) > 1:
            raise ScenarioError(f"environment.obstacles.{k}.name: {names[k]!r} is used twice")
    nav = env.navigation
    if nav is not None:
        from murmind.environment import nav_fields

        _check_options(nav_fields, {k: v for k, v in nav.items() if k != "maps"}, "environment.navigation",
                       ("half_size", "boxes"))
        if "goals" not in nav:
            raise ScenarioError("environment.navigation: missing required key 'goals'")
        maps = nav.get("maps")
        if maps is not None:
            if not isinstance(maps, list) or not maps or not all(isinstance(m, list) for m in maps):
                raise ScenarioError("environment.navigation.maps: expected a list of lists of obstacle names")
            for i, m in enumerate(maps):
                for x in m:
                    if x not in names:
                        raise ScenarioError(f"environment.navigation.maps.{i}: no obstacle {x!r}{_hint(x, names)}")


def _validate_schedule(sc: Scenario, groups: set) -> None:
    s = sc.spec
    for j, a in enumerate(s.schedule):
        p = f"schedule.{j}"
        if a.at < 0:
            raise ScenarioError(f"{p}.at: a time >= 0")
        fn = _lookup("action", a.do, f"{p}.do")
        _check_options(fn, a.options, p, ("run",))
        for g in a.options.get("agents") or []:
            if g not in groups:
                raise ScenarioError(f"{p}.agents: no group or subset {g!r}{_hint(g, groups)}")
        check = getattr(fn, "validate", None)
        if check is not None:
            check(sc, a.options, p)
    times = [a.at for a in s.schedule]
    if times != sorted(times):
        raise ScenarioError("schedule: entries in time order")


def _populations(sc: Scenario) -> list:
    """(name, scenario) of each population: the scenario without `populations`, with the population's overrides."""
    P = sc.spec.populations
    if not P.members:
        raise ScenarioError("populations: at least one population")
    raw = {k: v for k, v in sc.raw.items() if k != "populations"}
    out, seen = [], set()
    for k, m in enumerate(P.members):
        path = f"populations.members.{k}"
        if m.name in seen:
            raise ScenarioError(f"{path}.name: {m.name!r} is used twice")
        if not m.name or "/" in m.name:
            raise ScenarioError(f"{path}.name: a folder name")
        seen.add(m.name)
        ov = dict(m.set)
        if any(x == "populations" or x.startswith("populations.") for x in ov):
            raise ScenarioError(f"{path}.set: populations do not nest")
        if "seed" in ov and P.paired:
            raise ScenarioError(f"{path}.set.seed: paired populations share the seed (set populations.paired false)")
        if not P.paired and "seed" not in ov:
            ov["seed"] = sc.spec.seed + k
        try:
            out.append((m.name, Scenario(raw, sc.base_dir, sc.source, ov)))
        except ScenarioError as e:
            raise ScenarioError(f"{path}: {e}") from None
    gens = {(p.spec.generations.count if p.spec.generations is not None else None) for _, p in out}
    if len(gens) > 1:
        raise ScenarioError("populations: either all run the same number of generations or none has generations")
    return out


def _register_folders(folder: Path, path: str) -> list:
    """Register the skills of Agent Skills folders (presets, composites, playbooks), composites after what they use."""
    from murmind.skilllearn.skillmd import read_entry, skill_folders

    if not folder.exists():
        raise ScenarioError(f"{path}: no folder {folder}")
    read = [read_entry(f) for f in skill_folders(folder)]
    if not read:
        raise ScenarioError(f"{path}: no SKILL.md in {folder}")
    from murmind import skillkit

    read = skillkit.dependency_order(read, lambda x: {"name": x[0].name, "kind": x[0].kind, **x[0].definition})
    out = []
    for prop, _, _ in read:
        if prop.kind == "playbook" and prop.name in skillkit.PLAYBOOKS:
            continue
        try:
            out.append(prop.register())
        except (skillkit.SkillError, NotImplementedError, TypeError, ValueError) as e:
            raise ScenarioError(f"{path}: {prop.name}: {e}") from None
    return out


def _validate_world_parts(sc: Scenario) -> None:
    from murmind.objects import SHAPES, ObjectConfig

    s = sc.spec
    _validate_environment(s)
    _validate_objects(s)
    seen = set()
    for j, o in enumerate(s.objects):
        p = f"objects.{j}"
        if o.shape not in SHAPES:
            raise ScenarioError(f"{p}.shape: {o.shape!r}{_hint(o.shape, list(SHAPES))}")
        if o.shape_args and o.shape in ("disc", "box"):
            raise ScenarioError(f"{p}.shape_args: for registered shapes; {o.shape} takes radius or size")
        if o.shape == "box" and o.size is None:
            raise ScenarioError(f"{p}.size: a box needs size [hx, hy]")
        if o.count < 0:
            raise ScenarioError(f"{p}.count: must not be negative")
        name = o.name or f"objects{j}"
        if name in seen:
            raise ScenarioError(f"{p}.name: {name!r} is used twice")
        seen.add(name)
        _validate_placement(o.placement, f"{p}.placement")
    if s.object_config is not None:
        _check_options(ObjectConfig, s.object_config, "object_config")
    if s.regions is not None:
        areas = s.regions.areas
        if not areas:
            raise ScenarioError("regions: at least one region")
        names = set()
        for j, a in enumerate(areas):
            if a.name in names:
                raise ScenarioError(f"regions.areas.{j}.name: {a.name!r} is used twice")
            names.add(a.name)
            if a.deliver not in (None, "count", "remove"):
                raise ScenarioError(f"regions.areas.{j}.deliver: {a.deliver!r}{_hint(a.deliver, ['count', 'remove'])}")
            if a.box is not None and len(a.box) != 4:
                raise ScenarioError(f"regions.areas.{j}.box: expected [x0, y0, x1, y1]")
            if a.shape is not None:
                _lookup("region_shape", a.shape, f"regions.areas.{j}.shape")
            from murmind.regions import Region

            try:
                Region(a.name, tuple(a.center), a.radius, None if a.box is None else tuple(a.box), polygon=a.polygon,
                       shape=a.shape, args=dict(a.args)).geometry()
            except Exception as e:  # noqa: BLE001
                raise ScenarioError(f"regions.areas.{j}: {e}") from None
    for j, e in enumerate(s.extensions):
        c = _check(Component, e, f"extensions.{j}")
        if c.type == "regions":
            raise ScenarioError(f"extensions.{j}: declare regions in the `regions` section")
        _check_options(_lookup("extension", c.type, f"extensions.{j}.type"), c.options, f"extensions.{j}", ("run",))


def _latency_spec(v, path: str):
    """(registered latency name, options) of a backend's `latency`: "fixed:2", "tokens:0.3,0.02",
    "recorded:<log>[,scale]", "paced" / null, or {type: name, ...}."""
    if v is None or v in ("", "paced"):
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return "fixed", {"seconds": float(v)}
    if isinstance(v, str):
        kind, _, arg = v.partition(":")
        try:
            if kind == "fixed":
                return "fixed", {"seconds": float(arg or 1.0)}
            if kind == "tokens":
                a = [float(x) for x in arg.split(",") if x] or [0.3, 0.02]
                return "tokens", dict(zip(("base", "per_token"), a))
            if kind == "recorded":
                log, _, scale = arg.partition(",")
                return "recorded", {"path": log, "scale": float(scale or 1.0)}
        except ValueError:
            pass
        raise ScenarioError(f"{path}: cannot read latency {v!r}; use fixed:<s>, tokens:<base>,<per token>, "
                            "recorded:<log>[,scale], paced or {type: name, ...}")
    c = _check(Component, v, path)
    _check_options(_lookup("latency", c.type, f"{path}.type"), c.options, path, ("seed",))
    return c.type, c.options


def _validate_backend(sc: Scenario, b: Component, path: str) -> None:
    _check_options(_lookup("backend", b.type, f"{path}.type"), b.options, path, ("run",))
    if "latency" in b.options:
        spec = _latency_spec(b.options["latency"], f"{path}.latency")
        if spec is not None and spec[0] == "recorded" and isinstance(spec[1].get("path"), str) \
                and not sc.path(spec[1]["path"]).exists():
            raise ScenarioError(f"{path}.latency: no decision log {sc.path(spec[1]['path'])}")


def _event_kinds(cs: Cognition, define: bool = False) -> set:
    """Names of the event kinds known to this scenario: defined ones and those in cognition.event_kinds."""
    from murmind.agents import EventKind, event_kind

    names = {k.name for k in EventKind}
    for j, d in enumerate(cs.event_kinds):
        d = {"name": d} if isinstance(d, str) else d
        if not isinstance(d, dict) or set(d) - {"name", "priority", "description"} or "name" not in d:
            raise ScenarioError(f"cognition.event_kinds.{j}: expected a name or {{name, priority, description}}")
        if define:
            try:
                event_kind(d["name"], d.get("priority"), d.get("description", ""))
            except ValueError as e:
                raise ScenarioError(f"cognition.event_kinds.{j}: {e}") from None
        names.add(str(d["name"]).upper())
    return names


def _validate_cognition(sc: Scenario, cs: Cognition) -> None:
    if isinstance(cs.channel, dict) and "type" in cs.channel:
        c = _check(Component, cs.channel, "cognition.channel")
        _check_options(_lookup("channel", c.type, "cognition.channel.type"), c.options, "cognition.channel",
                       ("n_agents", "seed", "run"))
    if isinstance(cs.log, dict):
        for k in cs.log:
            if k not in ("path", "observations", "outcomes", "meta", "images"):
                raise ScenarioError(f"cognition.log: unknown key {k!r}"
                                    f"{_hint(k, ['path', 'observations', 'outcomes', 'meta', 'images'])}")
        if cs.log.get("images", "count") not in ("count", "inline", "files"):
            raise ScenarioError(f"cognition.log.images: {cs.log['images']!r}{_hint(cs.log['images'], ['count', 'inline', 'files'])}")
    if cs.playbooks not in ("full", "progressive"):
        raise ScenarioError(f"cognition.playbooks: {cs.playbooks!r}{_hint(cs.playbooks, ['full', 'progressive'])}")
    kinds = _event_kinds(cs)
    for j, e in enumerate(cs.events):
        c = _check(Component, e, f"cognition.events.{j}")
        opts = dict(c.options)
        k = opts.pop("kind", None)
        if k is not None and str(k).upper() not in kinds:
            raise ScenarioError(f"cognition.events.{j}.kind: {k!r}{_hint(str(k).upper(), sorted(kinds))}")
        _check_options(_lookup("event", c.type, f"cognition.events.{j}.type"), opts, f"cognition.events.{j}", ("run",))
        if c.type in ("regions",) and sc.spec.regions is None:
            raise ScenarioError(f"cognition.events.{j}: the regions event source needs a regions section")
    if cs.offer is not None:
        if not ("call" in cs.offer or set(cs.offer) == {"ref"}):
            raise ScenarioError("cognition.offer: expected {call: 'module:fn', ...} or {ref: 'module:fn'}")
        if sc.spec.libraries is not None:
            raise ScenarioError("cognition.offer: with libraries, each agent is offered its own library")


def _validate_learning(sc: Scenario) -> None:
    from murmind import skillkit

    s = sc.spec
    L = s.libraries
    if L is not None:
        import murmind.skilllearn  # noqa: F401  (registers operators and selection rules)

        if s.cognition is None and not any(c.type == "model" for _, c in _controllers(s)):
            raise ScenarioError("libraries: they are offered to model controllers; no agent has one")
        tools = set(skillkit.REGISTRY) | {x.tool for x in skillkit.REGISTRY.values() if x.tool} | set(skillkit.PLAYBOOKS)
        for j, b in enumerate(L.base + L.initial):
            if b not in tools:
                key = "base" if j < len(L.base) else "initial"
                raise ScenarioError(f"libraries.{key}: unknown skill or playbook {b!r}{_hint(b, tools)}")
        for j, o in enumerate(L.operators or []):
            c = _check(Component, o, f"libraries.operators.{j}")
            _check_options(_lookup("operator", c.type, f"libraries.operators.{j}.type"), c.options,
                           f"libraries.operators.{j}", ("run",))
        if L.selection is not None:
            _check_options(_lookup("selection", L.selection.type, "libraries.selection.type"), L.selection.options,
                           "libraries.selection")
        if L.score is not None:
            _check_options(_lookup("score", L.score.type, "libraries.score.type"), L.score.options, "libraries.score",
                           ("run",))
        elif s.generations is not None and s.regions is None:
            raise ScenarioError("libraries.score: the default score (deliveries) needs a regions section")
        T = L.transfer
        if T is not None and T.enabled:
            import murmind.skilllearn.transfer  # noqa: F401  (registers triggers and acceptance rules)

            if s.cognition is None or s.cognition.channel is None:
                raise ScenarioError("libraries.transfer: skills travel over the local channel; set cognition.channel")
            for j, t in enumerate(T.triggers):
                c = _check(Component, t, f"libraries.transfer.triggers.{j}")
                _check_options(_lookup("transfer_trigger", c.type, f"libraries.transfer.triggers.{j}.type"), c.options,
                               f"libraries.transfer.triggers.{j}", ("run",))
            if T.accept is not None:
                _check_options(_lookup("transfer_accept", T.accept.type, "libraries.transfer.accept.type"),
                               T.accept.options, "libraries.transfer.accept", ("run",))
            if T.score is not None:
                _check_options(_lookup("score", T.score.type, "libraries.transfer.score.type"), T.score.options,
                               "libraries.transfer.score", ("run",))
            if T.max_tokens < 1 or T.per_decision < 1 or T.cooldown < 0:
                raise ScenarioError("libraries.transfer: max_tokens and per_decision must be at least 1, cooldown >= 0")
    if s.generations is not None:
        if L is None:
            raise ScenarioError("generations: needs a libraries section (what evolves between episodes)")
        if s.generations.count < 1:
            raise ScenarioError("generations.count: must be at least 1")
        if s.lifecycle is not None:
            raise ScenarioError("generations: with a lifecycle, libraries are inherited at births inside one run")
        _episode_seed(sc, 0)
    ck = s.checkpoint
    if ck is not None:
        if ck.in_flight not in ("error", "drop"):
            raise ScenarioError(f"checkpoint.in_flight: {ck.in_flight!r}{_hint(ck.in_flight, ['error', 'drop'])}")
        every = s.metrics.every
        for t in ([ck.every] if ck.every else []) + list(ck.at):
            if not isinstance(t, (int, float)) or t <= 0 or abs(t / every - round(t / every)) > 1e-6:
                raise ScenarioError(f"checkpoint: {t!r} is not a positive multiple of metrics.every ({every})")
        if s.generations is not None:
            raise ScenarioError("checkpoint: not with generations (each generation is a new episode)")


def _controllers(s: Spec):
    for path, g, _ in _walk_groups(s):
        if g.controller is not None:
            yield path, g.controller


def _episode_seed(sc: Scenario, g: int) -> int:
    expr = sc.spec.generations.seed
    if isinstance(expr, int):
        return expr + g
    v = evaluate(expr, {**sc.names, "generation": g}, "generations.seed")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if not isinstance(v, int) or isinstance(v, bool):
        raise ScenarioError(f"generations.seed: {expr!r} gives {v!r}, not an integer")
    return v


def _sensor_component(x, path: str, group: bool = False) -> Component:
    c = _check(Component, x, path)
    opts = dict(c.options)
    place = {k: opts.pop(k) for k in ("agents", "types") if k in opts}
    if group and place:
        raise ScenarioError(f"{path}: agents and types only in the top-level sensors list")
    _check_options(_lookup("sensor", c.type, f"{path}.type"), opts, path)
    return c


def _validate_controller(sc: Scenario, c: Controller, path: str) -> None:
    if c.type == "rule":
        if (c.call is None) == (c.skill is None):
            raise ScenarioError(f"{path}: a rule controller needs call or skill")
        if c.call:
            _import(c.call, f"{path}.call", sc.base_dir)
        if c.skill:
            _skill(c.skill, f"{path}.skill")
    elif c.type == "model":
        if c.backend is None:
            raise ScenarioError(f"{path}.backend: a model controller needs a backend")
        if isinstance(c.backend, str):
            if c.backend not in sc.spec.backends:
                raise ScenarioError(f"{path}.backend: no backend {c.backend!r} in backends{_hint(c.backend, sc.spec.backends)}")
        else:
            _validate_backend(sc, c.backend, f"{path}.backend")
        if c.formatter is not None:
            _check_options(_lookup("formatter", c.formatter.type, f"{path}.formatter.type"), c.formatter.options,
                           f"{path}.formatter")
        if c.parser is not None:
            _check_options(_lookup("parser", c.parser.type, f"{path}.parser.type"), c.parser.options, f"{path}.parser")
    elif registry.has("controller", c.type):
        _check_options(registry.get("controller", c.type), c.options, path, ("run",))
    else:
        raise ScenarioError(f"{path}.type: {c.type!r}{_hint(c.type, ['model', 'rule', *registry.names('controller')])}")
    if c.type in ("model", "rule") and c.options:
        k = next(iter(c.options))
        raise ScenarioError(f"{path}: unknown key {k!r}{_hint(k, [f.name for f in fields(Controller) if f.name != 'options'])}")


def _hook_target(sc: Scenario, h, path: str):
    target, opts = (h, {}) if isinstance(h, str) else (h.get("call"), {k: v for k, v in h.items() if k != "call"})
    if not isinstance(target, str):
        raise ScenarioError(f"{path}: expected 'module', 'module:factory' or {{call: ..., options}}")
    if target.endswith(".py") or (":" in target and target.split(":")[0].endswith(".py")):
        file, _, attr = target.partition(":")
        _import_plugin(file, sc.base_dir, path)
        obj = sys.modules[f"murmind_plugin_{Path(file).stem}"]
        if attr:
            obj = getattr(obj, attr)
    else:
        obj = _import(target, path)
    if not isinstance(obj, types.ModuleType):
        _check_options(obj, opts, path, ("run",))
    return obj, opts


# ---- building ----------------------------------------------------------------------------------
def _resolve_options(sc: Scenario, opts: dict, rng, run=None) -> dict:
    """Options with {call: ...} / {ref: ...} objects made and <name>_file read. A called object gets the
    scenario's `rng` and, while a run is built, the `run` if it takes them."""

    def make(v, path):
        if isinstance(v, dict) and "call" in v:
            fn = _import(v["call"], path, sc.base_dir)
            kw = {k: make(x, f"{path}.{k}") for k, x in v.items() if k != "call"}
            names, _ = _accepts(fn)
            if "rng" in names and "rng" not in kw:
                kw["rng"] = rng
            if "run" in names and "run" not in kw and run is not None:
                kw["run"] = run
            return fn(**kw)
        if isinstance(v, dict) and set(v) == {"ref"}:
            return _import(v["ref"], path, sc.base_dir)
        if isinstance(v, dict):
            return {k: make(x, f"{path}.{k}") for k, x in v.items()}
        if isinstance(v, list):
            return [make(x, path) for x in v]
        return v

    out = {}
    for k, v in opts.items():
        if k.endswith("_file") and isinstance(v, str):
            text = sc.path(v).read_text()
            out[k[:-5]] = text[:-1] if text.endswith("\n") else text
        else:
            out[k] = make(v, k)
    return out


def _with_injected(fn, opts: dict, **values) -> dict:
    names, anything = _accepts(fn)
    return {**{k: v for k, v in values.items() if (k in names or anything) and k not in opts}, **opts}


class Run:
    """A built scenario: the world and what is attached to it. Hooks and metrics get this object.

    world, scene, env, rng (the scenario's generator), groups (name -> agent ids), objects (name ->
    object ids), regions (murmind.regions.Regions or None), extensions (list), sensors (name ->
    Sensor), backends (name -> backend), cognition, decision_log (records.DecisionLog or None),
    models (the `models` section, a ModelSchedule, or None),
    libraries (SkillLibraries or None), lifecycle, recorder, resources (ResourceField or None),
    vars (resolved), spec, scenario, out (output dir or None).

    `shared` carries what outlives one episode (murmind.scenario generations): "libraries", "backends"
    (built once, closed by the owner) and "seed" (the run's seed, for latency models).
    """

    def __init__(self, sc: Scenario, out, write: bool = True, shared: dict | None = None):
        from murmind import skillkit
        from murmind.ecology import EcologyConfig
        from murmind.environment import Environment as Env, nav_fields
        from murmind.scenes import Scene, open_arena
        from murmind.world import World, WorldConfig

        s = sc.spec
        self.scenario, self.spec, self.vars = sc, s, dict(sc.names)
        self.out = Path(out) if out is not None and write else None
        self.write = write
        self.shared = shared
        self.seed = seed = s.seed
        self.rng = rng = np.random.default_rng(seed)
        half = s.world["half_size"]
        env = s.environment
        if env.scene is not None:
            gen = registry.get("scene", env.scene.type)
            self.scene = gen(**_with_injected(gen, _resolve_options(sc, env.scene.options, rng), half_size=half, seed=seed))
        else:
            self.scene = open_arena(half)
        boxes = self.scene.env.boxes
        if env.boxes:
            boxes = np.concatenate([boxes, np.asarray(env.boxes, np.float32).reshape(-1, 4)])
            self.scene = Scene(half, Env(boxes=boxes), {**self.scene.params, "boxes": env.boxes})
        self.resources = None
        if env.resources is not None:
            gen = _lookup("field", env.resources.type, "", ("{}_resources",))
            self.resources = gen(**_with_injected(gen, _resolve_options(sc, env.resources.options, rng), half_size=half,
                                                  seed=seed))
        active = self.scene.env.active if not env.boxes else None
        self.obstacles: dict[str, int] = {}
        self.boxes = np.asarray(boxes, np.float64)  # every box (the obstacles exactly as given), for placements
        if env.obstacles:
            base = len(boxes)
            ob = np.asarray([o.box for o in env.obstacles], np.float64).reshape(-1, 4)
            self.boxes = np.concatenate([self.boxes, ob])
            active = np.r_[np.ones(base, bool) if active is None else np.asarray(active, bool),
                           [o.active for o in env.obstacles]]
            self.obstacles = {name: base + k for k, name in enumerate(_obstacle_names(s))}
            boxes = self.boxes
        nav = None
        if env.navigation is not None:
            opts = _resolve_options(sc, {k: v for k, v in env.navigation.items() if k != "maps"}, rng)
            maps = env.navigation.get("maps")
            if maps is None:
                nav = nav_fields(half, boxes, **opts)
            else:  # one set of fields per map, each with its obstacles
                per = []
                for m in maps:
                    keep = np.ones(len(self.boxes), bool)
                    keep[[i for name, i in self.obstacles.items() if name not in m]] = False
                    per.append(nav_fields(half, self.boxes[keep], **opts))
                nav = per[0]
                nav.direction = np.concatenate([f.direction for f in per])
                nav.distance = np.concatenate([f.distance for f in per])
        self.env = Env(boxes=boxes, active=active, fields=nav, resources=self.resources)

        agents, members, plan = self._place(sc, half)
        cfg = WorldConfig(**{**s.world, "seed": seed,
                             "ecology": EcologyConfig(**s.ecology) if s.ecology is not None else None})
        self.world = world = World(cfg, agents, self.env)
        self.groups = members
        self._fields(sc)
        for ids, skill, params in plan["skills"]:
            world.set_skill(ids, skill, params)
        for ids in plan["dead"]:
            world.kill(ids)
        self._objects(sc, half)

        self.sensors = {}
        masks: dict = {}
        order = [(x, None) for x in s.sensors] + plan["sensors"]
        made: dict = {}
        for x, ids in order:
            c = _check(Component, x, "sensor")
            opts = dict(c.options)
            on, tps = opts.pop("agents", None), opts.pop("types", None)
            opts = _resolve_options(sc, opts, rng)
            if isinstance(opts.get("noise"), dict):
                from murmind.sensors import GaussianNoise

                opts["noise"] = GaussianNoise(**opts["noise"])
            key = opts.get("name", c.type)
            m = np.zeros(world.n, bool)
            if ids is not None:
                m[ids] = True
            if on:
                for a in on:
                    m[members[a]] = True
            if tps is not None:
                m |= np.isin(world.type_id, np.asarray(tps))
            if ids is None and not on and tps is None:
                m[:] = True
            if key in made:
                if made[key] != (c.type, opts):
                    raise ScenarioError(f"sensor {key!r} is declared twice with different options")
                masks[key] |= m
            else:
                made[key] = (c.type, opts)
                masks[key] = m
        for key, (t, opts) in made.items():
            sensor = world.add_sensor(t, agents=np.nonzero(masks[key])[0], **opts)
            self.sensors[sensor.name] = sensor

        self.lifecycle = None
        if s.lifecycle is not None:
            self.lifecycle = self._lifecycle(sc)
        self.libraries = None
        if s.libraries is not None:
            self.libraries = shared["libraries"] if shared and shared.get("libraries") is not None else \
                make_libraries(sc, world.n, self.out)
            if self.lifecycle is not None:
                self.libraries.attach(self.lifecycle)
        self.backends, self.cognition, self.decision_log, self.transfer, self.models = {}, None, None, None, None
        if plan["controllers"] or s.cognition is not None:
            self._cognition(sc, plan)
        self.recorder = None
        if s.record is not None and write:
            from murmind.recording import Recorder

            extra = {}
            for name in s.record.sensors:
                extra.update(self.sensors[name].record_fields())
            self.recorder = Recorder(world, self._file(s.record.path), fps=s.record.fps, fields=s.record.fields,
                                     extra=extra or None, info={"scenario": s.name, "seed": seed, "vars": s.vars,
                                                                "source": sc.source, "scene": self.scene.params},
                                     maps=tuple(s.record.maps), map_every=s.record.map_every)
        self.metrics = [(registry.get("metric", c.type), c.options)
                        for c in (_check(Component, m, "metric") for m in s.metrics.log)]
        self.schedule = []  # (tick, action) still to come
        hz = world.cfg.physics_hz
        for j, a in enumerate(s.schedule):
            fn = registry.get("action", a.do)
            opts = _resolve_options(sc, {k: v for k, v in a.options.items() if k not in ("controller", "add")}, rng, self)
            opts.update({k: a.options[k] for k in ("controller", "add") if k in a.options})  # built by the action
            act = fn(**_with_injected(fn, opts, run=self))
            self.schedule.append((int(round(a.at * hz)), act))
        while self.schedule and self.schedule[0][0] <= 0:
            self.schedule.pop(0)[1](self)
        self.hooks = []
        for j, h in enumerate(s.hooks):
            obj, opts = _hook_target(sc, h, f"hooks.{j}")
            self.hooks.append(obj if isinstance(obj, types.ModuleType) else obj(self, **_resolve_options(sc, opts, rng, self)))
        self._skillkit = skillkit

    def _file(self, p: str) -> str:
        if self.out is None:
            return p
        self.out.mkdir(parents=True, exist_ok=True)
        return str(self.out / p) if not Path(p).is_absolute() else p

    # -- agents
    def _place(self, sc: Scenario, half: float):
        from murmind.world import AgentSpec

        s, rng = sc.spec, self.rng
        pos, cols = [], {k: [] for k in ("radius", "mass", "sense_radius", "turn_rate", "k_nearest", "type_id")}
        members: dict[str, np.ndarray] = {}
        plan = {"skills": [], "dead": [], "sensors": [], "controllers": [], "memory": []}
        self.draws: dict[str, dict] = {}
        off = 0
        for gi, g in enumerate(s.agents):
            n = g.count
            ids = np.arange(off, off + n)
            each = any(isinstance(getattr(g.body, f.name), dict) for f in fields(Body)) or isinstance(g.type_id, dict)
            body = {k: np.full(n, 0.0 if isinstance(getattr(g.body, k), dict) else getattr(g.body, k), np.float64)
                    for k in ("radius", "mass", "sense_radius", "turn_rate")}
            body["k_nearest"] = np.full(n, 0 if isinstance(g.body.k_nearest, dict) else g.body.k_nearest, np.int64)
            body["type_id"] = np.full(n, gi if g.type_id is None or isinstance(g.type_id, dict) else g.type_id, np.int64)
            local: dict[int, np.ndarray] = {}
            for j, sub in enumerate(g.subsets):  # 1. fraction subsets, before the placement
                if sub.fraction is not None:
                    local[id(sub)] = np.nonzero(rng.random(n) < sub.fraction)[0]
            alive = n if g.alive is None else g.alive
            params = g.skill.params if isinstance(g.skill, SkillRef) else None
            if params == "genome" or (isinstance(params, dict) and "sample" in params):  # 2. initial parameters
                if params == "genome":
                    traits = self._genome(sc, g.skill.name).random(alive, rng)
                else:
                    pool = np.load(sc.path(params["sample"]))[params.get("key", "params")]
                    traits = pool[rng.integers(0, len(pool), alive)]
                params = np.zeros((n, traits.shape[1]), np.float32)
                params[:alive] = traits
            pos.append(self._positions(g.placement, n, half))  # 3. placement

            def subsets(parent_local, subs):  # 4. count subsets, in declaration order, depth first
                for sub in subs:
                    if sub.count is not None:
                        if sub.count > len(parent_local):
                            raise ScenarioError(f"subset {sub.name!r}: count {sub.count} exceeds its parent ({len(parent_local)})")
                        pick = rng.choice(len(parent_local), sub.count, replace=False) if sub.select == "random" \
                            else np.arange(sub.count)
                        local[id(sub)] = parent_local[pick]
                    subsets(local[id(sub)], sub.subsets)

            subsets(np.arange(n), g.subsets)
            gname = g.name or f"group{gi}"
            drawn = {k: _draw(rng, d, n) for k, d in g.draws.items()}  # 5. per-agent draws
            self.draws[gname] = drawn
            names = {**self.vars, **drawn, "index": np.arange(n), "count": n}
            gp = f"agents.{gi}"
            if each:
                for k in ("radius", "mass", "sense_radius", "turn_rate", "k_nearest"):
                    v = getattr(g.body, k)
                    if isinstance(v, dict):
                        body[k] = _per_agent(v, {**names, **body}, n, f"{gp}.body.{k}", body[k].dtype)
                if isinstance(g.type_id, dict):
                    body["type_id"] = _per_agent(g.type_id, {**names, **body}, n, f"{gp}.type_id", np.int64)
            members[gname] = ids
            ctrl = [(np.arange(n), g.controller, g.memory)]
            skill = [(np.arange(n), g.skill, params)]
            sens = [(np.arange(n), x) for x in g.sensors]

            def apply(subs):
                for sub in subs:
                    loc = local[id(sub)]
                    if sub.type_id is not None:
                        body["type_id"][loc] = _per_agent(sub.type_id, {**names, **body}, n, f"subset {sub.name!r} type_id",
                                                          np.int64)[loc] if isinstance(sub.type_id, dict) else sub.type_id
                    for k, v in sub.body.items():
                        body[k][loc] = _per_agent(v, {**names, **body}, n, f"subset {sub.name!r} body.{k}",
                                                  body[k].dtype)[loc] if isinstance(v, dict) else v
                    members[sub.name] = ids[loc]
                    if sub.skill is not None:
                        skill.append((loc, sub.skill, sub.skill.params if isinstance(sub.skill, SkillRef) else None))
                    if sub.controller is not None or sub.memory is not None:
                        ctrl.append((loc, sub.controller, sub.memory))
                    sens.extend((loc, x) for x in sub.sensors)
                    apply(sub.subsets)

            apply(g.subsets)
            for j, (loc, sk, p) in enumerate(skill):  # per-agent parameters, over the final body values
                if isinstance(p, list) and any(isinstance(v, dict) for v in p):
                    skill[j] = (loc, sk, np.stack([_per_agent(v, {**names, **body}, n, f"{gp} skill params.{k}")
                                                   for k, v in enumerate(p)], 1).astype(np.float32))
            for loc, sk, p in skill:
                plan["skills"].append((ids[loc], sk.name if isinstance(sk, SkillRef) else sk,
                                       p[loc] if isinstance(p, np.ndarray) else p))
            if alive < n:
                plan["dead"].append(ids[alive:])
            plan["sensors"].extend((x, ids[loc]) for loc, x in sens)
            for loc, c, mem in ctrl:
                if c is not None:
                    plan["controllers"].append((ids[loc], c))
                if mem is not None:
                    plan["memory"].append((ids[loc], mem))
            for k in cols:
                cols[k].append(body[k])
            off += n
        c = {k: np.concatenate(v) for k, v in cols.items()}
        spec = AgentSpec(pos=np.concatenate(pos), radius=c["radius"], mass=c["mass"], sense_radius=c["sense_radius"],
                         turn_rate=c["turn_rate"], k_nearest=c["k_nearest"], type_id=c["type_id"])
        return spec, members, plan

    def _positions(self, p: Placement, n: int, half: float) -> np.ndarray:
        rng = self.rng
        if p.shape not in _SHAPES:
            fn = registry.get("placement", p.shape)
            opts = _resolve_options(self.scenario, _placement_options(p), rng)
            names, _ = _accepts(fn)
            given = {k: v for k, v in (("half_size", half), ("seed", self.seed), ("rng", rng), ("boxes", self.boxes))
                     if k in names and k not in opts}
            xy = np.asarray(fn(n=n, **given, **opts))
            if xy.shape != (n, 2):
                raise ScenarioError(f"placement {p.shape}: expected ({n}, 2), got {xy.shape}")
            return xy
        if p.shape == "uniform":
            if p.box is None:
                return rng.uniform(-p.extent * half, p.extent * half, (n, 2))
            x0, y0, x1, y1 = p.box
            if x0 == y0 and x1 == y1:
                return rng.uniform(x0, x1, (n, 2))
            return rng.uniform([x0, y0], [x1, y1], (n, 2))
        if p.shape == "disc":
            if p.radius is None:
                raise ScenarioError("placement disc: needs radius")
            a = rng.uniform(0, 2 * np.pi, n)
            rad = p.radius * np.sqrt(rng.uniform(0, 1, n))
            return np.asarray(p.center, float) + np.c_[rad * np.cos(a), rad * np.sin(a)]
        if p.shape == "free":
            region = tuple(p.box) if p.box is not None else ((*p.center, p.radius) if p.radius is not None else None)
            return self.scene.sample_free(n, rng, region, clearance=p.clearance)
        pts = np.load(self.scenario.path(p.points)) if isinstance(p.points, str) else np.asarray(p.points, float)
        if pts.shape != (n, 2):
            raise ScenarioError(f"placement points: expected ({n}, 2), got {pts.shape}")
        return pts

    def _objects(self, sc: Scenario, half: float) -> None:
        """Objects (after the agents' placements, in order), then regions, then extensions."""
        s, world = sc.spec, self.world
        self.objects: dict[str, np.ndarray] = {}
        later = sum(int(a.options["add"].get("count", 0)) for a in s.schedule
                    if a.do == "objects" and isinstance(a.options.get("add"), dict))
        self._object_config = None
        if s.objects or later:
            from murmind.objects import ObjectConfig

            cfg = ObjectConfig(**{"capacity": max(1, sum(o.count for o in s.objects) + later), **(s.object_config or {})})
            self._object_config = cfg
            for j, o in enumerate(s.objects):
                self._add_object_set(o, f"objects{j}", cfg)
        self.regions = None
        if s.regions is not None:
            from murmind.regions import Region, Regions

            rs = [Region(a.name, tuple(a.center), a.radius, None if a.box is None else tuple(a.box), a.deliver, a.released,
                         None if a.types is None else tuple(a.types), polygon=a.polygon, shape=a.shape, args=dict(a.args))
                  for a in s.regions.areas]
            self.regions = world.use(Regions(rs, credit_window=s.regions.credit_window,
                                             log_capacity=s.regions.log_capacity))
        self.extensions = []
        for e in s.extensions:
            c = _check(Component, e, "extension")
            fn = registry.get("extension", c.type)
            ext = fn(**_with_injected(fn, _resolve_options(sc, c.options, self.rng, self), run=self))
            self.extensions.append(world.use(ext) or ext)
        for ls in s.skills.learned:  # learned skills with the batch executor: one BatchExecutor each
            if ls.get("executor") == "batch":
                from murmind.learned import BatchExecutor

                ex = BatchExecutor(world, ls["name"])
                world.attach(ex)
                self.extensions.append(ex)

    def _add_object_set(self, o: ObjectSet, default_name: str, cfg=None) -> np.ndarray:
        """Place and add one object set (and its subsets); run.objects[name] holds the indices."""
        half = self.spec.world["half_size"]
        xy = self._positions(o.placement, o.count, half)
        props = {k: (np.asarray(getattr(o, k)) if isinstance(getattr(o, k), list) else getattr(o, k))
                 for k in ("radius", "mass", "friction", "damping", "angle", "type_id")}
        props["size"] = None if o.size is None else np.asarray(o.size, float)
        picks = []
        for sub in o.subsets:  # each subset: its objects, then their properties
            rng = self.rng if sub.seed is None else np.random.default_rng(sub.seed)
            m = sub.count if sub.count is not None else int(round(sub.fraction * o.count))
            pick = rng.permutation(o.count)[:m] if sub.select == "random" else np.arange(m)
            picks.append((sub.name, pick))
            if m == 0:
                continue
            for k in ("radius", "mass", "friction", "damping", "angle", "type_id", "size"):
                v = getattr(sub, k)
                if v is None:
                    continue
                if k == "size":
                    base = np.broadcast_to(np.asarray(props["size"], float), (o.count, 2)).copy()
                    base[pick] = v
                else:
                    base = np.broadcast_to(np.asarray(props[k]), (o.count,)).copy()
                    if k != "type_id" and base.dtype.kind != "f":
                        base = base.astype(np.float64)
                    base[pick] = v
                props[k] = base
        ids = self.world.add_objects(xy, shape=o.shape, size=props.pop("size"), fixed=o.fixed, config=cfg,
                                     **props, **({"shape_args": o.shape_args} if o.shape_args else {}))
        self.objects[o.name or default_name] = ids
        for name, pick in picks:
            self.objects[name] = ids[np.sort(pick)]
        return ids

    def _fields(self, sc: Scenario) -> None:
        from murmind.ecology import ResourceField
        from murmind.fields import FieldGrid

        half = sc.spec.world["half_size"]
        for name, f in sc.spec.fields.items():
            gen = _lookup("field", f.type, "", ("{}_resources",))
            v = gen(**_with_injected(gen, _resolve_options(sc, f.options, self.rng), half_size=half, seed=self.seed))
            if isinstance(v, ResourceField):
                cap = np.asarray(v.capacity, np.float32)
                self.world.add_field(name, FieldGrid(v.origin, v.cell, cap.shape), cap, update=v.update,
                                     update_hz=f.update_hz or v.update_hz, writable=f.writable, description=f.description)
            else:
                v = np.asarray(v, np.float32)
                self.world.add_field(name, FieldGrid.arena(half, f.cell), v, writable=f.writable,
                                     description=f.description)

    def _genome(self, sc: Scenario, skill=None):
        """The lifecycle's genome; with `genomes`, the genome of `skill` (when it has one)."""
        lc = sc.spec.lifecycle
        if not hasattr(self, "genome"):
            if lc.genomes:
                self.genome = {k: self._make_genome(sc, g, k, f"lifecycle.genomes.{k}") for k, g in lc.genomes.items()}
            else:
                self.genome = self._make_genome(sc, lc.genome, lc.skill, "lifecycle.genome")
        if isinstance(self.genome, dict):
            from murmind import skillkit

            sid = skillkit.get(skill if skill is not None else lc.skill).runs.id
            for k, g in self.genome.items():
                if skillkit.get(k).runs.id == sid:
                    return g
            raise ScenarioError(f"lifecycle.genomes: no genome for skill {skillkit.name_of(sid)!r}")
        return self.genome

    def _make_genome(self, sc: Scenario, g, skill, path: str):
        from murmind.evolution import Genome, forage_genome

        if g == "forage":
            return forage_genome()
        half = sc.spec.world.get("half_size")
        if g == "declared":
            return Genome.for_skill(skill, half_size=half)
        if isinstance(g, dict) and not ({"call", "ref"} & set(g)):
            return Genome.for_skill(skill, half_size=half, **g)
        if isinstance(g, dict):
            return _resolve_options(sc, {"g": g}, self.rng)["g"]
        return _import(g, path, sc.base_dir)()

    def _lifecycle(self, sc: Scenario):
        from murmind.evolution import Lifecycle, at_least

        lc = sc.spec.lifecycle

        def fn(v, path):
            if isinstance(v, str):
                return _import(v, path, sc.base_dir)
            if isinstance(v, dict):
                return _resolve_options(sc, {"r": v}, self.rng)["r"]
            return v

        rep = fn(lc.reproduce, "lifecycle.reproduce")
        ready = at_least(lc.ready["attribute"], lc.ready["at_least"]) if isinstance(lc.ready, dict) and \
            "attribute" in lc.ready else fn(lc.ready, "lifecycle.ready")
        off = lc.offspring_skill if lc.offspring_skill in (None, "inherit") else fn(lc.offspring_skill,
                                                                                    "lifecycle.offspring_skill")
        log = None
        if lc.log and self.write:
            log = self._file("births.jsonl" if lc.log is True else lc.log)
        self._genome(sc)
        return Lifecycle(self.world, self.genome, skill=self._skillkit_id(lc.skill), reproduce_at=lc.reproduce_at,
                         birth_radius=lc.birth_radius, rate_hz=lc.rate_hz, reproduce=rep, log_path=log, seed=self.seed,
                         ready=ready, offspring_skill=off, population=self._population(sc, lc.population))

    def _population(self, sc: Scenario, P):
        from murmind.evolution import PopulationPolicy

        if P is None:
            return None
        if isinstance(P, str):
            P = PopulationRule(P)
        parent = "uniform"
        if P.parent is not None:
            opts = _resolve_options(sc, P.parent.options, self.rng, self)
            for key in ("score", "calls"):
                v = opts.get(key)
                if isinstance(v, dict) and "type" in v:
                    o = dict(v)
                    fn = registry.get("score", o.pop("type"))
                    opts[key] = lambda world, fn=fn, o=o: fn(self, **o)
            if (opts.get("call_cost") or opts.get("lexicographic") is not None) and opts.get("calls") is None:
                opts["calls"] = lambda world: model_calls_score(self)
            parent = {"type": P.parent.type, **opts}
        return PopulationPolicy(P.mode, P.size, P.growth, parent)

    @staticmethod
    def _skillkit_id(name):
        from murmind import skillkit
        from murmind.skills import Skill

        sid = skillkit.get(name).runs.id
        try:
            return Skill(sid)
        except ValueError:
            return sid

    def _backend(self, sc: Scenario, key: str, c: Component):
        shared = self.shared.setdefault("backends", {}) if self.shared is not None else None
        specs = self.shared.get("backend_specs") if self.shared is not None else None
        if specs is not None:  # populations: one instance per backend configuration
            spec = json.dumps([c.type, c.options], sort_keys=True, default=str)
            if specs.setdefault(key, spec) != spec:
                key = f"{key}@{self.shared['population']}"
        if shared is not None and key in shared:
            return shared[key]
        fn = registry.get("backend", c.type)
        opts = _resolve_options(sc, c.options, self.rng, self)
        if "latency" in c.options:
            spec = _latency_spec(c.options["latency"], "latency")
            if spec is None:
                opts["latency"] = None
            else:
                lfn = registry.get("latency", spec[0])
                lo = dict(spec[1])
                if spec[0] == "recorded" and isinstance(lo.get("path"), str):
                    lo["path"] = str(sc.path(lo["path"]))
                base_seed = self.shared.get("seed", self.seed) if self.shared is not None else self.seed
                opts["latency"] = lfn(**_with_injected(lfn, lo, seed=base_seed))
        b = fn(**_with_injected(fn, opts, run=self))
        if shared is not None:
            shared[key] = b
        return b

    def _controller(self, sc: Scenario, c: Controller):
        """(the controller of a `controller` entry, its backend or None)."""
        from murmind.agents import Decision, RuleController, SkillCall
        from murmind.inference import ModelController, parse_json_decision

        if c.type == "rule":
            if c.call:
                fn = _import(c.call, "controller.call", sc.base_dir)
            else:
                fn = (lambda name: lambda i, e, o: Decision([SkillCall(name)]))(c.skill)
            return RuleController(fn), None
        if c.type == "model":
            if isinstance(c.backend, str):
                b = self.backends[c.backend]
            else:
                k = f"_{len(self.backends)}"
                b = self.backends[k] = self._backend(sc, k, c.backend)
            fc = c.formatter or Component("json")
            ffn = registry.get("formatter", fc.type)
            fopts = _resolve_options(sc, fc.options, self.rng, self)
            if isinstance(fopts.get("images"), str):  # a sensor name: its images (e.g. image_camera)
                if fopts["images"] not in self.sensors:
                    raise ScenarioError(f"formatter images: no sensor {fopts['images']!r}"
                                        f"{_hint(fopts['images'], sorted(self.sensors))}")
                fopts["images"] = self.sensors[fopts["images"]].images
            fmt = ffn(**_with_injected(ffn, fopts, run=self))
            if c.parser is None:
                parse = parse_json_decision
            else:
                pfn = registry.get("parser", c.parser.type)
                popts = _resolve_options(sc, c.parser.options, self.rng, self)
                if "run" in _accepts(pfn)[0]:  # only a parser that names it (**bounds go to skill schemas)
                    popts = _with_injected(pfn, popts, run=self)
                parse = pfn(**popts)
            return ModelController(b, fmt, max_tokens=c.max_tokens, parse=parse, model=c.model, version=c.version,
                                   name=c.name), b
        fn = registry.get("controller", c.type)
        return fn(**_with_injected(fn, _resolve_options(sc, c.options, self.rng, self), run=self)), None

    def _cognition(self, sc: Scenario, plan: dict) -> None:
        from murmind.cognition import Cognition as CognitionLayer, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel

        cs = sc.spec.cognition or Cognition()
        for k, b in sc.spec.backends.items():
            self.backends[k] = self._backend(sc, k, b)
        ctrls, first, made = [], None, {}
        for ids, c in plan["controllers"]:
            key = id(c)
            if key not in made:
                made[key], b = self._controller(sc, c)
                first = first or b
            ctrls.append((ids, made[key]))
        own = np.full(self.world.n, -1)
        for k, (ids, _) in enumerate(ctrls):
            own[ids] = k
        objs = [c for _, c in ctrls]
        controllers = [(np.nonzero(own == k)[0], objs[k]) for k in range(len(objs)) if (own == k).any()]
        log, dlog = None, None
        if isinstance(cs.log, dict) or self.libraries is not None:
            from murmind.records import DecisionLog

            d = cs.log if isinstance(cs.log, dict) else {"path": cs.log}
            path = d.get("path")
            path = None if not path else ("decisions.jsonl" if path is True else path)
            meta = d.get("meta")
            if self.shared is not None and "generation" in self.shared:
                meta = {**(meta or {}), "generation": self.shared["generation"]}
            if self.shared is not None and "population" in self.shared:
                meta = {**(meta or {}), "population": self.shared["population"]}
            # with libraries the rows stay in memory (libraries.observe) and are written at close
            self._log_file = self._file(path) if path and self.write else None
            in_memory = self.libraries is not None
            images = d.get("images", "count")
            image_dir = None
            if images == "files":  # PNGs beside the log file; without one, in a shared temporary folder (named by content)
                import os
                import tempfile

                image_dir = (os.path.splitext(self._log_file)[0] + "_images" if self._log_file else
                             os.path.join(tempfile.gettempdir(), "murmind_images"))
            dlog = DecisionLog(None if in_memory else self._log_file, observations=d.get("observations", True),
                               outcomes=d.get("outcomes", True), meta=meta, images=images, image_dir=image_dir)
            if not in_memory:
                self._log_file = None
        elif cs.log and self.write:
            log = self._file("decisions.jsonl" if cs.log is True else cs.log)
        cfg = CognitionConfig(mode=cs.mode, check_hz=cs.check_hz, heartbeat=cs.heartbeat, heartbeat_max=cs.heartbeat_max,
                              heartbeat_growth=cs.heartbeat_growth, cooldown=cs.cooldown,
                              neighbor_change=cs.neighbor_change, max_retries=cs.max_retries,
                              max_neighbors_in_obs=cs.max_neighbors_in_obs, log_path=log, playbooks=cs.playbooks,
                              playbook_keep=cs.playbook_keep)
        channel = None
        if isinstance(cs.channel, dict) and "type" in cs.channel:
            c = _check(Component, cs.channel, "cognition.channel")
            fn = registry.get("channel", c.type)
            channel = fn(**_with_injected(fn, _resolve_options(sc, c.options, self.rng, self), n_agents=self.world.n,
                                          seed=self.seed, run=self))
        elif cs.channel is not None:
            channel = LocalChannel(self.world.n, ChannelConfig(**cs.channel), seed=self.seed)
        obs = {}
        for name in cs.observe_sensors:
            sen = self.sensors[name]
            obs[name] = getattr(sen, "describe", None) or getattr(sen, "received", None) or \
                (lambda i, sen=sen: [{k: np.asarray(v).tolist() for k, v in sen.readings(i).items()}])
        offer = None
        if self.libraries is not None:
            offer = self.libraries.offer
        elif cs.offer is not None:
            offer = _resolve_options(sc, {"offer": cs.offer}, self.rng, self)["offer"]
        self.transfer = make_transfer(sc, self.libraries, self) if self.libraries is not None else None
        self.cognition = cog = CognitionLayer(self.world, controllers, cfg, gateway=first, channel=channel,
                                         max_speed=cs.max_speed, skill_defaults=cs.skill_defaults, sensors=obs or None,
                                         log=dlog, offer=offer, transfer=self.transfer)
        self.decision_log = cog.log
        from murmind.agents import EventKind

        _event_kinds(cs, define=True)
        for e in cs.events:
            c = _check(Component, e, "event")
            fn = registry.get("event", c.type)
            opts = dict(c.options)
            kind = opts.pop("kind", None)
            src = fn(**_with_injected(fn, _resolve_options(sc, opts, self.rng, self), run=self))
            if kind is None:
                cog.add_event_source(src)
            else:
                cog.add_event_source(src, EventKind[str(kind).upper()])
        for ids, mem in plan["memory"]:
            for i in ids:
                cog.memory[i].update(copy.deepcopy(mem))
        self.models = ModelSchedule(self, sc.spec.models) if sc.spec.models else None

    # -- measuring and closing
    def sample(self) -> dict:
        row = {}
        for fn, opts in self.metrics:
            row.update(fn(self, **opts))
        for h in self.hooks:
            if hasattr(h, "sample"):
                row.update(h.sample(self) or {})
        return row

    def results(self) -> dict:
        """Final numbers from the hooks."""
        out = {}
        for h in self.hooks:
            if hasattr(h, "result"):
                out.update(h.result(self) or {})
        return out

    def close(self) -> None:
        for h in self.hooks:
            if hasattr(h, "close"):
                h.close(self)
        if self.write and self.out is not None:
            if self.spec.outputs.state:
                np.savez_compressed(self._file("state.npz"), time=self.world.time, **self.world.agent_state())
            if self.spec.outputs.skills:
                self._skillkit.save_library(self._file("skills.jsonl"))
        if self.cognition is not None:
            self.cognition.close()
            if getattr(self, "_log_file", None) and self.decision_log is not None:
                with open(self._log_file, "w") as f:
                    for row in self.decision_log.rows:
                        f.write(json.dumps(row) + "\n")
        if self.shared is None:
            for b in self.backends.values():
                if hasattr(b, "close"):
                    b.close()
            if self.libraries is not None:
                self.libraries.close()
        if self.lifecycle is not None:
            self.lifecycle.close()
        if self.recorder is not None:
            self.recorder.close()


# ---- model assignment ----------------------------------------------------------------------------
class ModelSchedule:
    """The `models` section: which agents ask which model of their backend, from the start and at given times.

    Each agent keeps its declared controller (formatter, parser, backend); a switch makes it ask another
    model of the same backend (ModelController.with_model, e.g. a LoRA adapter served next to the base
    model), or the declared one again (model null). Entries at 0 apply when the run is built, later ones
    at the first cognition check at or after their time, in order. The controllers for every entry are
    made at build time, so a run restored from a checkpoint has the same controllers. A switch leaves out
    agents whose controller was replaced by other code (e.g. a hook, or murmind.finetune for its own
    agents). Each switch is written to the decision log and to world.events.
    """

    def __init__(self, run, switches: list):
        cog = run.cognition
        if cog is None:
            raise ScenarioError("models: no agent has a controller")
        self.cog, self.world = cog, run.world
        self.base = {int(a): cog.controllers[cog.ctrl[a]] for a in cog.ids}  # declared controller of each agent
        self.steps = []  # (tick, [(ids, target controller)], switch)
        hz = run.world.cfg.physics_hz
        for j, m in enumerate(switches):
            ids = (np.unique(np.concatenate([np.asarray(run.groups[g], int) for g in m.agents])) if m.agents
                   else np.asarray(sorted(self.base), int))
            ids = [int(a) for a in ids if int(a) in self.base]
            by: dict[int, list] = {}
            for a in ids:
                c = self.base[a]
                if not hasattr(c, "with_model"):
                    raise ScenarioError(f"models.{j}: agent {a} has a {type(c).__name__}, not a model controller")
                by.setdefault(id(c), []).append(a)
            targets = []
            for g in by.values():
                c = self.base[g[0]]
                t = c if m.model is None else c.with_model(m.model, m.version)
                servers = getattr(c.gateway, "servers", None)
                if m.model is not None and isinstance(servers, dict) and m.model not in servers:
                    raise ScenarioError(f"models.{j}.model: the backend serves no {m.model!r}"
                                        f"{_hint(m.model, sorted(servers))}")
                if all(t is not x for x in cog.controllers):
                    cog.controllers.append(t)
                targets.append((np.asarray(g, int), t))
            self.steps.append((int(round(m.at * hz)), targets, m))
        self.mine = {id(c) for c in self.base.values()} | {id(c) for st in self.steps for _, c in st[1]}
        self.next = 0
        self.every = cog.every
        while self.next < len(self.steps) and self.steps[self.next][0] <= 0:
            self._apply(self.steps[self.next])
            self.next += 1
        if self.next < len(self.steps):
            run.world.attach(self)

    def _apply(self, step) -> None:
        _, targets, m = step
        cog = self.cog
        for ids, target in targets:
            ok = np.array([k >= 0 and id(cog.controllers[k]) in self.mine for k in cog.ctrl[ids].tolist()], bool)
            if ok.any():
                cog.assign(ids[ok], target, pending=m.pending, wake=m.wake)

    def on_tick(self, world) -> None:
        while self.next < len(self.steps) and world.tick % self.every == 0 and world.tick >= self.steps[self.next][0]:
            self._apply(self.steps[self.next])
            self.next += 1

    def state_dict(self) -> dict:
        return {"next": self.next}

    def load_state_dict(self, d: dict) -> None:
        self.next = int(d["next"])


# ---- running (through murmind.bench) -----------------------------------------------------------
_REDUCE = {"last": lambda v: v[-1], "first": lambda v: v[0], "mean": np.mean, "max": max, "min": min,
           "tail_mean": lambda v: float(np.mean(v[int(len(v) * 0.75):]))}


def _summary(series: list[dict], spec: dict) -> dict:
    keys = []
    for r in series:
        keys += [k for k, v in r.items() if k != "t" and isinstance(v, (int, float)) and not isinstance(v, bool) and k not in keys]
    if not spec:
        return {k: next((r[k] for r in reversed(series) if k in r), None) for k in keys}
    out = {}
    for name, how in spec.items():
        d = {"metric": name, "reduce": how} if isinstance(how, str) else {"metric": name, **how}
        vals = [(r["t"], r[d["metric"]]) for r in series if isinstance(r.get(d["metric"]), (int, float))]
        if "time_to" in d:
            out[name] = next((t for t, v in vals if v >= d["time_to"]), None)
        elif vals:
            out[name] = float(_REDUCE[d.get("reduce", "last")]([v for _, v in vals]))
        else:
            out[name] = None
    return out


class ScenarioTask:
    """A scenario as a murmind.bench Task: `defaults` are the given dotted keys, so bench.sweep can
    vary them (resumable, with seeds) and bench.summarize reduce them (mean and 95% interval)."""

    description = ""

    def __init__(self, scenario: Scenario, keys=(), out=None, shared: dict | None = None):
        self.scenario = scenario
        self.name = scenario.name
        self.description = scenario.spec.description
        self.defaults = {k: scenario.get(k) for k in keys}
        self.out = out
        self.shared = shared

    def build(self, p: dict, seed: int, device: str):
        from murmind.bench import Episode

        if p.get("fail_fraction"):
            raise ScenarioError("give failures in the scenario (failures: [{at, fraction}]), not fail_fraction")
        ov = {k: v for k, v in p.items() if k not in ("fail_fraction", "fail_at")}
        sc = self.scenario.with_overrides({**ov, "seed": seed, "world.device": device})
        run = Run(sc, self.out, self.out is not None, self.shared)
        s, world = sc.spec, run.world
        hz = world.cfg.physics_hz
        every = max(1, int(round(s.metrics.every * hz)))
        end = int(round(s.duration * hz))
        hooks = [(h, max(1, int(round(h.every * hz)))) for h in run.hooks if getattr(h, "every", None) and hasattr(h, "on_step")]
        frng = np.random.default_rng(seed + 7919)
        fails = sorted(((int(round(f.at * hz)), f) for f in s.failures), key=lambda x: x[0])
        ecology = s.ecology is not None
        holder = {}
        sched = run.schedule

        def fail(f) -> None:
            pool = np.concatenate([run.groups[a] for a in f.agents]) if f.agents else np.arange(world.n)
            ids = frng.choice(pool, int(round(f.fraction * len(pool))), replace=False)
            if f.action == "kill":
                world.kill(ids)
            else:
                world.set_skill(ids, "stop", [])

        def step(dt: float) -> None:  # to the next measurement time, so measurements fall on multiples of `every`
            target = min((world.tick // every + 1) * every, end)
            while world.tick < target:
                stops = [target] + [(world.tick // k + 1) * k for _, k in hooks] + [t for t, _ in fails if t > world.tick]
                if sched:
                    stops.append(max(sched[0][0], world.tick + 1))
                world.step(min(stops) - world.tick)
                while sched and sched[0][0] <= world.tick:  # timed actions, before the hooks
                    sched.pop(0)[1](run)
                for h, k in hooks:
                    if world.tick % k == 0:
                        h.on_step(run)
                while fails and fails[0][0] <= world.tick:
                    fail(fails.pop(0)[1])
            if ecology and world.n_alive == 0:
                holder["ep"].seconds = world.time  # extinct: stop here

        def summarize(series):  # bench.run calls it before close
            return {**_summary(series, s.metrics.summary), **run.results()}

        sample = run.sample
        ck = s.checkpoint
        self._state = _RunState(frng)
        if ck is not None:  # saved after the measurement at these ticks, with the series so far
            from murmind.bench.core import _round

            times = set(ck.at) | ({k * ck.every for k in range(1, int(s.duration / ck.every + 1e-9) + 1)} if ck.every else set())
            ticks = {int(round(t * hz)) for t in times if t <= s.duration + 1e-9}
            state = self._state

            def sample():
                row = run.sample()
                state.series.append({"t": round(world.time, 3) if state.series else 0.0, **_round(row)})
                if world.tick in ticks:
                    t = round(world.tick / hz, 6)
                    path = run._file(ck.path.format(t=f"{t:g}"))
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    world.save(path, extra=self._extra(run), in_flight=ck.in_flight)
                return row

        ep = Episode(world, s.duration, sample, summarize, step=step, close=run.close,
                     info={"scenario": s.name, "scene": run.scene.params, "source": sc.source})
        holder["ep"] = ep
        self._fails = fails
        self.last_run = run
        return ep

    def _extra(self, run) -> dict:
        """What a checkpoint holds besides the world (murmind.checkpoint saves the world, its objects, regions,
        cognition, channel, backends in fast mode and the libraries offered): the series so far, the failure
        generator, the scenario's generator and the hooks that have state_dict / load_state_dict."""
        out = {"scenario": self._state, "rng": run.rng}  # rng: objects built with {call: ...} may draw from it
        for j, h in enumerate(run.hooks):
            if hasattr(h, "state_dict") and hasattr(h, "load_state_dict"):
                out[f"hook{j}"] = h
        return out

    def resume(self, path: str, device: str, verbose: bool = False) -> dict:
        """Build the run, restore a checkpoint into it and run to the end; same return value as murmind.bench.run."""
        import time

        from murmind.bench.core import _round

        seed = self.scenario.spec.seed
        ep = self.build({}, seed, device)
        run, world = self.last_run, ep.world
        world.restore(path, extra=self._extra(run))
        self._fails[:] = [x for x in self._fails if x[0] > world.tick]
        run.schedule[:] = [x for x in run.schedule if x[0] > world.tick]
        series = list(self._state.series)
        every = self.scenario.spec.metrics.every
        t_start, t0 = world.time, time.perf_counter()
        while world.time < ep.seconds - 1e-9:
            ep.step(min(every, ep.seconds - world.time))
            world.sync()
            row = {"t": round(world.time, 3), **_round(ep.sample())}
            series.append(row)
            if verbose:
                print(json.dumps(row), flush=True)
        wall = time.perf_counter() - t0
        result = _round(ep.summarize(series))
        ep.close()
        return {"task": self.name, "params": {"fail_fraction": 0.0, "fail_at": 0.0}, "seed": seed, "result": result, "series": series,
                "wall_s": round(wall, 2), "realtime_factor": round((ep.seconds - t_start) / max(wall, 1e-9), 2),
                "resumed_from": str(path), **ep.info}


class _RunState:
    """Checkpointed with the world: the measurements so far and the failure generator."""

    def __init__(self, frng):
        self.series: list[dict] = []
        self.frng = frng

    def state_dict(self) -> dict:
        from murmind.checkpoint import rng_state

        return {"series": copy.deepcopy(self.series), "frng": rng_state(self.frng)}

    def load_state_dict(self, d: dict) -> None:
        from murmind.checkpoint import set_rng_state

        self.series = list(d["series"])
        set_rng_state(self.frng, d["frng"])


# ---- built-in metrics --------------------------------------------------------------------------
@registry.register("metric", "order")
def order(run) -> dict:
    """Polarization, local order, mean speed and the number alive (World.observe)."""
    return run.world.observe()


@registry.register("metric", "groups")
def groups(run, link: float = 1.6, angle: float | None = None, min_size: int = 5) -> dict:
    """Groups: neighbors closer than `link` heading within `angle` degrees (default 45) of each other."""
    from murmind.groups import group_labels, group_stats

    w = run.world
    cap = w.cfg.neighbor_capacity
    a = np.pi / 4 if angle is None else np.deg2rad(angle)
    lab = group_labels(w.pos.numpy()[:, :2], w.heading.numpy()[:, :2], w.nbr.numpy().reshape(-1, cap),
                       w.nbr_count.numpy(), link, a)
    return group_stats(lab, min_size, w.alive.numpy())


@registry.register("metric", "lifecycle")
def lifecycle(run) -> dict:
    """Population, births, deaths and the traits of the living (evolution.Lifecycle.stats)."""
    return run.lifecycle.stats() if run.lifecycle is not None else {}


@registry.register("metric", "food")
def food(run) -> dict:
    """Share of the living on a cell with food, capacity where they stand over the mean, resource left."""
    res, w = run.resources, run.world
    if res is None:
        return {}
    alive = w.alive.numpy().astype(bool)
    on_food = food_index = 0.0
    if alive.any():
        xy = w.pos.numpy()[alive, :2]
        c = np.clip(((xy - np.array(res.origin)) / res.cell).astype(int), 0, res.capacity.shape[0] - 1)
        here = res.capacity[c[:, 1], c[:, 0]]
        on_food = float((here > 0).mean())
        food_index = float(here.mean() / res.capacity.mean())
    return {"on_food": on_food, "food_index": food_index, "resource_left": float(w.res.numpy().sum() / res.total)}


@registry.register("metric", "goal")
def goal(run, target: list, radius: float, prefix: str = "") -> dict:
    """Share of agents within `radius` of `target` and the median distance to it."""
    d = np.linalg.norm(run.world.pos.numpy()[:, :2] - np.asarray(target, float), axis=1)
    return {f"{prefix}at_goal": float(np.mean(d < radius)), f"{prefix}median_dist": float(np.median(d))}


@registry.register("metric", "cognition")
def cognition(run, memory_key: str | None = None) -> dict:
    """Decisions, wakes, invalid answers, pending requests, messages; with memory_key, the share of
    controlled agents whose memory holds it."""
    cog = run.cognition
    if cog is None:
        return {}
    out = {**{k: v for k, v in cog.stats.items() if k != "by_event"}, "pending": len(cog.pending)}
    if cog.channel is not None:
        out["messages"] = cog.channel.stats["messages"]
    if memory_key:
        out[f"memory_{memory_key}"] = sum(1 for i in cog.ids if memory_key in cog.memory[i]) / max(1, len(cog.ids))
    return out


@registry.register("metric", "deliveries")
def deliveries(run, region: str | None = None, objects: str | None = None, types: list | None = None,
               prefix: str = "") -> dict:
    """Objects delivered to a region (default: all delivering regions), per minute, per agent and minute; with
    `objects` (an object set) the delivered share and time_to_half (when half of the set was in); with `types` the
    deliveries of each of those object types (delivered_type<k>)."""
    reg, w = run.regions, run.world
    if reg is None:
        return {}
    got = reg.delivered(region) if region is not None else sum(reg.delivered().values())
    t = max(w.time, 1e-9)
    out = {"delivered": got, "delivered_per_min": 60.0 * got / t, "per_robot_per_min": 60.0 * got / t / max(w.n, 1)}
    log = None
    if objects is not None or types:
        log = [e for e in reg.log() if region is None or e["region"] == region]
    if objects is not None:
        m = len(run.objects[objects])
        half_n = int(np.ceil(0.5 * m))
        out["delivered_fraction"] = got / max(m, 1)
        out["time_to_half"] = log[half_n - 1]["time"] if len(log) >= half_n > 0 else None
    for k in types or []:
        out[f"delivered_type{k}"] = sum(1 for e in log if e["type"] == k)
    return {prefix + k: v for k, v in out.items()}


@registry.register("metric", "holding")
def holding(run, key: str = "carrying") -> dict:
    """Share of the agent slots holding an object."""
    o = run.world.objects
    return {key: float(np.mean(o.held.numpy() >= 0))} if o is not None else {}


@registry.register("metric", "libraries")
def libraries(run) -> dict:
    """Mean and largest library size and the number of distinct learned skills held (per-agent libraries)."""
    libs = run.libraries
    if libs is None:
        return {}
    alive = run.world.alive.numpy().astype(bool)
    sizes = [len(lib) for a, lib in enumerate(libs.libs) if alive[a]]
    return {"library_mean": float(np.mean(sizes)) if sizes else 0.0, "library_max": max(sizes, default=0),
            "library_distinct": len(libs.frequencies(alive))}


@registry.register("event", "regions")
def regions_event(run, kinds: list | None = None):
    """Wakes agents that entered or left a region or were credited with a delivery (murmind.regions); `kinds` picks
    among delivered, entered, left."""
    return run.regions.event_source(tuple(kinds) if kinds is not None else ("delivered", "entered", "left"))


@registry.register("event", "object_seen")
class ObjectSeen:
    """Wakes agents that hold nothing and now see a free object (nobody holds it) after seeing none, through the
    object sensor `sensor`; the event carries {"event": event}."""

    def __init__(self, run, sensor: str = "objects", event: str = "object_seen"):
        self.sensor, self.world, self.event = run.sensors[sensor], run.world, event
        self.saw = np.zeros(run.world.n, bool)

    def __call__(self, now: float) -> list:
        s = self.sensor
        free = ((s.read("id") >= 0) & (s.read("holders") == 0)).any(1)
        free &= self.world.objects.held.numpy() < 0
        new = np.flatnonzero(free & ~self.saw)
        self.saw = free
        return [(new, {"event": self.event})] if len(new) else []


@registry.register("score", "deliveries")
def deliveries_score(run) -> np.ndarray:
    """Objects each agent delivered (credited to the holders, murmind.regions)."""
    return run.regions.deliveries()


@registry.register("score", "model_calls")
def model_calls_score(run) -> np.ndarray:
    """Model decisions of each slot's current occupant (Cognition.calls; zeros without cognition)."""
    cog = run.cognition
    return np.asarray(cog.calls, float) if cog is not None else np.zeros(run.world.n)


@registry.register("score", "attribute")
def attribute_score(run, name: str) -> np.ndarray:
    """A per-agent attribute or world array, e.g. energy."""
    return np.asarray(getattr(run.world, name).numpy(), float)


@registry.register("placement", "free_cells")
def free_cells(n: int, half_size: float, rng, boxes, cell: float = 1.0, clearance: float = 0.6,
               jitter: float = 0.2) -> np.ndarray:
    """One point in each of n grid cells drawn without replacement among the free ones (cells of `cell` m whose
    center is more than `clearance` from every box, switched off or not, and the walls), moved by up to `jitter`."""
    from murmind.environment import occupancy

    occ, origin = occupancy(half_size, boxes, cell, clearance)
    i, j = np.nonzero(~occ)
    if len(i) < n:
        raise ScenarioError(f"placement free_cells: only {len(i)} free cells for {n}")
    pick = rng.choice(len(i), n, replace=False)
    return np.stack([origin[0] + j[pick] * cell + 0.5 * cell, origin[1] + i[pick] * cell + 0.5 * cell], 1) + \
        rng.uniform(-jitter, jitter, (n, 2))


# ---- built-in actions (schedule) ---------------------------------------------------------------
# An action is registered under kind "action": a factory fn(run, **options), called when the run is built, that
# returns what to do at the time, a callable (run) -> None. A factory may have `validate(scenario, options, path)`.
def _ids(run, agents) -> np.ndarray:
    if not agents:
        return np.arange(run.world.n)
    return np.unique(np.concatenate([np.asarray(run.groups[a], int) for a in agents]))


def _known(name, names, path, what):
    if name not in names:
        raise ScenarioError(f"{path}: no {what} {name!r}{_hint(name, names)}")


@registry.register("action", "obstacle")
def obstacle_action(run, name: str, active: bool = True):
    """Switch an obstacle (environment.obstacles) on or off."""
    i = run.obstacles[name]
    return lambda run: run.world.set_box_active(i, active)


obstacle_action.validate = lambda sc, o, p: _known(o.get("name"), _obstacle_names(sc.spec), f"{p}.name", "obstacle")


@registry.register("action", "skill")
def skill_action(run, skill: str, params: list | dict | None = None, agents: list | None = None):
    """Give agents (groups or subsets, default all) a skill with parameters."""
    ids = _ids(run, agents)
    return lambda run: run.world.set_skill(ids, skill, params)


skill_action.validate = lambda sc, o, p: _skill(o.get("skill"), f"{p}.skill")


@registry.register("action", "kill")
def kill_action(run, agents: list | None = None, fraction: float = 1.0):
    """Remove agents: a share `fraction` of the living ones among `agents` (drawn from the scenario's generator)."""
    ids = _ids(run, agents)

    def act(run):
        alive = ids[run.world.alive.numpy()[ids] > 0]
        k = int(round(fraction * len(alive)))
        run.world.kill(alive if k == len(alive) else run.rng.choice(alive, k, replace=False))
    return act


@registry.register("action", "spawn")
def spawn_action(run, group: str, count: int | None = None, placement: dict | None = None, skill: str = "stop",
                 params: list | dict | None = None):
    """Bring free slots of a group to life (the first `count` dead ones, default all), placed by `placement`."""
    ids, where = run.groups[group], _make(Placement, placement or {}, "placement")
    half = run.spec.world["half_size"]

    def act(run):
        w = run.world
        dead = ids[w.alive.numpy()[ids] == 0][:count]
        if len(dead):
            _, q = w._skill_row(skill, params)
            w.spawn(dead, run._positions(where, len(dead), half), skill, q)
    return act


def _spawn_check(sc, o, p):
    _known(o.get("group"), [x for _, g, _ in _walk_groups(sc.spec) if (x := g.name)], f"{p}.group", "group")
    _skill(o.get("skill", "stop"), f"{p}.skill")
    _validate_placement(_make(Placement, o.get("placement") or {}, f"{p}.placement"), f"{p}.placement")


spawn_action.validate = _spawn_check


@registry.register("action", "field")
def field_action(run, name: str, value: Any = None, scale: float | None = None, add: float | None = None):
    """Change a world field: set it to `value` (a number or values), or multiply by `scale`, or add `add`."""
    f = run.world.fields[name]

    def act(run):
        v = f.numpy()
        f.set(np.broadcast_to(np.asarray(value, v.dtype), v.shape) if value is not None else
              v * scale if scale is not None else v + add)
    return act


def _field_check(sc, o, p):
    if sum(o.get(k) is not None for k in ("value", "scale", "add")) != 1:
        raise ScenarioError(f"{p}: give one of value, scale, add")


field_action.validate = _field_check


@registry.register("action", "objects")
def objects_action(run, add: dict | None = None, remove: str | None = None):
    """Add an object set (as in `objects`, placed at the time) or remove one by name."""
    spec = _make(ObjectSet, add, "add") if add is not None else None

    def act(run):
        if spec is not None:
            run._add_object_set(spec, f"objects{len(run.objects)}", run._object_config)
        if remove is not None:
            run.world.remove_objects(run.objects[remove])
    return act


def _objects_check(sc, o, p):
    if (o.get("add") is None) == (o.get("remove") is None):
        raise ScenarioError(f"{p}: give add or remove")
    if o.get("add") is not None:
        ob = _make(ObjectSet, o["add"], f"{p}.add")
        _validate_placement(ob.placement, f"{p}.add.placement")
        if not ob.name:
            raise ScenarioError(f"{p}.add.name: objects added later need a name")


objects_action.validate = _objects_check


@registry.register("action", "region")
def region_action(run, name: str, remove: bool = False, center: list | None = None, radius: float = 1.0,
                  box: list | None = None, polygon: list | None = None, shape: str | None = None, args: dict | None = None,
                  deliver: str | None = None, released: bool = False, types: list | None = None):
    """Add a region, or give an existing one new geometry and rules; `remove` empties it (it keeps its index and
    counts and contains nothing)."""
    from murmind.regions import Region

    if remove:
        r = Region(name, (1e9, 1e9), 0.0)
    else:
        r = Region(name, tuple(center or (0.0, 0.0)), radius, None if box is None else tuple(box), deliver, released,
                   None if types is None else tuple(types), polygon=polygon, shape=shape, args=dict(args or {}))

    def act(run):
        regs = run.regions
        if any(x.name == name for x in regs.regions):
            regs.replace(name, r)
        else:
            regs.add(r)
    return act


def _region_check(sc, o, p):
    if sc.spec.regions is None:
        raise ScenarioError(f"{p}: needs a regions section")
    if o.get("deliver") not in (None, "count", "remove"):
        raise ScenarioError(f"{p}.deliver: {o['deliver']!r}{_hint(o['deliver'], ['count', 'remove'])}")


region_action.validate = _region_check


@registry.register("action", "controller")
def controller_action(run, controller: dict, agents: list | None = None, pending: str = "drop", wake: bool = False):
    """Give agents another controller (as in agents[].controller); made when the run is built."""
    if run.cognition is None:
        raise ScenarioError("schedule: a controller action needs cognition (some agent with a controller)")
    c, _ = run._controller(run.scenario, _make(Controller, controller, "controller"))
    cog = run.cognition
    if all(c is not x for x in cog.controllers):
        cog.controllers.append(c)
    ids = _ids(run, agents)
    return lambda run: cog.assign(ids, c, pending=pending, wake=wake)


def _controller_check(sc, o, p):
    _validate_controller(sc, _make(Controller, o.get("controller"), f"{p}.controller"), f"{p}.controller")
    if o.get("pending", "drop") not in ("drop", "land"):
        raise ScenarioError(f"{p}.pending: {o['pending']!r}{_hint(o['pending'], ['drop', 'land'])}")
    if sc.spec.cognition is None and not any(True for _ in _controllers(sc.spec)):
        raise ScenarioError(f"{p}: needs cognition (some agent with a controller)")


controller_action.validate = _controller_check


@registry.register("action", "call")
def call_action(run, fn: str, args: dict | None = None):
    """Call fn(run, **args) ('module:fn' or 'file.py:fn')."""
    target = _import(fn, "call.fn", run.scenario.base_dir)
    return lambda run: target(run, **(args or {}))


call_action.validate = lambda sc, o, p: _import(o.get("fn"), f"{p}.fn", sc.base_dir)


# ---- schema reference --------------------------------------------------------------------------
def reference() -> str:
    """The schema as Markdown tables, generated from the dataclasses above."""
    hints_name = {Spec: "top level", Environment: "environment", Obstacle: "environment.obstacles[]",
                  FieldSpec: "fields.<name>", Group: "agents[]",
                  Body: "agents[].body", Placement: "agents[].placement", SkillRef: "skill (mapping form)",
                  Subset: "agents[].subsets[]", Controller: "controller", ObjectSet: "objects[]",
                  ObjectSubset: "objects[].subsets[]",
                  RegionsSpec: "regions", RegionArea: "regions.areas[]", Skills: "skills", Cognition: "cognition",
                  Lifecycle: "lifecycle", PopulationRule: "lifecycle.population", Libraries: "libraries", Transfer: "libraries.transfer", Generations: "generations",
                  Metrics: "metrics", Record: "record", Failure: "failures[]", ModelSwitch: "models[]", Action: "schedule[]",
                  Populations: "populations", Population: "populations.members[]", Checkpoint: "checkpoint",
                  Outputs: "outputs"}
    out = []
    for cls, title in hints_name.items():
        out.append(f"#### {title}\n\n| key | type | default | |\n|---|---|---|---|")
        hints = typing.get_type_hints(cls)
        for f in fields(cls):
            if f.default is not MISSING:
                d = json.dumps(f.default)
            elif f.default_factory is not MISSING:
                v = f.default_factory()
                d = "{}" if hasattr(v, "__dataclass_fields__") else json.dumps(v)
            else:
                d = "required"
            t = _tname(hints[f.name]).replace("murmind.scenario.", "").replace("NoneType", "null").replace("|", "or")
            out.append(f"| `{f.name}` | {t} | {d} | {f.metadata.get('doc', '')} |")
        out.append("")
    return "\n".join(out)
