# Changelog

## Unreleased

- **Skills as genes.** A composite's steps are blocks that may carry conditions (`when`, `unless`), alternatives tried in order, a repeat count, `until` conditions that end a block (done, fail or wake) and `on_fail`; nesting is by reference to other composites. Composites that use none of these run as before. `murmind.genes` checks them, writes them in one line for models (`genes.line`) and runs them in an interpreter inside `Cognition`, advanced only when a skill ends, a condition holds or a block's time is up; a stop asked by a gene wakes the controller with `SKILL_ABORTED`. Checkpoints keep running genes.
- **Conditions.** `murmind.conditions`: predicates over an agent's own state and surroundings, registered like skills (`@predicate`, Warp functions, or host functions) and evaluated for all agents at once, one kernel per condition in use; parameters may be per agent (`$param`). Built in: `neighbors_at_least`, `message_received`; foraging: `carrying`, `seed_in_sight`, `at_home`.
- **Alleles.** `SkillLibraries.set_allele` gives an agent its own values of a gene's parameters (thresholds, repeat counts) without a new skill; offspring inherit them, `Cognition(alleles=libs.allele)` runs them, and the diversity record counts them (`allele_spread`).
- **Library diversity.** `skilllearn.diversity` measures how different the robots' libraries and skill use are: distinct genotypes, their entropy, block distance between libraries (by content fingerprints, so a renamed copy is the same gene), use entropy and division of labour. Every `SkillLibraries.record()` line carries it as `diversity` (`diversity=False` leaves it out).
- **Prefix caching.** `murmind serve` starts vLLM with `--enable-prefix-caching` (`--no-prefix-caching` turns it off).
- **Sticky routing.** `RemoteGateway(routing="sticky")` keeps each agent on one replica, falling back to the least busy one while it is down; `continuous.py --routing sticky`.
- **Independent replicas.** A replica of `murmind serve` that stops or does not start leaves the others serving; `--stop-together` stops them all.
- **Population policies.** A Lifecycle can keep its population fixed, above a floor, under a cap or growing logistically toward a capacity while selection goes on. Free slots are refilled from parents chosen by a pluggable rule (`uniform`, `fitness`, `tournament`, `local`); refills inherit like any birth and are marked in the birth log. Scenario files set it under `lifecycle.population`.
- **Motion primitives example.** `examples/skill_evolution/primitives.py`: foragers controlled through short motion primitives, one skill per answer, offered by situation; `continuous.py --controller primitive`.
- **Continuous skill evolution.** `continuous.py` gains `--regrow` (piles regrow at a fixed rate), `--transfer periodic`, `--replace` (a fixed population refilled by recent own deliveries), `--value-forget` (a learned skill leaves when it delivers less than its first primitive), `--frozen` and `--library` (a fixed library for every robot), `--first-life`, `deliveries.jsonl`, and idle, depth and learned-call metrics per window.
- **Resume.** `continuous.py --resume` drops delivery records and decision logs written after the checkpoint, and a finished replay is closed once.
- **Skill value.** `SkillValue` counts calls and hits of learned skills per origin, shared by inherited and transferred copies; `forget` and the `value_forget` operator drop skills whose hit rate falls below their first primitive's or a fixed rate; `Periodic(pick="value")` and the `value` acceptance rule pass skills by their rate.
- **Adapters bound to skill libraries.** `LibraryAdapters` binds model adapters to library versions (fingerprints or labels); `ModelController(route=...)` sends each agent's request to the adapter of its own library, falling back to the controller's model, and records the version as `library`.
- **Labels from later outcomes.** `dataset.label` and `dataset.Later` mark decisions by whether the same individual produced a matching event within a window, with the delay; a slot reused by a newborn counts as another individual (decision records carry `born` once a slot has had a birth, or a Lifecycle birth log); `--events`, `--births` and `--keep hit` on the dataset command line.

## 0.1.0

First release.

- **World.** A 2D swarm world on the GPU with NVIDIA Warp, also running on the CPU: bodies with radius, mass and turn rate, collisions, obstacles and scenes, pushable objects, regions, resource fields, births and deaths.
- **Skills.** Motion primitives written as Warp functions, presets, composites that nest inside each other, playbooks in the Agent Skills format (`SKILL.md`), and learned skills from reinforcement learning policies.
- **Skill libraries.** A library on every robot. The swarm summarizes new skills from its own decisions, tests them and adds them to its libraries. Libraries pass from parent to offspring and between neighbors over the local radio, and evolve over generations inside one run.
- **Model control.** Controllers backed by vLLM, SGLang or any OpenAI-compatible server, a different model or LoRA adapter per robot, switched while the world runs. Fast mode delivers each answer after a declared latency. `murmind serve` starts vLLM servers and `murmind loadtest` measures them.
- **Sensors.** Lidar, neighbors with field of view and occlusion, range-and-bearing radio, semantic camera, field sensor, contact, proprioception, and an image camera that renders each robot's view for vision-language models.
- **Ecology and evolution.** Energy, reproduction with heritable traits and skill libraries, generations and populations.
- **Scenario files.** A whole experiment in one YAML or JSON file, with `murmind run`, `sweep`, `summary`, `validate`, `list` and `schema`. Scenarios that ship with the package run by name, for example `murmind run flocking`, and `murmind scenarios` lists them.
- **Experiments.** Parameter sweeps over seeds, built-in benchmark tasks, checkpoints of all state to resume or fork a run, recordings (`.mrec`).
- **Visualization and export.** Top-down videos (`murmind viz render`), replay in Rerun, export to OpenUSD.
- **Training.** A reinforcement learning environment over one shared world, and decision logs exported as fine-tuning data for TRL, verl and OpenRLHF.
- **Plugins.** A registry for skills, sensors, fields, backends, scenes and metrics, extended by third-party packages through entry points.
