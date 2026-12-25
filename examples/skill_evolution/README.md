# Skill libraries that evolve over generations

Every robot of a central-place foraging swarm is controlled by a foundation model and carries its own skill library. A robot is offered the base foraging skills and the learned skills of its library. Libraries are inherited from parent to offspring and varied on the way, and selection on the robots selects the libraries. A generation is one episode, so the library improves over hundreds of generations inside one run, with no separate A/B evaluation of each candidate skill.

The task is `murmind.bench.foraging`: the nest at the center, no pheromones, every robot forages, seeds placed by one of Hecker and Moses' distributions (`random`, `power_law`, `clustered`), fresh positions every generation (`--layouts L` cycles through L layouts instead; `--layouts 1` keeps one, which takes the layout out of the curve over generations).

## One generation

1. **Run** an episode of `--seconds` with the current libraries. The model is woken only on events: a skill done or failed (`search` is done when a free seed comes into sight, `pick_up` when the robot holds it, `bring_home` when the seed is dropped at home), a seed delivered, a free seed coming into sight while the robot carries nothing, a message, optionally a change in the number of neighbors (`--encounter k`), and a fallback heartbeat (`--heartbeat`, 60 s). A composite skill runs to its end without waking the model.
2. **Observe**: each robot's own decisions and outcomes join its lineage's evidence (the last `--memory` generations).
3. **Record** one line of `generations.jsonl`.
4. **Breed**: each slot of the next generation gets a parent by tournament (`--tournament`, 3) on the robots' own deliveries in the episode, inherits the parent's library, and the operators vary the copy:
   - `Forget`: drops learned skills the lineage has not called for `--forget-after` generations;
   - `Summarize` (probability `--p-summarize`): SequenceMiner and PresetMiner on the lineage's own evidence, validated; the first new proposal joins;
   - `Chain` (probability `--p-chain`): a composite of two skills the lineage called one after the other, a composite call counting as one unit, so composites nest generation by generation.

   A library holds at most `--max-skills` learned skills. Selection here is the experimenter's, between episodes; the robots decide from local information only. For selection inside one continuing world, `SkillLibraries.attach(lifecycle)` passes libraries on at the births of a `murmind.evolution.Lifecycle` (energy-based local reproduction).

A proposal is registered once (the skill registry is global) and offered only to the robots whose library holds it. A proposal with the definition of a skill in the pool joins under that name. Skills no library holds any more are unregistered.

## Skills passed between robots

With `--transfer`, skills also spread inside an episode, from robot to robot over the local channel (`murmind.skilllearn.SkillTransfer`), besides inheritance between generations. A skill message carries the skill's name, kind and definition, with the channel's range, delay and loss; a receiver whose pool no longer holds the skill registers it again from the definition.

- Who sends: `--transfer model` offers the model a `share_skill` field over its own learned skills (listed as "shareable skills" in the observation; the mock model sends its longest learned skill to the robots around it after each delivery); `--transfer periodic` is a rule, every `--transfer-every` seconds each robot sends the skill it called most; `--transfer both` uses both. `--transfer-cooldown` spaces a robot's sends.
- Who accepts: `--accept lru` (default) takes every skill, and a full library first drops the skill the robot used least recently; `--accept higher_score` takes a skill when the sender has delivered more seeds in the episode; `--accept probability` takes it with probability `--accept-p`.
- An accepted skill is offered from the receiver's next wake on and listed in that observation ("skills received").

Each line of `generations.jsonl` then has `transfers`: skills sent (`by` trigger), received and accepted, refused, already held, and the accepted transfers per skill. `skills.jsonl` has one line per accepted transfer (`"event": "transfer"`, time, generation, sender, receiver, skill), so spread by communication and spread by inheritance can be told apart.

```
python examples/skill_evolution/skill_evolution.py --generations 6 --n 50 --seconds 60 --half-size 12 --seeds 300 --device cpu \
    --transfer both --out runs/evo_transfer
```

In this mock run the first generation has no learned skills yet; from the second on, robots sent 50 to 178 skills per generation, 290 were accepted over the six generations, and skills summarized in one lineage reached all 50 robots within two generations. Without `--transfer` the results are those of a run without transfer.

## One continuing world

`continuous.py` runs the same robots in one world that never resets: every robot lives `--lifespan` seconds, a robot with `--credit` own deliveries has an offspring in a free slot beside it, the offspring inherits the parent's library and the operators vary it, and one line goes to `generations.jsonl` every `--window` seconds.

- `--controller primitive` (`primitives.py`): short motion primitives (`search_step`, `step_to`, `carry_step`, `grab`, `release`), each at most 3 s, one skill per answer. Only the skills that apply in the robot's situation are offered; a learned skill applies when its first primitive does. A learned composite runs its primitives back to back without waking the model.
- `--social` (with `--controller primitive`): each robot sees the robots within `--neighbor-range` meters (default 3) with its own sensor (`Neighbors(max_range, holding=True)`, independent of messages): the nearest 5 in the observation, with position in the home frame, heading and whether each carries a seed. Three more primitives use them: `toward_carrier` walks back along the trail of a carrier in sight (`back_trail`), `follow` walks behind a robot that carries nothing and heads away from home (`follow_neighbor`), `spread` walks away from robots that carry nothing within 2 m (`disperse`). Each is offered only when it applies.
- `--regrow R`: each pile regrows R seeds per second up to its first size (default: a delivered seed grows back at once in its own pile).
- `--transfer periodic`: every `--transfer-every` seconds each robot sends the learned skill it called most to its neighbors.
- `--population fixed|floor:N|cap:N|logistic:K[:r]` with `--parent uniform|fitness|tournament[:k]|local[:radius]`: the Lifecycle's population policy. `--replace` is `--population fixed` without earned births, each refill's parent drawn by its own deliveries in the last `--replace-window` seconds plus `--replace-eps`.
- `--value-forget`: a learned skill leaves a library when the lineage's rate of own deliveries within 60 s of calling it falls below that of the primitive it starts with (at least `--value-min` calls of both, decayed by `--value-decay` per window).
- `--frozen`: no operators, libraries never change. `--library FILE`: a JSON file `{"skills": [{name, kind, description, definition}, ...], "library": [names]}` whose skills every robot starts with. Together they evaluate a fixed library.
- `--first-life a b`: the first robots live a uniform share in [a, b] of `--lifespan`.
- `--resume` continues from `checkpoint.mckpt` and drops the records written after it.

Outputs besides those below: `deliveries.jsonl` (time, robot, seeds) and `births.jsonl`; `generations.jsonl` also has the decisions per delivery, the share of calls to learned skills, the share of robots standing still waiting for an answer (`idle_share`), the depth of held skills above the base skills, seeds left, refills and value-forgotten skills.

```
python examples/skill_evolution/continuous.py --controller primitive --replace --n 40 --seeds 200 --half-size 12 \
    --clusters 4 --lifespan 60 --window 30 --hours 0.05 --device cpu --out runs/cont_primitive
```

## Skill value

`Forget` drops skills that go unused. `SkillValue` also judges skills by what follows them: for each learned skill it counts calls and hits, a hit being a decision that the user's outcome signal calls good (for example, the robot delivered within 60 s). Copies of a skill inherited from a parent or received from a neighbor share the tally of the copy they came from. A skill with at least `min_calls` calls whose hit rate is below that of its first primitive, called by the same robots, or below a fixed rate, is judged worse and leaves the libraries.

```python
from murmind.dataset import Later
from murmind.skilllearn import Periodic, SkillTransfer, SkillValue, ValueAtLeast

value = SkillValue(libs, min_calls=5, decay=0.9)          # reference=0.3 for a fixed rate
later = Later(window=60.0)
# every window of the run
later.add(new_deliveries, horizon=world.time)
value.update(log.rows, later)                             # decisions wait until their outcome is known
value.forget(alive=alive)
# transfer by value: send the best-rated skill, accept only skills that reach their reference
tr = SkillTransfer(libs, triggers=[Periodic(every=30, pick="value")], accept=ValueAtLeast())
```

Decisions of a slot's earlier occupant are not counted for the newborn that took it over. `ValueForget()` among the operators forgets at births instead. Each line of `generations.jsonl` counts the removals under `operators.value_forget`.

## Fast mode

The run is not paced to wall time. A model answer lands after a declared latency (`--latency fixed:2`, `tokens:0.3,0.02` for 0.3 s plus 0.02 s per output token, or `recorded:<decision log>[,scale]` to draw from measured latencies), and the simulation waits for the answer before it passes that time. The results depend on the seed and the model's answers (temperature 0), not on the servers' speed; every record carries the latency model (`timing`). `--latency paced` with `--urls` runs paced to wall time instead.

## Model input

The system message is the same for every robot and decision: the task, the answer format and the base skills. The user message starts with the robot's own learned skills (base skills first, then its own, in registration order), so robots with the same library share it, and ends with the observation. A server with prefix caching (vLLM) reuses the shared part; the speed records give its hit rate. murmind's own JSON prompt (`inference.default_prompt`, `models.JsonFormatter`) has the same order: system, playbooks, the offered skills, then the event and the observation (`stable_first=False` keeps the skills inside the observation). The wall latency of an answer grows with its output tokens: answers are JSON constrained by a schema (vLLM guided decoding), Qwen3's thinking is off unless `--thinking`, and `--max-tokens` caps the answer. `foragers.py` holds the prompt, the formatter, the controller and a mock model that reads the same text and calls the longest offered learned skill that starts with the skill it would call anyway.

## Usage

```
python examples/skill_evolution/skill_evolution.py --generations 20 --n 50 --seconds 60 --half-size 12 --seeds 300 --device cpu --out runs/evo_mock
python -m murmind.serve --model Qwen/Qwen3-8B --gpus 0,1,2,3 --urls-file urls.txt
python examples/skill_evolution/skill_evolution.py --urls $(cat urls.txt) --model Qwen/Qwen3-8B --latency fixed:2 \
    --distribution clustered --generations 300 --seconds 300 --out runs/evo_clustered
```

The same experiment as a scenario file, with the same results: `examples/scenarios/skill_evolution.yaml`.

```
murmind run examples/scenarios/skill_evolution.yaml --set vars.n=50 vars.half=12.0 vars.seeds=300 duration=60 world.device=cpu --out runs/evo_mock
murmind sweep examples/scenarios/skill_evolution.yaml --grid vars.distribution=random,power_law,clustered --seeds 3 --out evo.jsonl
```

Several populations run side by side, one process each, against the same servers: `--distribution random power_law clustered --replicates 3` runs nine, in `<out>/<distribution>_seed<k>/`.

## Speed

A population's simulation advances by at most the declared latency per round trip to the servers, so with servers that answer in about the declared latency one generation takes about `--seconds` of wall time, and with servers twice as fast, half of it. The requests in flight are about the decision rate times the declared latency (about 2.5 decisions per robot and minute with the mock model, so about 9 for 100 robots and 2 s). Populations side by side add their requests and fill the servers.

With a declared latency d (simulated seconds) and a wall latency L per answer, a shared clock runs at most d / L times real time: the clock stops at an answer that is due and not back. In between, the simulation steps as fast as the device allows; nothing waits while no answer is due. Speed records (`murmind.speed`, under `speed` in every `continuous.py` window, `summary.json`, stage round and stage record) give requests_per_s, seconds_per_call, latency_p50 / p90, prompt and output tokens per call, the prefix cache hit rate (from the servers' `/metrics`, or the cached tokens the answers report), the stall (`wait_s`, `model_wait_share`), three bounds of the speed (`stepping_bound`, `latency_bound` = d / L, `throughput_bound` = server_rps x servers x T_call / robots with `--server-rps`) and `limit`, the bound that held. `robots_per_server_realtime` is server_rps x T_call: the robots one server keeps at real-time speed.

A stage with `worlds: K` runs its members in K worlds side by side, each with its own clock, against the same servers (runner stages, e.g. `continuous.py:stage_round`). A world steps at full speed until one of its robots waits for a due answer; the requests of all worlds fill the servers together. Splitting the same robots into more worlds also multiplies the stepping, so worlds pay off when stepping is cheap next to the model's latency.

`murmind stages timeline <out>` writes `timeline.csv` and `timeline.json`: every window of every round of a staged run on one wall clock (seconds since the run started) and one simulated clock counted on across rounds, with speed, robots, model calls, requests per second, latency, the bound that held, and every join (stage, robot, simulated and wall time).

A stage's `rounds` sets how many rounds it trains: a number, `{per_robots: 0.1, min: 4, max: 40}` (round(0.1 × robots), clamped) or `{log2: 3, min: 4}` (4, then 3 more per doubling of the robots over the first group stage). A top-level `defaults: {group: {rounds: ...}}` sets it for every group stage; a stage's own `rounds` wins. The stage record has `rounds_set` and `rounds_rule`.

Round mechanisms, each optional and off by default: `schedules: {p_summarize: {start: 0.3, factor: 0.85, min: 0.02}, p_edit: {start: 0.2, end: 0.0}, p_chain: [0.3, 0.2]}` gives numeric options per-round values (exponential, linear over the stage's rounds, or a list), passed to the runner as options or `--name` flags and recorded as `schedule` in each round row. `keep_best: {metric: score | call_interval_s | both, tol}` undoes a round that is worse than the best round so far by more than tol: the next round starts from the libraries of the last kept round (`keep_best` in the rows and the stage record). `value_carry: 0.7` carries the skill values (`continuous.py --value shared`) from the end of a round, times 0.7, into the next round. `converge: {k: 3, cv: 0.1}` reports whether calls per minute and score varied by less than cv (std / mean) over the last k rounds; `end: true` ends the stage when they do. `staged_speed_flagship.yaml` holds the speed demo's settings: rounds that grow with the group, exploration decaying by 0.85 per round, keep_best and value carry-over.

A stage's `gate` (optional, off by default) holds floors that must all hold in the same round before the stage ends: `score_floor` (score.mean), `target_call_interval_s` (simulated seconds per model call) and `speed_floor` (simulated over wall seconds), each a number, `first_round`, `previous_stage` (the previous stage's final round) or an earlier stage's name, with `score_tol`, `call_interval_tol`, `speed_tol` (a fraction below the reference). `min_rounds` rounds come before the first check; `max_rounds`, `max_wall_s`, `max_sim_s` are caps, and a cap reached first ends the stage with `gate.status: gate_not_reached`; with `on_gate_fail: stop` (the default) the later stages do not start. The record lists each floor with its reference, threshold, value and whether it held per round, and `ended_by: gate | cap`. `target_call_interval_s` and `score_floor` also work as stage keys. `continuous.py --target-call-interval` ends a single run at the first window that reaches it.

A stage's `loop_time_schedule: {steps: [30, 60, 120, 300], key: score.mean, tol: 0.0}` starts loops short and lets them run one step longer after each round whose score did not drop (by more than tol); each round row records its `loop_time_cap`. The cap only shortens how long a loop runs; new loops keep their own max_time, so the same loops run longer once the cap rises.

## Outputs

- `generations.jsonl`, one line per generation: the task metric (`delivered`, `delivered_per_min`, ...), model decisions, wakes by event, invalid answers, the robots' scores, library sizes, how many libraries hold each learned skill (`library.frequency`), skills that spread, shrank, appeared or died out, operator counts, the parent of every slot, wall time and the latency model.
- `skills.jsonl`, every learned skill each time it entered the pool (a skill that died out and was found again appears again): kind, definition, what it was built from (the steps of a composite, the base of a preset), generation, operator and the robot whose lineage proposed it. With `generations.jsonl` this is the skill tree. With `--transfer`, it also has a line for each accepted transfer.
- `summary.json`: the curve over generations, decisions, the final libraries and the server statistics; `run.json`: the settings. `--keep-logs` also writes each generation's decision log.

## Staged training

`staged.yaml` trains the foragers in stages (`murmind stages examples/skill_evolution/staged.yaml --out runs/staged`). First a pool of robots, each alone: they share the arena but see no neighbors, send no messages and pass no skills, their prompt says nothing of other robots, and their libraries may hold core and environment content only. Then groups that grow: the members of the previous group stay, and newcomers sampled from the pool by diversity join one at a time, each with its own library. In the groups, edits may add or remove environment and social content only, so the core blocks a robot brought and the conditions they carry stay. Each stage ends when its conditions hold (a plateau of deliveries, no bad skills) and writes `generations.jsonl`, `skills.jsonl` and `stage.json` to `<out>/<k>_<stage>/`.

`staged_primitives.yaml` stages the continuing world of `continuous.py` instead (motion primitives, regrowing piles, a constant population). Its rounds are run by `continuous.py:stage_round` (a stage file's `runner`): each round is one `continuous.py` run that starts the robots with their own libraries (`--stage`), spawns the newcomers one at a time near the nest and returns every robot's library at the end. The individual stage runs with `--alone` (no other robots or messages in the prompt, no message sent); the group stages add `--social`, transfer by value, `--create-needs environment social` (Summarize and Chain only make skills that use environment or social content) and `--p-edit` (the Edit operator under the stage's phase). `--set 'runner.urls=[...]'` points it at model servers.

## Skill length and the cost of model calls

Skills are made long so that the model is called less: a robot that runs one long skill instead of asking for every primitive makes fewer model calls, waits less, and the simulation runs longer and faster for the same model capacity. Every knob below keeps today's behaviour at its default, and each can be swept (`murmind sweep --grid-file`, `murmind stages --grid-file`).

| Knob | Where | Default | What it bounds |
|---|---|---|---|
| `max_blocks`, `max_alts`, `max_conds`, `max_repeat`, `max_depth` | `skillkit.set_limits(...)` (global), `libraries.limits` (scenario), a stage (`max_blocks: 10`), `continuous.py --max-blocks ...` | 16, 4, 3, 16, 8 | blocks of a gene, alternatives of a block (its own skill included), conditions per list, repeat count, levels of composites within composites |
| `min_length`, `max_length`, `length` | `libraries.limits`, a stage, `continuous.py --min-length --max-length --length` | none, none, `blocks` | length of every new composite, counted as top-level blocks or as primitives (every level expanded, repeats included) |
| `min_steps`, `max_steps` | `Summarize`, `continuous.py --min-steps --max-steps` | 2, 3 | length of the call sequences the summarizer mines |
| `max_length`, `length` | `Chain`, `continuous.py --chain-max-length` | none, `primitives` | what the two chained skills may add up to |
| `compress_on_full` | `Edit`, `Revise` | off | an insertion into a full gene moves a repeated (or shared) run of blocks into a sub-gene instead of being refused; nothing is removed |
| `measure`, `call_cost` | `SkillValue` | `rate`, 0 | a skill is judged by hits per call or per simulated second (`per_time`), minus a deliberation cost per call |
| `call_cost`, `lexicographic` | `Tournament` selection, `tournament` and `fitness` parent rules, a stage's `selection`, `continuous.py --call-cost --lexicographic` | 0, none | a cost per model call subtracted from a parent's score; or: among parents within this share of the best score, the one with the fewest calls |
| `every` | `Revise` | 0 | records between two model revisions of one robot's skills (each revision is a model call, counted as `model_calls`) |
| `loop` (`repeat`, `until`, `max_time`), block `repeat: inf`, `max_time` | `skillkit.composite(..., loop=...)`, a composite definition's `"loop"`, a block's fields | none | a skill whose blocks run as one cycle again and again until a condition holds or its time cap is up (then the model is woken) |
| `max_loop_time` | `skillkit.set_limits(...)` (global), `libraries.limits`, a stage (`max_loop_time: 120`), `continuous.py --max-loop-time` | 300 | simulated seconds a loop runs at most: the cap of a loop without `max_time` and the ceiling of every `max_time` |
| `p_loop`, `loop_until`, `loop_time` | `Summarize`, `continuous.py --p-loop --loop-until --loop-time` | 0, none, `max_loop_time` | Summarize turns a segment a robot ran at least twice back to back into a looped skill (off by default) |
| `loops`, `loop_time` | `Edit`, `continuous.py --edit-loops` | 0, `max_loop_time` | weight of the loop edits `wrap_loop`, `unwrap_loop`, `set_max_time` and loop until conditions; `Revise(loops=True)` offers them to the model |
| `measure` `per_second` | `SkillValue`, `continuous.py --value-per time` (with `--value shared`) | `rate` (`--value-per call`) | a skill is judged by its own deliveries per simulated second from each call to the robot's next decision |
| loop `handle` | a composite definition's `"loop": {"handle": [{"on", "skill", "args"}]}`, edits `add_handler`, `remove_handler` | none | when the condition `on` holds (or a block fails, `on: "fail"`) the skill runs and the loop goes on |
| `p_handle`, `max_handlers`, `min_ends` | `Handle` (`murmind.skilllearn.handlers`), `continuous.py --p-handle --max-handlers --handle-min-ends` | 0, 2, 2 | the loop end a lineage saw most often becomes a handler, running the skill the model chose most often right after it |
| `prefer_handle` | `Edit`, `continuous.py --handle-ratio` | 0 | odds of a handler over a new until condition on a loop |
| `loop_ends` | `LoopEnds`, `continuous.py --loop-ends` | off | loop ends by cause in every record |

A long skill is long in simulated time per model call (`call_interval_s`, T_call), not in blocks. The shape that gets there with few blocks is a loop: one cycle (search_step, grab, carry_step, release) run again and again until an abort condition holds, with a time cap as the safety net. A loop's conditions follow the phase like other conditions (a group stage adds only environment and social ones, the individual stage no social ones), and the blocks of a wrapped skill stay as they are. `continuous.py` writes per window `loop_call_share` (decisions whose skill runs a loop), `loop_cycles` (cycles per loop started), `loops_started` and `seconds_per_call` (T_call of each skill), and in `summary.json` `skill_time` and `loops` for the whole run; stage rows and `stages.json` carry `loop_call_share` and `loop_cycles`. `loops_vs_chain.yaml` compares chain only against loops allowed on T_call and score.

A loop learned alone meets new situations in a group: crowding, a robot in the way, a seed another robot took. Each one ends the loop (an until condition, or a block that fails) and wakes the model. A handler keeps the loop going instead: on the condition, or on a failed block, it runs a skill (`spread` when crowded, `toward_carrier` when a carrier is in sight) and the loop resumes the interrupted block (a failure: starts its cycle over). A handler that ended done marks the occurrence handled, so untils on the same condition wait until it clears; one that failed lets the loop end as before. `Handle` mines handlers from the records: per robot lineage, which conditions and failures ended its loops most often, and which skill the model chose right after; under the phase rules a group stage adds only environment and social handlers and the core blocks stay. With `--loop-ends` (or `--p-handle`, `--handle-ratio`) every window record carries `loop_ends`: `abort`, `time_cap`, `handled`, `done` and `cut` (a new decision or the robot's end), the top `causes`, `abort_per_robot_min`, and `handlers` added and kept; stage rows sum them per round.

A stage's bounds may not fall below an earlier stage's: the individual phase uses a lower `max_blocks` (10 in `staged.yaml`) so that long skills enter the group with room for social blocks (16).

Every run reports the trade-off together: the task score next to `calls_per_min` (model calls per robot per simulated minute), `call_interval_s` (simulated seconds per call), `realtime_factor` (simulated per wall-clock second), `bad_share` and `effective_genotypes` (in a generations run's result and `summary.json`, in `continuous.py`'s `summary.json` "tradeoff", and per stage in `stage.json` and `stages.json`). `tradeoff_sweep.yaml` (max length x call cost over `skill_evolution.yaml`) and `staged_sweep.yaml` (the individual cap x the lexicographic tolerance) are example sweeps. Read them as a score-versus-calls curve: plot the score against `calls_per_min` for every grid point; the points no other point beats on both (a higher score with fewer calls) are the useful settings, and among them the choice is how much score a call saved is worth.
