# Skills learned from experience

Different environments give rise to different skills. `murmind.skilllearn` turns experience from runs and training into new skills, checks them, tests them, keeps them in a library and offers each agent the ones that fit its scene. The simulator provides the loop; how to summarize (a clustering, a model, which prompt, when) is your choice.

```python
from murmind.skilllearn import (PresetMiner, SequenceMiner, LLMSummarizer, SkillLibrary, SceneRetriever,
                                evaluate, from_genomes, from_log)

ev = from_log("decisions.jsonl")                       # DecisionLog: calls, outcomes, local situations, scene
ev = ev.merge(from_genomes("evolved.npz", scene={"food_change_s": 60}))   # traits that survived selection
lib = SkillLibrary()
for p in SequenceMiner()(ev) + PresetMiner()(ev) + LLMSummarizer(backend)(ev):
    lib.add(p)                                          # validated: ranges, registered skills only, local inputs, no duplicates
for r in evaluate(lib_candidates, make_episode, scenes, seeds=[1, 2, 3], metric="share"):
    lib.add_eval(r)                                     # A/B: baseline skill set vs with the proposal, mean +- 95% CI
lib.admit(name)                                         # registered: models can call it
cog = Cognition(world, controllers, offer=SceneRetriever(lib, scene={"food_change_s": 60}, k=2))
lib.save("skills.jsonl")                                # versions, provenance, scenes, evaluations, usage
```

| Step | What it does |
|---|---|
| Evidence | Reads decision logs (every skill execution with arguments, duration, end status, local metric change and the local observation it came from) and saved trait sets; each source carries a scene descriptor. |
| Summarize | `summarize(evidence) -> [SkillProposal]`. Built in: `PresetMiner` (clusters parameter sets that worked into presets), `SequenceMiner` (frequent successful call sequences into composite skills; a call of a composite counts as one step, so composites grow into bigger ones), `LLMSummarizer` (prompt from the evidence, any model backend, JSON-schema answer, template replaceable). |
| Validate | Format and parameter ranges, composites reference registered skills only (composites included, without reaching themselves), locality (only declared local inputs, no fixed neighbor), no duplicate or near-duplicate. Presets and composites are implemented; learned policies and code skills are declared kinds that are not implemented yet. |
| Evaluate | A/B on your episodes or a bench task, several seeds, your metric; admission rule replaceable (default: better than baseline with confidence intervals apart, or by a margin). |
| Library | Versions, provenance (sources, summarizer, model), scene, evaluations, usage; retirement of unused or failing skills; saved in the `skillkit` library format. |
| Retrieve | Per decision, each model agent is offered the base tools plus the top-k library skills for its scene; schema, tools and validation follow that list. Off by default. |
| Playbooks | Guidance for the model on when and how to use the skills and messages, as in an Agent Skills `SKILL.md` (no new skill). Checked for name, length, the skills it uses and a locality heuristic; offered in the observation, in full (in the system part, stable order) or by name and description with a `read_skill` tool (`CognitionConfig(playbooks="progressive")`); logged per decision; exported and imported as `SKILL.md` folders. |

```python
pbs = LLMSummarizer(backend, mode="playbooks", outcomes={"know_goal": 0.61})(ev)   # JSON-schema answer
lib.add(p, playbook=PlaybookRules(strict_locality=True))                          # locality warnings become errors
evaluate(pbs, make_episode, scenes, seeds, "know_goal")                           # baseline arm: no playbook
cog = Cognition(..., cfg=CognitionConfig(playbooks="progressive"), offer=SceneRetriever(lib, scene, k_playbooks=1))
lib.export_skills("skills/"); SkillLibrary().import_skills("skills/")             # one SKILL.md folder per playbook
```

## Run

```bash
python examples/skill_learning/skill_learning.py environments --genomes dev/runs/field/sweep --seeds 1 2 3
python examples/skill_learning/skill_learning.py composite --seeds 1 2 3
python examples/skill_learning/skill_learning.py playbook --seeds 1 2 3
```

## What you get

**Environments.** Traits evolved for 6 hours where food stays put and where it moves every 60 s (`examples/evolution --env field`, food areas of 10 m) are summarized into one FORAGE preset each and named by their traits:

| Preset | From | speed | align | cohere |
|---|---|---|---|---|
| `settle_and_aggregate` | fixed food | 0.15 | 0.23 | 0.77 |
| `travel_with_the_food` | food moving every 60 s | 0.44 | 0.70 | 0.03 |

Each is evaluated in both environments: in a swarm of 2,000 agents with random ancestral traits, half switch to the preset, offspring inherit their parent's traits, and the metric is the share of the population descended from the switched half after 15 minutes (3 seeds; the baseline, where nobody switches, is about 0.5; admitted if better by at least 0.2):

| Share of the population after 15 min | Fixed food | Food moving every 60 s |
|---|---|---|
| Baseline (nobody switches) | 0.45 | 0.43 |
| `settle_and_aggregate` | **0.89** (admitted) | 0.00 |
| `travel_with_the_food` | 0.52 | **0.74** (admitted) |

Each preset takes over the ancestral swarm in its own environment and not in the other. The settling preset dies out completely where food moves.

Model agents are then offered skills by scene. With the same library, the 100 mock-model agents in the fixed-food world are offered `settle_and_aggregate` and those in the moving-food world `travel_with_the_food`, next to the base tools, and they call it.

**Composite.** 60 mock-model agents among 500 lead a flock to a goal (3 runs of 240 s). From the decision log, `SequenceMiner` finds the frequent successful sequences and a mock LLM, given the evidence as a prompt, proposes one more:

| Proposal | By | at_goal (base / with) | Decisions per agent-minute (base / with) | Admitted |
|---|---|---|---|---|
| `navigate_to_then_flock` | SequenceMiner (177 occurrences, all successful) | 0.15 / 0.12 | 4.18 ± 0.73 / 3.09 ± 0.08 | yes |
| `flock_then_navigate_to` | SequenceMiner (155 occurrences) | 0.15 / 0.14 | 4.18 ± 0.73 / 4.22 ± 0.55 | no |
| `go_to_then_flock` | mock LLM, from the evidence prompt | 0.15 / 0.13 | 4.18 ± 0.73 / 3.09 ± 0.18 | yes |

Admission rule of this example: fewer decisions with confidence intervals apart, and the share at the goal no more than 0.05 lower. Driving to the goal and then flocking as one skill saves about a quarter of the model's decisions.

**Playbook.** Same flock task, with the outcome that only 61% of the model agents end up knowing the goal and 0.07 messages are sent per decision. A mock LLM in playbook mode proposes two playbooks. `head_for_the_center` ("drive to (0, 0) and wait for the whole swarm") is rejected by the locality check. `relay_the_goal` (send the goal at every decision) is evaluated with the mock model, which follows it when it reads it (3 runs of 240 s):

| Offered | Model agents knowing the goal (base / with) | at_goal | Messages per agent-minute | Decisions per agent-minute | Admitted |
|---|---|---|---|---|---|
| in full | 0.61 ± 0.05 / 0.74 ± 0.09 | 0.17 / 0.26 | 0.3 / 15.9 | 4.2 / 16.7 | no (CIs touch) |
| progressive (`read_skill`) | 0.61 ± 0.05 / 0.72 ± 0.04 | 0.17 / 0.20 | 0.3 / 16.6 | 4.2 / 17.5 | yes |

More agents learn the goal, at about four times the decisions, since every message wakes its receivers. The admitted playbook is offered by scene and exported as `skills/relay-the-goal/SKILL.md`.
