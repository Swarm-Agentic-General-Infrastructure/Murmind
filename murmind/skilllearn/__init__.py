"""Skill summarization: new skills from experience, checked, evaluated, kept and offered by scene (design 11.10).

Different environments give rise to different skills. The simulator provides the mechanism of
the loop; what summarizes (a model, a clustering, a person), with which prompt and when, is the
user's choice, and the summarizers here are defaults and examples.

    evidence     decision logs and evolved trait snapshots -> Evidence (usage, success, durations,
                 local metric deltas, local situations, agent histories, scene descriptor)
    summarizers  summarize(evidence) -> [SkillProposal]: PresetMiner, SequenceMiner, LLMSummarizer
                 (also mode="playbooks")
    proposals    SkillProposal (preset | composite | playbook; learned and code declared), validate()
    evaluation   ab_test / evaluate: baseline skill set vs with the proposal, several seeds, mean +- CI,
                 admission rule (BetterThanBaseline, replaceable)
    library      SkillLibrary: versions, provenance, scenes, evaluations, usage, retirement, save / load
    retrieval    SceneRetriever: the skills and playbooks offered to a model agent for its scene (Cognition(offer=...))
    skillmd      Agent Skills folders (SKILL.md): SkillLibrary.export_skills / import_skills

    ev = collect("run1.jsonl", "run2.jsonl")                       # or from_genomes("evolved.npz", scene={...})
    lib = SkillLibrary()
    for p in SequenceMiner()(ev) + PresetMiner()(ev):
        lib.add(p)                                                  # validated; invalid ones kept as rejected
    for r in evaluate([e.proposal for e in lib.with_status("candidate")], make_episode, scenes, seeds=[1, 2, 3],
                      metric="at_goal"):
        lib.add_eval(r)
    for e in lib.with_status("candidate"):
        lib.admit(e.name)                                           # registered: controllers can call it
    cog = Cognition(world, controllers, ..., offer=SceneRetriever(lib, scene={"period_s": 60}, k=2))
    lib.save("skills.jsonl")                                        # skillkit.load_library reads it too

Playbooks are guidance for model controllers on when and how to use the skills and messaging (the
body of an Agent Skills SKILL.md), with no new motion primitive:

    pb = LLMSummarizer(backend, mode="playbooks", outcomes={"delivered_per_min": 3.1})(ev)
    for p in pb:
        lib.add(p)                                                  # names, limits, uses, locality heuristic, duplicates
    evaluate(pb, make_episode, scenes, seeds, metric)               # baseline arm: no playbook; other arm: offered
    cog = Cognition(..., cfg=CognitionConfig(playbooks="progressive"), offer=SceneRetriever(lib, scene, k_playbooks=1))
    lib.export_skills("skills/")                                    # one SKILL.md folder per playbook

Skills that spread between agents (design, not implemented): give each agent its own library
(a per-agent set of admitted names that `offer` returns), and let an agent that used a skill
successfully send its definition in a local message (murmind.comm); a receiver validates it and
adds it to its own set, possibly after its own trial. Skills then travel only through
neighbors, and separated groups can develop different skill repertoires.
"""

from murmind.skilllearn.evaluation import (ABResult, Arm, BetterThanBaseline, ab_test, evaluate, from_task, hidden,
                                           registered, run_arm)
from murmind.skilllearn.evidence import (Evidence, GenomeSet, Step, Trace, Usage, collect, default_situation,
                                         default_success, from_genomes, from_log, from_population)
from murmind.skilllearn.library import Entry, SkillLibrary, default_retirement
from murmind.skilllearn.proposals import (KINDS, LOCALITY_PATTERNS, Check, PlaybookRules, SkillProposal, locality_flags,
                                          provenance, text_similarity, validate)
from murmind.skilllearn.retrieval import SceneRetriever, default_score, scene_similarity
from murmind.skilllearn.skillmd import read_entry, read_skill_md
from murmind.skilllearn.summarizers import (PLAYBOOK_TEMPLATE, PROPOSAL_SCHEMA, TEMPLATE, LLMSummarizer, PresetMiner,
                                            SequenceMiner, chain, parse_proposals, playbook_schema)

__all__ = ["ABResult", "Arm", "BetterThanBaseline", "Check", "Entry", "Evidence", "GenomeSet", "KINDS", "LLMSummarizer",
           "LOCALITY_PATTERNS", "PLAYBOOK_TEMPLATE", "PROPOSAL_SCHEMA", "PlaybookRules", "PresetMiner", "SceneRetriever",
           "SequenceMiner", "SkillLibrary", "SkillProposal", "Step", "TEMPLATE", "Trace", "Usage", "ab_test", "chain",
           "collect", "default_retirement", "default_score", "default_situation", "default_success", "evaluate",
           "from_genomes", "from_log", "from_population", "from_task", "hidden", "locality_flags", "parse_proposals",
           "playbook_schema", "provenance", "read_entry", "read_skill_md", "registered", "run_arm", "scene_similarity",
           "text_similarity", "validate"]
