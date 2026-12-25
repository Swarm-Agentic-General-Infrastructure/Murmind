"""Skill summarization: new skills from experience, checked, evaluated, kept and offered by scene (design 11.10).

Different environments give rise to different skills. The simulator provides the mechanism of
the loop; what summarizes (a model, a clustering, a person), with which prompt and when, is the
user's choice, and the summarizers here are defaults and examples.

    evidence     decision logs and evolved trait snapshots -> Evidence (usage, success, durations,
                 local metric deltas, local situations, agent histories, scene descriptor)
    summarizers  summarize(evidence) -> [SkillProposal]: PresetMiner, SequenceMiner, LLMSummarizer
                 (also mode="playbooks")
    proposals    SkillProposal (preset | composite | learned | playbook), validate()
    evaluation   ab_test / evaluate: baseline skill set vs with the proposal, several seeds, mean +- CI,
                 admission rule (BetterThanBaseline, UsedAtLeast; replaceable)
    library      SkillLibrary: versions, provenance, scenes, evaluations, usage, retirement, save / load
    retrieval    SceneRetriever: the skills and playbooks offered to a model agent for its scene (Cognition(offer=...))
    libraries    SkillLibraries: one library per agent, inherited at births and varied by operators (Summarize,
                 Chain, Forget), selected through the agents that carry them; records per generation and a skill tree
    transfer     SkillTransfer: skills sent between neighbors over the local channel; triggers (ModelShares,
                 Periodic) and acceptance rules (LeastRecentlyUsed, HigherScore, Probability)
    diversity    diversity(libs): genotypes, block distance, use entropy and division of labour of the libraries
                 (by content fingerprints); a "diversity" entry in every SkillLibraries.record() line
    edits        genetic operators on the blocks of genes (murmind.genes): Edit (insert, delete, conditions,
                 repeats, alternatives), Mutate (alleles), Crossover (at a homologous block), Extract (a shared
                 part becomes its own gene), Revise (a model edits a gene that does worse than its reference)
    maintain     keeping libraries diverse (all off by default): SelfAdapt (inherited mutation scales),
                 SharedFitness (species, fitness sharing), libs.protect (new skills kept a while), Rare (accept
                 rare skills), Archive and FromArchive (MAP-Elites)
    phases       categories of skills and conditions (core, environment, social) and PhaseRules: what a training
                 phase forbids in the libraries and what its edits may add or remove (start_phase)
    value        SkillValue: calls and hits of learned skills per origin, shared by inherited and transferred
                 copies; forgetting below a reference (ValueForget), transfer by value (ValueAtLeast)
    adapters     LibraryAdapters: model adapters (e.g. LoRA) bound to library versions (fingerprints or labels);
                 each agent's requests go to the adapter bound to its own library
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

Skills inherited from parent to offspring (SkillLibraries): each agent has its own library (the
names `offer` returns besides the base skills); offspring copy the parent's library, operators vary
it, and selection on the agents (their own deliveries, energy) selects the libraries.

    libs = SkillLibraries(n, base=BASE, log_path="generations.jsonl", tree_path="skills.jsonl")
    cog = Cognition(world, controllers, offer=libs.offer, log=DecisionLog(None))
    for g in range(generations):
        ... run an episode ...
        libs.observe(cog.log.rows)
        libs.record(metric=result)
        libs.next_generation(own_deliveries)

Skills that spread between agents (SkillTransfer): an agent sends one of its own learned skills to
its neighbors over the local channel (murmind.comm: range, delay, loss); the message carries the
skill's name, kind and definition. Who sends is the user's choice: the model (a share_skill tool,
ModelShares) and/or a rule (Periodic: every k seconds the most used skill). A receiver's acceptance
rule (LeastRecentlyUsed, HigherScore, Probability, or any callable) decides; an accepted skill joins
its library and is offered from its next wake on. Skills then travel only through neighbors, and
separated groups can develop different skill repertoires. Every transfer is recorded in the
libraries' log and skill tree, apart from inheritance.

    tr = SkillTransfer(libs, triggers=[ModelShares(), Periodic(every=30)], accept=LeastRecentlyUsed())
    cog = Cognition(world, controllers, channel=LocalChannel(n), offer=libs.offer, transfer=tr)
"""

from murmind.skilllearn.adapters import LibraryAdapters, fingerprint
from murmind.skilllearn.diversity import Fingerprints, content_fingerprint, diversity, division_of_labour
from murmind.skilllearn.edits import (Crossover, Edit, EditError, Extract, Mutate, Revise, apply_edit, crossover,
                                     definition, homology)
from murmind.skilllearn.evaluation import (ABResult, Arm, BetterThanBaseline, UsedAtLeast, ab_test, evaluate, from_task,
                                           hidden, registered, run_arm)
from murmind.skilllearn.handlers import Handle, LoopEnds
from murmind.skilllearn.evidence import (Evidence, GenomeSet, Step, Trace, Usage, collect, default_situation,
                                         default_success, from_genomes, from_log, from_population, from_rows)
from murmind.skilllearn.libraries import (Chain, Forget, SkillLibraries, Summarize, Tournament, Truncation, leaf_skills,
                                          preset_namer, short_namer)
from murmind.skilllearn.library import Entry, SkillLibrary, default_retirement
from murmind.skilllearn.maintain import Archive, FromArchive, Rare, SelfAdapt, SharedFitness, species
from murmind.skilllearn.proposals import (KINDS, LOCALITY_PATTERNS, Check, PlaybookRules, SkillProposal, locality_flags,
                                          provenance, text_similarity, validate)
from murmind.skilllearn.retrieval import SceneRetriever, default_score, scene_similarity
from murmind.skilllearn.skillmd import read_entry, read_skill_md
from murmind.skilllearn.summarizers import (PLAYBOOK_TEMPLATE, PROPOSAL_SCHEMA, TEMPLATE, LLMSummarizer, PresetMiner,
                                            SequenceMiner, chain, parse_proposals, playbook_schema)
from murmind.skilllearn.transfer import (HigherScore, LeastRecentlyUsed, ModelShares, Periodic, Probability,
                                         SkillTransfer)
from murmind.skilllearn.value import SkillValue, ValueAtLeast, ValueForget, first_skill

__all__ = ["Handle", "LoopEnds", "Archive", "FromArchive", "Rare", "SelfAdapt", "SharedFitness", "species", "Crossover", "Edit", "EditError", "Extract", "Mutate", "Revise", "apply_edit", "crossover", "definition",
           "homology", "ABResult", "Arm", "BetterThanBaseline", "Chain", "Check", "Fingerprints", "content_fingerprint", "diversity",
           "division_of_labour", "Entry", "Evidence", "Forget", "GenomeSet",
           "HigherScore", "KINDS", "LeastRecentlyUsed", "LibraryAdapters", "ModelShares", "Periodic", "Probability", "SkillTransfer", "SkillValue", "ValueAtLeast", "ValueForget",
           "LLMSummarizer", "LOCALITY_PATTERNS", "PLAYBOOK_TEMPLATE", "PROPOSAL_SCHEMA", "PlaybookRules", "PresetMiner",
           "SceneRetriever", "SequenceMiner", "SkillLibraries", "SkillLibrary", "SkillProposal", "Step", "Summarize", "TEMPLATE",
           "Tournament", "Trace", "Truncation", "Usage", "UsedAtLeast", "ab_test", "chain", "collect", "default_retirement", "default_score",
           "default_situation", "default_success", "evaluate", "fingerprint", "first_skill", "from_genomes", "from_log", "from_population", "from_rows",
           "from_task", "hidden", "leaf_skills", "locality_flags", "parse_proposals", "playbook_schema", "preset_namer", "provenance",
           "read_entry", "read_skill_md", "registered", "run_arm", "scene_similarity", "short_namer", "text_similarity",
           "validate"]
