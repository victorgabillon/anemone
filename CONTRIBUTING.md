# Contributing to Anemone

Start with the actual caller and nearest regression. Search mechanics belong here;
games belong to Atomheart, mathematical contracts to Valanga, and learning policy
to the consuming application. Python and native Rust remain independently usable.

For every feature or behavior change, update [the owner inventory](specs/capabilities.json)
and the relevant [shared contract](specs/parity.md). Each capability records both
implementations, limits, evidence and a responsible follow-up. A Python-only
experiment is allowed when explicitly recorded; passing a native core test does
not establish an installed Chipiron capability.

Run `python scripts/check_capabilities.py` in Python 3.14. The guard discovers enum
choices, literal contracts, protocol methods, factories, selected public exports,
native search/evaluation/RNG methods and PyO3 methods directly from all relevant source modules. Additions and removals require a
support decision. Do not regenerate the inventory merely to clear the check: review
the discovered change, map it to its owning capability, and add a behavioral case.
Guarded function signatures are fingerprinted, including parameters, defaults,
annotations, generics and decorators: changing an existing method also requires a
support decision before its fingerprint is updated. Unexported implementations
and mathematical behavior still require tests and review. Discovery is not a
semantic oracle.

Use the existing pinned Python/Tox and Rust lanes. The Native Rust lane runs on
changes to either implementation, executes both full paired comparators, checks
actual cold continuation, and demonstrates rejected decision/input/certainty/next
choice divergences with equal final scores. Run the exact local commands in
[controlled search](specs/controlled-search-v1.md) using compatible existing tools.
Ordinary Python evidence includes shared specification/fixture hashes alongside
source inputs and rejects inputs changed during execution. No performance campaign
is part of routine parity qualification.

Record whether a comparison used candidate sibling sources, release-pinned Python
dependencies, or installed consumer artifacts; preserve import locations, source
pins and native binary hashes. The native lane uses candidate Anemone, published
Python dependencies from `requirements/validation-py314.txt`, and the separately
pinned native dependency checkouts. Chipiron owns its optional neural/bridge lane
and actual installed distribution evidence. Coordinate interface changes with its
consumed source pin without making native components mandatory for Python users.

Keep production RNG algorithms, first-discovery frames, evaluator inputs, scores,
proofs and sampling unchanged. Equal seeds do not establish equal trajectories.
Use typed decision tapes for controlled comparisons, exact identities/order and
the named numerical profile. If a disagreement could change scientific meaning,
retain the first divergent input/decision and obtain an owner decision; never
change scientific semantics merely to make parity pass. Same-backend checkpoint
continuation is supported; cross-backend checkpoint migration is not.
