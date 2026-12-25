# Concepts and ownership

Anemone owns game-independent search, backup and checkpoint execution.

Keep structure, direct evaluator predictions, backed-up search values and
achieved terminal returns separate. Allocation chooses initial actions;
continuation chooses subsequent moves. Domain codecs own legal replay. Native
checkpoint recovery preserves ordering and each RNG stream; a version number
alone is not proof of scientific compatibility.
