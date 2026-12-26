# Uniform selector

Uniform expands successive depth levels. At each level, it excludes nodes whose
tree evaluation is exact, orders the remaining nodes by the root objective's
value priority, and asks the configured `OpeningInstructor` for their branches.
It then advances to the next depth.

The selector itself does not randomly sample nodes or branches. See
[`uniform.py`](uniform.py) for the implementation; rollout allocation is a
separate policy.
