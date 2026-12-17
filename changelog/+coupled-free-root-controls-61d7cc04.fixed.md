Fix `SolverCoupled` steps that raised `TypeError` on every device when an
entry's split articulation gets a synthesized FREE root joint and a custom
joint, joint-coordinate, joint-DOF, or articulation control attribute has
array-valued rows.
