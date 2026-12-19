"""Copy to ${HMH_TASK_DIR}/extensions/; do not add a case subclass to the repo.

Example: increase the contribution of observed image boundaries without changing
camera geometry, renderer, evidence validation or solve bounds.
"""
import numpy as np
from obj_retarget.batch_environment.fitting import PlaneCorrection


class BoundaryPriority(PlaneCorrection):
    def residual(self, state, observation):
        # Existing residual begins with sampled depth; image constraints follow it.
        residual=super().residual(state,observation)
        depth_size=sum(len(row['points']) for row in observation['rows'])
        residual[depth_size:]*=2.
        return residual
