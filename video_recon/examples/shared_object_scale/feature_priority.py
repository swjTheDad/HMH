"""Copy to ${HMH_TASK_DIR}/extensions; only add evidence-supported local constraints.

Most tasks can use ScaleCorrection unchanged, specifying points/extents/axes in
the request. This example gives an explicitly selected feature extra weight;
it does not name an object, assume a world axis, or supply visual answers.
"""
import numpy as np
from obj_retarget.shared_object_scale import ScaleCorrection
from obj_retarget.shared_object_scale.fitting import feature_residual


class FeaturePriority(ScaleCorrection):
    def residual(self, state, context):
        values = list(super().residual(state, context))
        for row, frame in zip(context.rows, state['frames']):
            for feature in row.get('extra_features', []):
                values.extend(feature_residual(feature, state['scale'], frame['pose_shared'],
                                               row['K'], row['C'], context.groups))
        return np.asarray(values)
