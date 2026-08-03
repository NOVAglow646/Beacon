# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _trainer(*, train_batch_size: int = 2, adv_estimator: str = "beacon"):
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": adv_estimator,
                "filter_mode": "acc",
            },
            "data": {
                "train_batch_size": train_batch_size,
            },
        }
    )
    trainer.global_steps = 1
    trainer._beacon_group_buffer = [
        (DataProto.from_dict(non_tensors={"uid": np.asarray(["buffered"], dtype=object)}), {})
    ]
    return trainer


def _batch() -> DataProto:
    return DataProto.from_dict(
        non_tensors={
            "uid": np.asarray(["mixed"] * 2 + ["all_wrong"] * 2, dtype=object),
            "acc": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=object),
            "is_plain_text_response": np.asarray([1.0, 0.0, 1.0, 0.0], dtype=object),
        }
    )


def test_v3_1_skip_hinted_when_acc_mixed_groups_fill_buffer_and_assigns_labels_on_cpu():
    trainer = _trainer(adv_estimator="beacon")
    trainer.config.algorithm.filter_mode = "acc"

    skip, buffered_groups, original_mixed_groups, target_prompt_bsz = (
        trainer._should_skip_hinted_rollout_original_fills_buffer(_batch())
    )
    assert skip is True
    assert buffered_groups == 1
    assert original_mixed_groups == 1
    assert target_prompt_bsz == 2

    batch = _batch()
    trainer._assign_beacon_labels(batch, hinted=False)

    np.testing.assert_array_equal(
        batch.non_tensor_batch["beacon_label"],
        np.asarray(["text", "text", "code", "code"], dtype=object),
    )
    np.testing.assert_array_equal(
        batch.non_tensor_batch["beacon_case"],
        np.asarray(["w_txt_crct", "w_txt_crct", "", ""], dtype=object),
    )
