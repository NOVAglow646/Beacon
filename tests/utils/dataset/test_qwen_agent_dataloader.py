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

import json

from custom_examples.dataset_examples.all_dataloader import load_samples


def test_load_samples_combines_multiple_id_files_without_duplicates(tmp_path):
    data_path = tmp_path / "data.json"
    data_path.write_text(
        json.dumps(
            [
                {"question": "q0", "answer": "a0"},
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": "a2"},
            ]
        ),
        encoding="utf-8",
    )
    primary_ids = tmp_path / "primary_ids.txt"
    primary_ids.write_text("Test_0\nTest_1\n", encoding="utf-8")
    additional_ids = tmp_path / "additional_ids.txt"
    additional_ids.write_text("Test_1\nTest_2\n", encoding="utf-8")

    samples = load_samples(
        str(data_path),
        dataset_name="Test",
        spec_ids=[str(primary_ids), str(additional_ids)],
    )

    assert [sample["id"] for sample in samples] == ["Test_0", "Test_1", "Test_2"]
