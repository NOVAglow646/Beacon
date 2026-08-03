import base64

import pandas as pd

from custom_examples.dataset_examples.all_dataloader import load_samples
from verl.utils.dataset.qwen_agent_dataset import _resolve_spec_ids


def test_vlmeval_tsv_mcq_and_image_alias(tmp_path):
    image = base64.b64encode(b"not-a-real-image-but-long-enough" * 8).decode("ascii")
    path = tmp_path / "HRBench8K.tsv"
    pd.DataFrame(
        [
            {"index": 0, "image": image, "question": "First?", "A": "yes", "B": "no", "answer": "A"},
            {"index": 1, "image": "0", "question": "Second?", "A": "left", "B": "right", "answer": "B"},
        ]
    ).to_csv(path, sep="\t", index=False)

    samples = load_samples(str(path), dataset_name="HRBench8K")

    assert samples[0]["id"] == "HRBench8K_0"
    assert samples[1]["image"] == image
    assert "A. left" in samples[1]["question"]
    assert samples[1]["answer"] == "B"

    ids_path = tmp_path / "HRBench8K.txt"
    ids_path.write_text("1\n", encoding="utf-8")
    selected = load_samples(str(path), dataset_name="HRBench8K", spec_ids=str(ids_path))
    assert [sample["id"] for sample in selected] == ["HRBench8K_1"]


def test_vlmeval_supp_uses_id_file_when_present(tmp_path):
    ids_path = tmp_path / "HRBench8K.txt"
    ids_path.write_text("1\n", encoding="utf-8")
    config = {
        "qwen_agent_supp_spec_ids_dir": str(tmp_path),
        "qwen_agent_spec_ids_template": "/generic/{dataset_name}.txt",
    }

    assert _resolve_spec_ids(config, "HRBench8K") == str(ids_path)


def test_vlmeval_supp_without_id_file_loads_full_dataset(tmp_path):
    config = {
        "qwen_agent_supp_spec_ids_dir": str(tmp_path),
        "qwen_agent_supp_spec_ids_required": True,
        "qwen_agent_spec_ids_template": "/generic/{dataset_name}.txt",
    }

    assert _resolve_spec_ids(config, "HRBench8K") is None


def test_disabled_vlmeval_supp_ids_do_not_fall_back_to_generic_template(tmp_path):
    config = {
        "qwen_agent_supp_spec_ids_enabled": False,
        "qwen_agent_spec_ids_template": "/generic/{dataset_name}.txt",
    }

    assert _resolve_spec_ids(config, "HRBench8K") is None
