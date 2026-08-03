# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import base64
import json
import math
import re
import string
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

DatasetProcessor = Callable[[List[dict]], List[dict]]
DATASET_PROCESSOR_REGISTRY: Dict[str, DatasetProcessor] = {}
SpecIdsType = Optional[Union[List[int], List[str], str]]
HRSCENE_SUBDATASETS = [
    'complexgrid_7x7',
    'realworld_Autonomous_Driving',
    'realworld_Diagram_and_Table',
    'realworld_DocStruct4M',
    'realworld_HR-Bench',
    'realworld_HRVQA',
    'realworld_InfographicVQA',
    'realworld_MileBench',
    'realworld_NovaChart',
    'realworld_OCR_in_the_Wild',
    'realworld_VStar_Bench',
    'realworld_Video_Monitoring',
    'realworld_VisDiffBench',
]
CVBENCH_PARQUET_FILES = [
    'test_2d.parquet',
    'test_3d.parquet',
]
MMMU_SUBDATASETS = [
    'Accounting',
    'Architecture_and_Engineering',
    'Biology',
    'Chemistry',
    'Computer_Science',
    'Economics',
    'Electronics',
    'Energy_and_Power',
    'Finance',
    'Geography',
    'Math',
    'Physics',
    'Sociology',
]
MATHVISTA_IMAGES_DIR_NAME = 'images'
OLYMPIADBENCH_PARQUET_RELATIVE_PATHS = [
    'OE_MM_maths_en_COMP/OE_MM_maths_en_COMP.parquet',
    'OE_MM_physics_en_COMP/OE_MM_physics_en_COMP.parquet',
    'OE_MM_maths_zh_CEE/OE_MM_maths_zh_CEE.parquet',
    'OE_MM_physics_zh_CEE/OE_MM_physics_zh_CEE.parquet',
]
VERO_DATASET_SUBSETS = {
    'Vero_chart_ocr': [
        'chart_ocr-CoSyn_400k_chart',
        'chart_ocr-CoSyn_400k_table',
        'chart_ocr-arxivqa_formatted',
        'chart_ocr-infographic_vqa',
    ],
    'Vero_counting_grounding': [
        'counting_grounding_search-tallyqa',
        'counting_grounding_search-visual_probe',
    ],
    'Vero_knowledge_recognition': [
        'knowledge_recognition-iconqa',
        'knowledge_recognition-vcrqa',
    ],
    'Vero_spatial_action': [
        'spatial_action-robo2vlm',
        'spatial_action-spatial_ssrl',
        'spatial_action-visual_jigsaw_2d',
        'spatial_action-visual_jigsaw_3d',
    ],
    'Vero_stem': [
        'stem-ai2d_merged',
        'stem-geo170k',
        'stem-geoqa_plus',
        'stem-mmk12',
        'stem-raven',
        'stem-wemath20_pro',
        'stem-wemath20_standard',
    ],
}
VERO_DATASET_ALIASES = {dataset_name.lower(): dataset_name for dataset_name in VERO_DATASET_SUBSETS}
VERO_DATASET_ALIASES.update({
    'vero_knowledge_recognition-gqa': 'Vero_knowledge_recognition',
})
def register_dataset_processor(dataset_name: str):

    def decorator(fn: DatasetProcessor):
        DATASET_PROCESSOR_REGISTRY[dataset_name] = fn
        return fn

    return decorator


def _resolve_vero_dataset_name(dataset_name: Optional[str]) -> Optional[str]:
    if not dataset_name:
        return None
    return VERO_DATASET_ALIASES.get(str(dataset_name).strip().lower())


def _load_json(file_path: Path) -> List[dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        if not all(isinstance(item, dict) for item in data):
            raise ValueError('JSON list items must be objects (dict).')
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError('Unsupported JSON structure. Expect a dict or a list of dicts.')


def _load_jsonl(file_path: Path) -> List[dict]:
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as ex:
                raise ValueError(f'Invalid JSONL at line {line_id}: {ex}') from ex
            if not isinstance(obj, dict):
                raise ValueError(f'JSONL line {line_id} must be a JSON object.')
            records.append(obj)
    return records


def _load_parquet(file_path: Path) -> List[dict]:
    try:
        import pandas as pd
    except ImportError as ex:
        raise ImportError('Reading parquet requires pandas and pyarrow. Please install them first.') from ex

    df = pd.read_parquet(file_path)
    return df.to_dict(orient='records')


def _load_tsv(file_path: Path) -> List[dict]:
    try:
        import pandas as pd
    except ImportError as ex:
        raise ImportError('Reading TSV requires pandas. Please install it first.') from ex

    df = pd.read_csv(file_path, sep='\t')
    samples = df.to_dict(orient='records')

    # VLMEvalKit permits a short ``image`` cell to reference another row's
    # index, avoiding repeated base64 payloads. Resolve those aliases here so
    # the RL loader sees the same image content as ImageBaseDataset.
    index_to_image = {
        str(sample.get('index')): sample.get('image')
        for sample in samples
        if isinstance(sample, dict) and not _is_missing_value(sample.get('image'))
    }
    for sample in samples:
        image = sample.get('image') if isinstance(sample, dict) else None
        if not isinstance(image, str) or len(image) > 64:
            continue
        referenced = index_to_image.get(image.strip())
        if isinstance(referenced, str) and len(referenced) > 64:
            sample['image'] = referenced
    return samples


def _select_samples_by_spec_ids(samples: List[dict], spec_ids: Optional[List[int]] = None) -> List[dict]:
    if spec_ids is None:
        return samples

    selected_samples = []
    for idx in spec_ids:
        if not isinstance(idx, int):
            raise TypeError(f'All spec_ids must be int, but got {type(idx).__name__}: {idx}')
        if idx < 0 or idx >= len(samples):
            raise IndexError(f'spec_id {idx} out of range for {len(samples)} samples.')
        selected_samples.append(samples[idx])
    return selected_samples


def _load_sample_ids_from_txt(spec_file: Union[str, Path]) -> List[str]:
    spec_path = Path(spec_file)
    if not spec_path.exists():
        raise FileNotFoundError(f'Spec file not found: {spec_file}')

    with open(spec_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def _select_samples_by_sample_ids(samples: List[dict], sample_ids: List[str]) -> List[dict]:
    if sample_ids is None:
        return samples

    sample_map: Dict[str, dict] = {}
    duplicate_ids = set()
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        sample_id = sample.get('id')
        if sample_id is None:
            continue
        sample_id_str = str(sample_id).strip()
        if not sample_id_str:
            continue
        aliases = [sample_id_str]
        # Normalized ids are ``<dataset>_<row>`` while evaluation artifacts
        # often store only the VLMEvalKit row index. Accept either form.
        if '_' in sample_id_str:
            aliases.append(sample_id_str.rsplit('_', 1)[-1])
        for alias in aliases:
            if alias in sample_map and sample_map[alias] is not sample:
                duplicate_ids.add(alias)
            sample_map[alias] = sample

    if duplicate_ids:
        duplicate_preview = ', '.join(sorted(duplicate_ids)[:10])
        raise ValueError(f'Duplicate sample ids found after preprocessing: {duplicate_preview}')

    selected_samples = []
    missing_ids = []
    for sample_id in sample_ids:
        sample = sample_map.get(sample_id)
        if sample is None:
            missing_ids.append(sample_id)
            continue
        selected_samples.append(sample)

    if missing_ids:
        missing_preview = ', '.join(missing_ids[:10])
        raise KeyError(f'Found {len(missing_ids)} sample ids not present after preprocessing: {missing_preview}')

    return selected_samples


def _attach_sample_ids(samples: List[dict], sample_ids: List[str]) -> List[dict]:
    if len(samples) != len(sample_ids):
        raise ValueError('samples and sample_ids must have the same length.')

    for sample, sample_id in zip(samples, sample_ids):
        if isinstance(sample, dict):
            sample['__sample_id'] = sample_id
    return samples


def _attach_source_dir(samples: List[dict], source_dir: Path) -> List[dict]:
    for sample in samples:
        if isinstance(sample, dict):
            sample['__source_dir'] = str(source_dir)
    return samples


def _attach_global_indices(samples: List[dict], start_idx: int = 0) -> List[dict]:
    for offset, sample in enumerate(samples):
        if isinstance(sample, dict):
            sample['__dataset_global_idx'] = start_idx + offset
    return samples


def _resolve_image_path(image_path: Optional[str], source_dir: Optional[str]) -> Optional[str]:
    if not image_path or not isinstance(image_path, str):
        return image_path
    path = Path(image_path)
    if path.is_absolute() or image_path.startswith(('http://', 'https://', 'data:')):
        return image_path
    if not source_dir:
        return image_path
    resolved = (Path(source_dir) / path).resolve()
    return str(resolved)


def _encode_image_bytes_to_base64(image_bytes) -> Optional[str]:
    if isinstance(image_bytes, memoryview):
        image_bytes = image_bytes.tobytes()
    elif isinstance(image_bytes, bytearray):
        image_bytes = bytes(image_bytes)

    if not isinstance(image_bytes, bytes) or not image_bytes:
        return None
    return base64.b64encode(image_bytes).decode('ascii')


def _looks_like_base64_image_string(value: Optional[str]) -> bool:
    if not isinstance(value, str):
        return False

    normalized = value.strip()
    if not normalized:
        return False
    if normalized.startswith('data:image/'):
        return True

    if normalized.startswith(("b'", 'b"')) and len(normalized) >= 3:
        normalized = normalized[2:-1].strip()

    if len(normalized) < 128:
        return False

    return bool(re.fullmatch(r'[A-Za-z0-9+/=\s]+', normalized))


def _normalize_agentvista_image(image_raw, source_dir: Optional[str]):
    if isinstance(image_raw, str):
        return _resolve_image_path(image_raw, source_dir)

    if not isinstance(image_raw, dict):
        return image_raw

    resolved_path = _resolve_image_path(image_raw.get('path'), source_dir)
    if isinstance(resolved_path, str) and Path(resolved_path).exists():
        return resolved_path

    encoded_bytes = _encode_image_bytes_to_base64(image_raw.get('bytes'))
    if encoded_bytes:
        return encoded_bytes

    return resolved_path or image_raw.get('path')


def _normalize_text_field(value) -> str:
    values = _normalize_to_list(value)
    if not values:
        return ''

    text = values[0]
    if text is None:
        return ''

    if isinstance(text, str):
        stripped = text.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0]).strip()
        return stripped

    return str(text).strip()


def _normalize_generic_image(image_raw, source_dir: Optional[str]):
    if isinstance(image_raw, str):
        return _resolve_image_path(image_raw, source_dir)

    if isinstance(image_raw, dict):
        resolved_path = _resolve_image_path(image_raw.get('path'), source_dir)
        if isinstance(resolved_path, str) and Path(resolved_path).exists():
            return resolved_path

        encoded_bytes = _encode_image_bytes_to_base64(image_raw.get('bytes'))
        if encoded_bytes:
            return encoded_bytes

        for key in ('src', 'url', 'path'):
            value = image_raw.get(key)
            if isinstance(value, str) and value:
                return _resolve_image_path(value, source_dir)

    encoded_bytes = _encode_image_bytes_to_base64(image_raw)
    if encoded_bytes:
        return encoded_bytes

    return image_raw


def _normalize_vero_image(image_raw, source_dir: Optional[str]):
    if isinstance(image_raw, (list, tuple)) or hasattr(image_raw, 'tolist'):
        normalized_images = []
        for item in _normalize_to_list(image_raw):
            normalized_image = _normalize_vero_image(item, source_dir)
            if normalized_image:
                normalized_images.append(normalized_image)
        if not normalized_images:
            return None
        return normalized_images[0] if len(normalized_images) == 1 else normalized_images

    if isinstance(image_raw, dict):
        nested_image = image_raw.get('image')
        if nested_image is not None:
            normalized_image = _normalize_vero_image(nested_image, source_dir)
            if normalized_image:
                return normalized_image

        image_bytes = image_raw.get('bytes')
        if isinstance(image_bytes, str):
            normalized = image_bytes.strip()
            if normalized:
                return normalized

        encoded_bytes = _encode_image_bytes_to_base64(image_bytes)
        if encoded_bytes:
            return encoded_bytes

    return _normalize_generic_image(image_raw, source_dir)


def _normalize_mathvista_image(image_raw, source_dir: Optional[str]):
    if isinstance(image_raw, str):
        normalized = image_raw.strip()
        if normalized.startswith('"') and normalized.endswith('"'):
            try:
                normalized = json.loads(normalized)
            except json.JSONDecodeError:
                normalized = normalized.strip('"')

        if _looks_like_base64_image_string(normalized):
            return normalized

        resolved_path = _resolve_image_path(normalized, source_dir)
        if isinstance(resolved_path, str) and Path(resolved_path).exists():
            return resolved_path

        if source_dir:
            source_path = Path(source_dir)
            dataset_root_path = source_path.parent

            alternate_path = (dataset_root_path / normalized).resolve()
            if alternate_path.exists():
                return str(alternate_path)

            if not normalized.startswith(f'{MATHVISTA_IMAGES_DIR_NAME}/'):
                alternate_path = (dataset_root_path / MATHVISTA_IMAGES_DIR_NAME / normalized).resolve()
                if alternate_path.exists():
                    return str(alternate_path)

        return normalized

    encoded_bytes = _encode_image_bytes_to_base64(image_raw)
    if encoded_bytes:
        return encoded_bytes

    return _normalize_generic_image(image_raw, source_dir)


def _format_multiple_choice_question(question: str, options) -> str:
    option_values = _normalize_option_list(options)
    if not option_values:
        return question.strip()

    formatted_options = []
    labels = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for idx, option in enumerate(option_values):
        label = labels[idx] if idx < len(labels) else f'Option {idx + 1}'
        formatted_options.append(f'{label}. {str(option).strip()}')

    question_text = question.strip()
    options_text = '\n'.join(formatted_options)
    if question_text:
        return f'{question_text}\nOptions:\n{options_text}'
    return f'Options:\n{options_text}'


def _extract_prompt_content_text(prompt_raw) -> str:
    content_raw = prompt_raw.get('content') if isinstance(prompt_raw, dict) else prompt_raw
    content_items = _normalize_to_list(content_raw)
    if not content_items:
        return ''

    segments = []
    for item in content_items:
        if item is None:
            continue
        if isinstance(item, str):
            stripped = item.strip()
            if stripped:
                segments.append(stripped)
            continue
        if isinstance(item, dict):
            item_type = str(item.get('type', '') or '').strip().lower()
            if item_type == 'image':
                segments.append('<image>')
                continue
            for key in ('text', 'content', 'value'):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    segments.append(value.strip())
                    break
            continue
        stripped = str(item).strip()
        if stripped:
            segments.append(stripped)

    return '\n'.join(segments).strip()


def _extract_reward_model_ground_truth(reward_model_raw) -> str:
    if isinstance(reward_model_raw, dict):
        reward_model_raw = reward_model_raw.get('ground_truth', '')
    return _normalize_text_field(reward_model_raw)


def _collect_resolved_images(image_candidates, source_dir: Optional[str]) -> List[str]:
    resolved_images = []
    for image_candidate in image_candidates:
        resolved_image = _resolve_image_path(image_candidate, source_dir)
        if resolved_image:
            resolved_images.append(resolved_image)
    return resolved_images


def _normalize_image_candidates(image_candidates, source_dir: Optional[str]) -> List:
    normalized_images = []
    for image_candidate in _normalize_to_list(image_candidates):
        normalized_image = _normalize_generic_image(image_candidate, source_dir)
        if normalized_image:
            normalized_images.append(normalized_image)
    return normalized_images


def _extract_first_normalized_image(image_candidates, source_dir: Optional[str]):
    normalized_images = _normalize_image_candidates(image_candidates, source_dir)
    return normalized_images[0] if normalized_images else None


def _get_thyme_parquet_files(data_dir: Path) -> List[Path]:
    return sorted(data_dir.glob('2round*.parquet'))


def _get_parquet_row_count(file_path: Path) -> int:
    try:
        pq = __import__('pyarrow.parquet', fromlist=['ParquetFile'])
        return pq.ParquetFile(file_path).metadata.num_rows
    except Exception:
        return len(_load_parquet(file_path))


def _build_thyme_sample_id(parquet_idx: int, row_idx: int) -> str:
    return f'thyme_{parquet_idx:02d}_{row_idx:06d}'


def _parse_thyme_spec_file(spec_file: Path) -> List[Tuple[int, int, str]]:
    pattern = re.compile(r'^thyme_(\d+)_(\d+)$')
    selections: List[Tuple[int, int, str]] = []

    with open(spec_file, 'r', encoding='utf-8') as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            match = pattern.fullmatch(line)
            if not match:
                raise ValueError(
                    f'Invalid thyme spec id at line {line_no}: {line}. Expected format like thyme_00_000003.'
                )
            parquet_idx = int(match.group(1))
            row_idx = int(match.group(2))
            selections.append((parquet_idx, row_idx, line))

    return selections


def _load_thyme_samples_from_dir(data_dir: Path, spec_ids: SpecIdsType = None) -> List[dict]:
    parquet_files = _get_thyme_parquet_files(data_dir)
    if not parquet_files:
        raise FileNotFoundError(f'No parquet files found in directory: {data_dir}')

    parquet_start_indices = []
    running_total = 0
    for parquet_path in parquet_files:
        parquet_start_indices.append(running_total)
        running_total += _get_parquet_row_count(parquet_path)

    if isinstance(spec_ids, str):
        spec_file = Path(spec_ids)
        if not spec_file.exists():
            raise FileNotFoundError(f'Spec file not found: {spec_ids}')

        selections = _parse_thyme_spec_file(spec_file)
        cached_parquet_samples: Dict[int, List[dict]] = {}
        selected_samples: List[dict] = []

        for parquet_idx, row_idx, sample_id in selections:
            if parquet_idx < 0 or parquet_idx >= len(parquet_files):
                raise IndexError(
                    f'Thyme parquet index {parquet_idx} out of range for {len(parquet_files)} parquet files.'
                )

            if parquet_idx not in cached_parquet_samples:
                parquet_path = parquet_files[parquet_idx]
                parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
                parquet_samples = _attach_global_indices(parquet_samples, start_idx=parquet_start_indices[parquet_idx])
                parquet_samples = _attach_sample_ids(
                    parquet_samples,
                    [_build_thyme_sample_id(parquet_idx, i) for i in range(len(parquet_samples))],
                )
                cached_parquet_samples[parquet_idx] = parquet_samples

            parquet_samples = cached_parquet_samples[parquet_idx]
            if row_idx < 0 or row_idx >= len(parquet_samples):
                raise IndexError(
                    f'Thyme row index {row_idx} out of range for parquet #{parquet_idx} with {len(parquet_samples)} rows.'
                )

            selected_sample = dict(parquet_samples[row_idx])
            selected_sample['__sample_id'] = sample_id
            selected_samples.append(selected_sample)

        return selected_samples

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=parquet_start_indices[parquet_idx])
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_thyme_sample_id(parquet_idx, row_idx) for row_idx in range(len(parquet_samples))],
        )
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def _get_hrscene_parquet_files(data_dir: Path) -> List[Path]:
    parquet_files: List[Path] = []
    for subset_name in sorted(HRSCENE_SUBDATASETS):
        subset_dir = data_dir / subset_name
        if not subset_dir.is_dir():
            continue

        for pattern in ('train*', 'validation*'):
            for candidate in sorted(subset_dir.glob(pattern)):
                if candidate.is_file() and candidate.suffix.lower() == '.parquet':
                    parquet_files.append(candidate)
    return parquet_files


def _build_hrscene_sample_id(subset_name: str, split_name: str, parquet_idx: int, row_idx: int) -> str:
    return f'hrscene_{subset_name}_{split_name}_{parquet_idx:02d}_{row_idx:06d}'


def _load_hrscene_samples_from_dir(data_dir: Path, spec_ids: SpecIdsType = None) -> List[dict]:
    parquet_files = _get_hrscene_parquet_files(data_dir)
    if not parquet_files:
        raise FileNotFoundError(f'No HRScene parquet files found in directory: {data_dir}')

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        subset_name = parquet_path.parent.name
        split_name = parquet_path.stem.split('_', 1)[0]
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_hrscene_sample_id(subset_name, split_name, parquet_idx, row_idx)
             for row_idx in range(len(parquet_samples))],
        )
        for sample in parquet_samples:
            if isinstance(sample, dict):
                sample['__hrscene_subset'] = subset_name
                sample['__hrscene_split'] = split_name
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def _get_cvbench_parquet_files(data_dir: Path) -> List[Path]:
    parquet_files: List[Path] = []
    for file_name in sorted(CVBENCH_PARQUET_FILES):
        candidate = data_dir / file_name
        if candidate.is_file():
            parquet_files.append(candidate)
    return parquet_files


def _get_mmmu_parquet_files(data_dir: Path) -> List[Path]:
    parquet_files: List[Path] = []
    for subset_name in sorted(MMMU_SUBDATASETS):
        subset_dir = data_dir / subset_name
        if not subset_dir.is_dir():
            continue

        for candidate in sorted(subset_dir.glob('test*')):
            if candidate.is_file() and candidate.suffix.lower() == '.parquet':
                parquet_files.append(candidate)
    return parquet_files


def _get_olympiadbench_parquet_files(data_dir: Path) -> List[Path]:
    parquet_files: List[Path] = []
    for relative_path in OLYMPIADBENCH_PARQUET_RELATIVE_PATHS:
        candidate = data_dir / relative_path
        if candidate.is_file():
            parquet_files.append(candidate)
    return parquet_files


def _get_vero_parquet_files(data_dir: Path, dataset_name: str) -> List[Path]:
    canonical_dataset_name = _resolve_vero_dataset_name(dataset_name)
    if not canonical_dataset_name:
        return []

    subset_names = VERO_DATASET_SUBSETS[canonical_dataset_name]
    if data_dir.name in subset_names:
        return [candidate for candidate in sorted(data_dir.glob('train*.parquet')) if candidate.is_file()]

    parquet_files: List[Path] = []
    for subset_name in sorted(subset_names):
        subset_dir = data_dir / subset_name
        if not subset_dir.is_dir():
            continue

        for candidate in sorted(subset_dir.glob('train*.parquet')):
            if candidate.is_file():
                parquet_files.append(candidate)
    return parquet_files


def _build_cvbench_sample_id(split_name: str, parquet_idx: int, row_idx: int) -> str:
    return f'cvbench_{split_name}_{parquet_idx:02d}_{row_idx:06d}'


def _build_mmmu_sample_id(subset_name: str, split_name: str, parquet_idx: int, row_idx: int) -> str:
    return f'mmmu_{subset_name}_{split_name}_{parquet_idx:02d}_{row_idx:06d}'


def _build_olympiadbench_sample_id(subset_name: str, parquet_idx: int, row_idx: int) -> str:
    return f'olympiadbench_{subset_name}_{parquet_idx:02d}_{row_idx:06d}'


def _build_vero_sample_id(dataset_name: str, subset_name: str, parquet_idx: int, row_idx: int) -> str:
    dataset_slug = str(dataset_name).strip().lower().replace('-', '_')
    subset_slug = str(subset_name).strip().lower().replace('-', '_')
    return f'{dataset_slug}_{subset_slug}_{parquet_idx:02d}_{row_idx:06d}'


def _load_cvbench_samples_from_dir(data_dir: Path, spec_ids: SpecIdsType = None) -> List[dict]:
    parquet_files = _get_cvbench_parquet_files(data_dir)
    if not parquet_files:
        raise FileNotFoundError(f'No CVBench parquet files found in directory: {data_dir}')

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        split_name = parquet_path.stem
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_cvbench_sample_id(split_name, parquet_idx, row_idx) for row_idx in range(len(parquet_samples))],
        )
        for sample in parquet_samples:
            if isinstance(sample, dict):
                sample['__cvbench_split'] = split_name
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def _load_mmmu_samples_from_dir(data_dir: Path, spec_ids: SpecIdsType = None) -> List[dict]:
    parquet_files = _get_mmmu_parquet_files(data_dir)
    if not parquet_files:
        raise FileNotFoundError(f'No MMMU parquet files found in directory: {data_dir}')

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        subset_name = parquet_path.parent.name
        split_name = parquet_path.stem
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_mmmu_sample_id(subset_name, split_name, parquet_idx, row_idx) for row_idx in range(len(parquet_samples))],
        )
        for sample in parquet_samples:
            if isinstance(sample, dict):
                sample['__mmmu_subset'] = subset_name
                sample['__mmmu_split'] = split_name
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def _load_olympiadbench_samples_from_dir(data_dir: Path, spec_ids: SpecIdsType = None) -> List[dict]:
    parquet_files = _get_olympiadbench_parquet_files(data_dir)
    if not parquet_files:
        raise FileNotFoundError(f'No OlympiadBench parquet files found in directory: {data_dir}')

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        subset_name = parquet_path.parent.name
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_olympiadbench_sample_id(subset_name, parquet_idx, row_idx) for row_idx in range(len(parquet_samples))],
        )
        for sample in parquet_samples:
            if isinstance(sample, dict):
                sample['__olympiadbench_subset'] = subset_name
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def _load_vero_samples_from_dir(data_dir: Path, dataset_name: str, spec_ids: SpecIdsType = None) -> List[dict]:
    canonical_dataset_name = _resolve_vero_dataset_name(dataset_name)
    if not canonical_dataset_name:
        raise ValueError(f'Unsupported Vero dataset name: {dataset_name}')

    parquet_files = _get_vero_parquet_files(data_dir, canonical_dataset_name)
    if not parquet_files:
        raise FileNotFoundError(f'No {canonical_dataset_name} parquet files found in directory: {data_dir}')

    samples = []
    for parquet_idx, parquet_path in enumerate(parquet_files):
        subset_name = parquet_path.parent.name
        task_name, _, subdataset_name = subset_name.partition('-')
        parquet_samples = _attach_source_dir(_load_parquet(parquet_path), parquet_path.parent.resolve())
        parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
        parquet_samples = _attach_sample_ids(
            parquet_samples,
            [_build_vero_sample_id(canonical_dataset_name, subset_name, parquet_idx, row_idx)
             for row_idx in range(len(parquet_samples))],
        )
        for sample in parquet_samples:
            if isinstance(sample, dict):
                sample['__vero_dataset'] = canonical_dataset_name
                sample['__vero_task'] = task_name
                sample['__vero_subset'] = subset_name
                sample['__vero_subdataset'] = subdataset_name
        samples.extend(parquet_samples)

    return _select_samples_by_spec_ids(samples=samples, spec_ids=spec_ids)


def load_raw_samples(file_path: str, dataset_name: Optional[str] = None, spec_ids: SpecIdsType = None) -> List[dict]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f'Data file not found: {file_path}')

    raw_spec_ids = spec_ids
    if (
        isinstance(spec_ids, str)
        or (isinstance(spec_ids, (list, tuple)) and all(isinstance(item, str) for item in spec_ids))
    ) and dataset_name != 'thyme':
        raw_spec_ids = None

    if path.is_dir():
        if dataset_name == 'thyme':
            return _load_thyme_samples_from_dir(path, spec_ids=spec_ids)
        if dataset_name in ('hrscene', 'HRScene'):
            return _load_hrscene_samples_from_dir(path, spec_ids=raw_spec_ids)
        if dataset_name in ('cvbench', 'CVBench'):
            return _load_cvbench_samples_from_dir(path, spec_ids=raw_spec_ids)
        if dataset_name in ('mmmu', 'MMMU'):
            return _load_mmmu_samples_from_dir(path, spec_ids=raw_spec_ids)
        if dataset_name in ('olympiadbench', 'OlympiadBench'):
            return _load_olympiadbench_samples_from_dir(path, spec_ids=raw_spec_ids)
        if _resolve_vero_dataset_name(dataset_name):
            return _load_vero_samples_from_dir(path, dataset_name=dataset_name, spec_ids=raw_spec_ids)

        parquet_files = sorted(path.glob('*.parquet'))
        if not parquet_files:
            raise FileNotFoundError(f'No parquet files found in directory: {file_path}')
        samples = []
        for pf in parquet_files:
            parquet_samples = _attach_source_dir(_load_parquet(pf), pf.parent.resolve())
            parquet_samples = _attach_global_indices(parquet_samples, start_idx=len(samples))
            samples.extend(parquet_samples)
        return _select_samples_by_spec_ids(samples=samples, spec_ids=raw_spec_ids)

    suffix = path.suffix.lower()
    if suffix == '.json':
        samples = _attach_source_dir(_load_json(path), path.parent.resolve())
        samples = _attach_global_indices(samples)
        return _select_samples_by_spec_ids(samples=samples, spec_ids=raw_spec_ids)
    if suffix == '.jsonl':
        samples = _attach_source_dir(_load_jsonl(path), path.parent.resolve())
        samples = _attach_global_indices(samples)
        return _select_samples_by_spec_ids(samples=samples, spec_ids=raw_spec_ids)
    if suffix == '.parquet':
        samples = _attach_source_dir(_load_parquet(path), path.parent.resolve())
        samples = _attach_global_indices(samples)
        return _select_samples_by_spec_ids(samples=samples, spec_ids=raw_spec_ids)

    if suffix == '.tsv':
        samples = _attach_source_dir(_load_tsv(path), path.parent.resolve())
        samples = _attach_global_indices(samples)
        return _select_samples_by_spec_ids(samples=samples, spec_ids=raw_spec_ids)

    raise ValueError(f'Unsupported file extension: {suffix}. Only .json/.jsonl/.parquet/.tsv are supported.')


def default_dataset_processor(samples: List[dict]) -> List[dict]:
    """Default dataset processor.

    TODO: Add dataset-specific normalization logic to obtain standardized fields
    such as image/question for each benchmark dataset.
    """
    return samples


def _assign_dataset_prefixed_ids(samples: List[dict], dataset_name: Optional[str]) -> List[dict]:
    if not dataset_name:
        return samples

    prefix = str(dataset_name)
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue
        global_idx = sample.get('__dataset_global_idx', idx)
        sample['id'] = f'{prefix}_{global_idx}'
    return samples


def _normalize_to_list(value) -> List:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, 'tolist'):
        converted = value.tolist()
        if isinstance(converted, list):
            return converted
        return [converted]
    return [value]


def _normalize_option_list(value) -> List[str]:
    values = _normalize_to_list(value)
    if len(values) == 1 and isinstance(values[0], str):
        stripped = values[0].strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            parsed = None
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = None
            if isinstance(parsed, list):
                values = parsed
    return [str(item).strip() for item in _normalize_to_list(values) if str(item).strip()]


def _is_missing_value(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip().lower() in {'', 'nan', 'none', 'null'}
    return False


def _parse_vlmeval_image_value(value, source_dir: Optional[str]):
    if _is_missing_value(value):
        return None

    if isinstance(value, str):
        normalized = value.strip()
        if normalized.startswith('[') and normalized.endswith(']'):
            try:
                parsed = ast.literal_eval(normalized)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, list):
                images = [_parse_vlmeval_image_value(item, source_dir) for item in parsed]
                return [image for image in images if image]
        if _looks_like_base64_image_string(normalized):
            return normalized
        return _resolve_image_path(normalized, source_dir)

    return _normalize_generic_image(value, source_dir)


def _vlmeval_options(sample: dict) -> List[str]:
    options = []
    for label in string.ascii_uppercase:
        value = sample.get(label)
        if _is_missing_value(value):
            continue
        options.append(str(value).strip())
    if options:
        return options
    return _normalize_option_list(sample.get('options'))


def _normalize_choice_answer(answer, options: List[str]) -> str:
    if _is_missing_value(answer):
        return ''
    answer_text = str(answer).strip()
    choice_match = re.fullmatch(r'[\(\[]?\s*([A-Z])\s*[\)\]]?[\.:]?', answer_text, flags=re.I)
    if choice_match:
        return choice_match.group(1).upper()
    if options:
        try:
            numeric_answer = float(answer_text)
            answer_idx = int(numeric_answer) if numeric_answer.is_integer() else None
        except ValueError:
            answer_idx = None
    else:
        answer_idx = None
    if answer_idx is not None:
        if 1 <= answer_idx <= len(options):
            return string.ascii_uppercase[answer_idx - 1]
        if 0 <= answer_idx < len(options):
            return string.ascii_uppercase[answer_idx]
    return answer_text


def _extract_first_meaningful_line(text: str) -> str:
    if not text:
        return ''

    lines = text.strip().split('\n')
    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue
        if line_s == '<image>':
            continue
        if line_s.startswith('### '):
            continue
        if line_s.startswith('**Output Format'):
            continue
        if line_s.startswith('<think>') or line_s.startswith('<answer>'):
            continue
        if line_s.startswith('(Uploaded ') or line_s.startswith('（上传了 '):
            continue
        return line_s
    return ''


def _extract_thyme_question(question_raw: str) -> str:
    question_text = str(question_raw or '')
    question_text = question_text.split('### User Image Path', 1)[0].strip()
    return _extract_first_meaningful_line(question_text)


def _extract_adatool_question(question_raw: str) -> str:
    question_text = str(question_raw or '')
    question_text = question_text.split('\n\nGuidelines:', 1)[0].strip()

    cleaned_lines = []
    started = False
    for line in question_text.splitlines():
        line_s = line.strip()
        if not started and (not line_s or line_s == '<image>' or line_s.startswith('(Uploaded ')
                            or line_s.startswith('（上传了 ')):
            continue
        if not started:
            line = re.sub(r'^(<image>\s*)+', '', line).strip()
            line_s = line.strip()
            if not line_s:
                continue
            started = True
            cleaned_lines.append(line)
            continue
        cleaned_lines.append(line)

    return '\n'.join(cleaned_lines).strip()


@register_dataset_processor('AdaTool_SFT')
def process_adatool_sft(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        data = sample.get('data', sample) if isinstance(sample, dict) else {}
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None

        images = data.get('images', []) if isinstance(data, dict) else []
        image = _extract_first_normalized_image(images, source_dir)

        conversations = data.get('conversations', []) if isinstance(data, dict) else []

        question_raw = ''
        if isinstance(conversations, list) and len(conversations) > 1 and isinstance(conversations[1], dict):
            question_raw = str(conversations[1].get('value', ''))
        question = _extract_adatool_question(question_raw)

        answer_raw = ''
        if isinstance(conversations, list) and conversations and isinstance(conversations[-1], dict):
            answer_raw = str(conversations[-1].get('value', ''))
        match = re.search(r'<answer>(.*?)</answer>', answer_raw, flags=re.DOTALL)
        answer = match.group(1).strip() if match else ''

        processed.append({
            'image': image,
            'question': question,
            'answer': answer,
            'id': idx,
        })

    return processed


@register_dataset_processor('thyme')
def process_thyme(samples: List[dict]) -> List[dict]:
    processed = []
    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None
        first_image = _normalize_image_candidates(sample.get('image', []), source_dir)[:1]

        question_raw = str(sample.get('question', '') or '')
        response_raw = str(sample.get('response', '') or '')
        question = _extract_thyme_question(question_raw)

        answer = ''
        match = re.search(r'<answer>(.*?)</answer>', response_raw, flags=re.DOTALL)
        if match:
            answer = match.group(1).strip()

        processed.append({
            'image': first_image,
            'question': question,
            'answer': answer,
            'id': sample.get('id', sample.get('__sample_id', idx)),
        })
    return processed


@register_dataset_processor('AgentVista')
def process_agentvista(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None
        images_raw = _normalize_to_list(sample.get('images', [])) if isinstance(sample, dict) else []
        images = [
            normalized_image for normalized_image in (
                _normalize_agentvista_image(image_raw, source_dir) for image_raw in images_raw
            ) if normalized_image
        ]

        question_raw = str(sample.get('problem', '') or '') if isinstance(sample, dict) else ''
        question = re.sub(r'^(?:\s*<image>\s*)+', '', question_raw).strip()

        processed.append({
            'image': images,
            'question': question,
            'answer': str(sample.get('answer', '') or '') if isinstance(sample, dict) else '',
            'id': sample.get('id', sample.get('__sample_id', idx)) if isinstance(sample, dict) else idx,
        })

    return processed


@register_dataset_processor('mmstar')
@register_dataset_processor('MMStar')
def process_mmstar(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None

        processed.append({
            'image': _normalize_generic_image(sample.get('image'), source_dir) if isinstance(sample, dict) else None,
            'question': str(sample.get('question', '') or '') if isinstance(sample, dict) else '',
            'answer': str(sample.get('answer', '') or '') if isinstance(sample, dict) else '',
            'id': sample.get('index', sample.get('id', sample.get('__sample_id', idx))) if isinstance(sample, dict) else idx,
            'task': str(sample.get('category', '') or '') if isinstance(sample, dict) else '',
            'category': str(sample.get('category', '') or '') if isinstance(sample, dict) else '',
            'l2_category': str(sample.get('l2_category', '') or '') if isinstance(sample, dict) else '',
            'meta_info': sample.get('meta_info') if isinstance(sample, dict) else None,
        })

    return processed


@register_dataset_processor('muirbench')
@register_dataset_processor('MUIRBENCH')
@register_dataset_processor('MUIRBench')
def process_muirbench(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None
        images_raw = _normalize_to_list(sample.get('image_list', [])) if isinstance(sample, dict) else []
        images = [
            normalized_image for normalized_image in (
                _normalize_generic_image(image_raw, source_dir) for image_raw in images_raw
            ) if normalized_image
        ]

        question = str(sample.get('question', '') or '') if isinstance(sample, dict) else ''
        options = _normalize_option_list(sample.get('options', [])) if isinstance(sample, dict) else []

        processed.append({
            'image': images,
            'question': _format_multiple_choice_question(question, options),
            'answer': str(sample.get('answer', '') or '') if isinstance(sample, dict) else '',
            'id': sample.get('idx', sample.get('id', sample.get('__sample_id', idx))) if isinstance(sample, dict) else idx,
            'task': str(sample.get('task', '') or '') if isinstance(sample, dict) else '',
            'image_relation': str(sample.get('image_relation', '') or '') if isinstance(sample, dict) else '',
            'image_type': str(sample.get('image_type', '') or '') if isinstance(sample, dict) else '',
            'counterpart_idx': str(sample.get('counterpart_idx', '') or '') if isinstance(sample, dict) else '',
            'options': options,
        })

    return processed


@register_dataset_processor('hrscene')
@register_dataset_processor('HRScene')
def process_hrscene(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None
        image_value = _extract_first_normalized_image(sample.get('image') if isinstance(sample, dict) else None, source_dir)

        processed.append({
            'image': image_value,
            'question': str(sample.get('question', '') or '') if isinstance(sample, dict) else '',
            'answer': str(sample.get('answer', '') or '') if isinstance(sample, dict) else '',
            'id': sample.get('id', sample.get('__sample_id', idx)) if isinstance(sample, dict) else idx,
            'subset': str(sample.get('__hrscene_subset', '') or '') if isinstance(sample, dict) else '',
            'split': str(sample.get('__hrscene_split', '') or '') if isinstance(sample, dict) else '',
        })

    return processed


@register_dataset_processor('cvbench')
@register_dataset_processor('CVBench')
def process_cvbench(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        source_dir = sample.get('__source_dir') if isinstance(sample, dict) else None
        image_raw = sample.get('image') if isinstance(sample, dict) else None
        images_raw = sample.get('images') if isinstance(sample, dict) else None
        image_candidates = image_raw if image_raw is not None else images_raw
        image_value = _extract_first_normalized_image(image_candidates, source_dir)

        question = str(sample.get('question', '') or '') if isinstance(sample, dict) else ''
        choices = _normalize_option_list(sample.get('choices', [])) if isinstance(sample, dict) else []
        question_with_choices = _format_multiple_choice_question(question, choices)

        processed.append({
            'image': image_value,
            'question': question_with_choices,
            'answer': str(sample.get('answer', '') or '') if isinstance(sample, dict) else '',
            'id': sample.get('id', sample.get('__sample_id', idx)) if isinstance(sample, dict) else idx,
            'split': str(sample.get('__cvbench_split', '') or '') if isinstance(sample, dict) else '',
            'choices': choices,
        })

    return processed


def _extract_mmmu_images(sample: dict, source_dir: Optional[str]) -> List[str]:
    image_items = []
    for key, value in sample.items():
        if not isinstance(key, str) or not key.startswith('image_'):
            continue
        suffix = key.split('_', 1)[1]
        if not suffix.isdigit():
            continue
        image_items.append((int(suffix), value))

    image_items.sort(key=lambda item: item[0])
    images = []
    for _, image_raw in image_items:
        normalized_image = _normalize_generic_image(image_raw, source_dir)
        if normalized_image:
            images.append(normalized_image)
    return images


@register_dataset_processor('mmmu')
@register_dataset_processor('MMMU')
def process_mmmu(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        topic_difficulty = str(sample.get('topic_difficulty', '') or '').strip()
        if topic_difficulty not in {'Medium', 'Hard'}:
            continue

        source_dir = sample.get('__source_dir')
        images = _extract_mmmu_images(sample, source_dir)
        question = str(sample.get('question', '') or '')
        options = _normalize_option_list(sample.get('options', []))

        processed.append({
            'image': images,
            'question': _format_multiple_choice_question(question, options),
            'answer': str(sample.get('answer', '') or ''),
            'id': sample.get('id', sample.get('__sample_id', idx)),
            'task': str(sample.get('__mmmu_subset', sample.get('task', '')) or ''),
            'split': str(sample.get('__mmmu_split', '') or ''),
            'topic_difficulty': topic_difficulty,
            'options': options,
        })

    return processed


@register_dataset_processor('mathvista')
@register_dataset_processor('MathVista')
def process_mathvista(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        question = str(sample.get('question', sample.get('query', '')) or '')
        options = _normalize_option_list(sample.get('choices', sample.get('options', [])))
        if options and 'options:' not in question.lower():
            question = _format_multiple_choice_question(question, options)

        processed.append({
            'image': _normalize_mathvista_image(sample.get('image', sample.get('decoded_image')), source_dir),
            'question': question,
            'answer': str(sample.get('answer', sample.get('solution', '')) or ''),
            'id': sample.get('pid', sample.get('id', sample.get('__sample_id', idx))),
            'options': options,
            'answer_type': str(sample.get('answer_type', '') or ''),
            'question_type': str(sample.get('question_type', '') or ''),
            'precision': str(sample.get('precision', '') or ''),
            'unit': str(sample.get('unit', '') or ''),
        })

    return processed


@register_dataset_processor('HRBench8K')
@register_dataset_processor('MME-RealWorld')
@register_dataset_processor('Dynamath')
@register_dataset_processor('DynaMath')
def process_vlmeval_supp(samples: List[dict]) -> List[dict]:
    """Normalize VLMEvalKit TSV benchmarks into qwen-agent samples."""
    processed = []
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        options = _vlmeval_options(sample)
        question = str(sample.get('question', '') or '').strip()
        hint = sample.get('hint')
        if not _is_missing_value(hint):
            question = f'Hint: {str(hint).strip()}\nQuestion: {question}'
        if options:
            question = _format_multiple_choice_question(question, options)

        image_raw = sample.get('image')
        if _is_missing_value(image_raw):
            image_raw = sample.get('image_path')
        processed.append({
            'image': _parse_vlmeval_image_value(image_raw, source_dir),
            'question': question,
            'answer': _normalize_choice_answer(sample.get('answer'), options),
            'id': sample.get('index', sample.get('id', sample.get('__sample_id', idx))),
            'options': options,
            'category': '' if _is_missing_value(sample.get('category')) else str(sample.get('category')),
            'answer_type': (
                '' if _is_missing_value(sample.get('answer_type')) else str(sample.get('answer_type'))
            ),
        })
    return processed


@register_dataset_processor('geometry3k')
@register_dataset_processor('Geometry3K')
def process_geometry3k(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        image_value = _extract_first_normalized_image(sample.get('images', []), source_dir)

        question = str(sample.get('problem', '') or '')
        question = re.sub(r'\s*<image>\s*', ' ', question, flags=re.IGNORECASE)
        question = re.sub(r'\s+', ' ', question).strip()

        processed.append({
            'image': image_value,
            'question': question,
            'answer': str(sample.get('answer', '') or ''),
            'id': sample.get('id', sample.get('__sample_id', idx)),
        })

    return processed


def _extract_olympiadbench_images(sample: dict, source_dir: Optional[str]) -> List[str]:
    image_items = []
    for key, value in sample.items():
        if not isinstance(key, str) or not key.startswith('image_'):
            continue
        suffix = key.split('_', 1)[1]
        if not suffix.isdigit():
            continue
        image_items.append((int(suffix), value))

    image_items.sort(key=lambda item: item[0])
    images = []
    for _, image_raw in image_items:
        image_value = _normalize_generic_image(image_raw, source_dir)
        if image_value:
            images.append(image_value)
    return images


@register_dataset_processor('olympiadbench')
@register_dataset_processor('OlympiadBench')
def process_olympiadbench(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        final_answers = _normalize_to_list(sample.get('final_answer', []))
        answer = str(final_answers[0]).strip() if final_answers else ''

        processed.append({
            'image': _extract_olympiadbench_images(sample, source_dir),
            'question': str(sample.get('question', '') or ''),
            'answer': answer,
            'id': sample.get('id', sample.get('__sample_id', idx)),
            'task': str(sample.get('__olympiadbench_subset', sample.get('subject', '')) or ''),
        })

    return processed


@register_dataset_processor('gameqa-5k')
@register_dataset_processor('GameQA-5K')
def process_gameqa_5k(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        image = _extract_first_normalized_image(sample.get('images', []), source_dir)
        question = str(sample.get('query', '') or '')
        options = _normalize_option_list(sample.get('options'))

        processed.append({
            'image': image,
            'question': _format_multiple_choice_question(question, options),
            'answer': str(sample.get('solution', '') or ''),
            'id': sample.get('id', sample.get('__sample_id', idx)),
            'options': options,
        })

    return processed


@register_dataset_processor('Vero_chart_ocr')
@register_dataset_processor('vero_chart_ocr')
@register_dataset_processor('Vero_counting_grounding')
@register_dataset_processor('vero_counting_grounding')
@register_dataset_processor('Vero_knowledge_recognition')
@register_dataset_processor('vero_knowledge_recognition')
@register_dataset_processor('Vero_knowledge_recognition-gqa')
@register_dataset_processor('vero_knowledge_recognition-gqa')
@register_dataset_processor('Vero_spatial_action')
@register_dataset_processor('vero_spatial_action')
@register_dataset_processor('Vero_stem')
@register_dataset_processor('vero_stem')
def process_vero(samples: List[dict]) -> List[dict]:
    processed = []

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue

        source_dir = sample.get('__source_dir')
        processed.append({
            'image': _normalize_vero_image(sample.get('image'), source_dir),
            'question': _extract_prompt_content_text(sample.get('prompt')),
            'answer': _extract_reward_model_ground_truth(sample.get('reward_model')),
            'id': sample.get('id', sample.get('__sample_id', idx)),
            'task': str(sample.get('__vero_task', '') or ''),
            'subset': str(sample.get('__vero_subset', '') or ''),
            'subdataset': str(sample.get('__vero_subdataset', '') or ''),
        })

    return processed


def process_samples_by_dataset(samples: List[dict], dataset_name: Optional[str] = None) -> List[dict]:
    if not dataset_name:
        return default_dataset_processor(samples)

    processor = DATASET_PROCESSOR_REGISTRY.get(dataset_name, default_dataset_processor)
    processed_samples = processor(samples)
    return _assign_dataset_prefixed_ids(processed_samples, dataset_name)


def load_samples(file_path: str, dataset_name: Optional[str] = None, spec_ids: SpecIdsType = None) -> List[dict]:
    samples = load_raw_samples(file_path=file_path, dataset_name=dataset_name, spec_ids=spec_ids)
    processed_samples = process_samples_by_dataset(samples=samples, dataset_name=dataset_name)
    if isinstance(spec_ids, str) and dataset_name != 'thyme':
        sample_ids = _load_sample_ids_from_txt(spec_ids)
        return _select_samples_by_sample_ids(samples=processed_samples, sample_ids=sample_ids)
    if (
        isinstance(spec_ids, (list, tuple))
        and spec_ids
        and all(isinstance(item, str) for item in spec_ids)
        and dataset_name != 'thyme'
    ):
        sample_ids = []
        seen_ids = set()
        for spec_file in spec_ids:
            for sample_id in _load_sample_ids_from_txt(spec_file):
                if sample_id in seen_ids:
                    continue
                seen_ids.add(sample_id)
                sample_ids.append(sample_id)
        return _select_samples_by_sample_ids(samples=processed_samples, sample_ids=sample_ids)
    return processed_samples
