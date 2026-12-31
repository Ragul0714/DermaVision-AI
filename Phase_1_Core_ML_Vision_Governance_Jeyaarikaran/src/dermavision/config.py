import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict

class ConfigurationError(Exception):
    """Raised when configuration validation fails."""
    pass

class DatasetSection(BaseModel):
    name: str = "HAM10000_ISIC2019_Unified"
    raw_dir: Path
    metadata_filename: str = "HAM10000_metadata.csv"
    image_dirs: List[Path]
    processed_dir: Path
    manifest_dir: Path
    report_dir: Path
    canonical_train_manifest: str = "unified_train.csv"
    canonical_val_manifest: str = "unified_val.csv"
    canonical_test_manifest: str = "unified_test.csv"
    legacy_manifests: List[str] = ["split_manifest.csv", "train.csv", "val.csv", "test.csv"]

    @field_validator("raw_dir", "processed_dir", "manifest_dir", "report_dir", mode="before")
    def convert_path(cls, v: Any) -> Path:
        return Path(v)

    @field_validator("image_dirs", mode="before")
    def convert_image_dirs(cls, v: Any) -> List[Path]:
        if isinstance(v, (str, Path)):
            return [Path(v)]
        return [Path(p) for p in v]

    @field_validator("canonical_train_manifest", "canonical_val_manifest", "canonical_test_manifest")
    def validate_canonical_manifest_names(cls, v: str) -> str:
        legacy_names = {"split_manifest.csv", "train.csv", "val.csv", "test.csv"}
        if v in legacy_names:
            raise ConfigurationError(
                f"Invalid canonical manifest '{v}'. Legacy HAM10000-only manifests are prohibited. "
                "Canonical manifest must be unified_train.csv, unified_val.csv, or unified_test.csv."
            )
        return v

class SchemaSection(BaseModel):
    image_id_col: str = "image_id"
    lesion_id_col: str = "lesion_id"
    label_col: str = "dx"
    supported_formats: List[str] = [".jpg", ".jpeg", ".png"]

class ClassesSection(BaseModel):
    canonical_order: List[str]
    mapping: Dict[str, int]

    @model_validator(mode="after")
    def validate_classes(self) -> "ClassesSection":
        if set(self.canonical_order) != set(self.mapping.keys()):
            raise ConfigurationError(
                f"Mismatch between canonical_order and mapping keys. "
                f"canonical_order={self.canonical_order}, mapping_keys={list(self.mapping.keys())}. "
                "Both must contain the exact same 7 classes."
            )
        indices = set(self.mapping.values())
        expected = set(range(len(self.canonical_order)))
        if indices != expected:
            raise ConfigurationError(
                f"Class indices must be contiguous integers from 0 to {len(self.canonical_order)-1}. Got {indices}."
            )
        expected_mapping = {cls: idx for idx, cls in enumerate(self.canonical_order)}
        if self.mapping != expected_mapping:
            raise ConfigurationError(
                f"Class mapping indices must match canonical_order positions {expected_mapping}. Got {self.mapping}."
            )
        return self

class SplitSection(BaseModel):
    strategy: str = "lesion_grouped_stratified"
    group_col: str = "lesion_id"
    train_ratio: float = Field(ge=0.0, le=1.0)
    val_ratio: float = Field(ge=0.0, le=1.0)
    test_ratio: float = Field(ge=0.0, le=1.0)
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_ratios(self) -> "SplitSection":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-4:
            raise ConfigurationError(
                f"Split ratios must sum to 1.0. Got train={self.train_ratio}, val={self.val_ratio}, "
                f"test={self.test_ratio} (sum={total:.4f})."
            )
        if self.train_ratio <= 0.0 or self.val_ratio <= 0.0 or self.test_ratio <= 0.0:
            raise ConfigurationError(
                "All split ratios (train, val, test) must be strictly greater than 0.0."
            )
        return self

class PreprocessingSection(BaseModel):
    image_size: Tuple[int, int] = (224, 224)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    @field_validator("image_size")
    def validate_image_size(cls, v: Tuple[int, int]) -> Tuple[int, int]:
        if len(v) != 2 or v[0] <= 0 or v[1] <= 0:
            raise ConfigurationError(f"image_size must be a tuple of two positive integers (H, W). Got {v}.")
        return v

class DataConfig(BaseModel):
    dataset: DatasetSection
    schema_: SchemaSection = Field(alias="schema")
    classes: ClassesSection
    split: SplitSection
    preprocessing: PreprocessingSection

    model_config = ConfigDict(populate_by_name=True)

def load_yaml(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Loads a YAML file with clear file-existence validation."""
    p = Path(file_path)
    if not p.is_file():
        raise ConfigurationError(
            f"Configuration file not found at: '{p.resolve()}'. "
            "Please verify that the file exists and the path is spelled correctly."
        )
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if not isinstance(data, dict):
                raise ConfigurationError(f"Configuration file '{p}' must contain a valid YAML dictionary.")
            return data
    except yaml.YAMLError as e:
        raise ConfigurationError(f"Error parsing YAML file '{p}': {e}") from e

def load_data_config(config_path: Union[str, Path] = "configs/data.yaml") -> DataConfig:
    """Loads and strictly validates the data configuration."""
    raw_dict = load_yaml(config_path)
    try:
        return DataConfig.model_validate(raw_dict)
    except Exception as e:
        if isinstance(e, ConfigurationError):
            raise
        raise ConfigurationError(f"Data configuration validation failed for '{config_path}': {e}") from e
