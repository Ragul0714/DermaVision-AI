from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from PIL import Image
from dermavision.logging_config import logger

class ImageIndexError(Exception):
    """Raised when indexing fails critically."""
    pass

class ImageIndexer:
    """Indexes image directories, mapping image_id to resolved absolute file paths."""

    def __init__(self, image_dirs: List[Path], supported_formats: Optional[List[str]] = None):
        self.image_dirs = [Path(d) for d in image_dirs]
        self.supported_formats = {ext.lower() for ext in (supported_formats or [".jpg", ".jpeg", ".png"])}
        self.image_map: Dict[str, Path] = {}
        self.duplicates: Dict[str, List[Path]] = {}
        self.unreadable_files: Dict[str, str] = {}

    def build_index(self) -> Dict[str, Path]:
        """Scans configured directories and builds the image ID index."""
        self.image_map.clear()
        self.duplicates.clear()

        for d in self.image_dirs:
            if not d.exists() or not d.is_dir():
                logger.warning(f"Image directory does not exist or is not a directory: '{d}'")
                continue

            for file_path in d.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                    # HAM10000 image_id is the stem (e.g., ISIC_0024306 from ISIC_0024306.jpg)
                    image_id = file_path.stem
                    resolved_path = file_path.resolve()
                    if image_id in self.image_map:
                        if resolved_path == self.image_map[image_id]:
                            continue
                        if image_id not in self.duplicates:
                            self.duplicates[image_id] = [self.image_map[image_id]]
                        if resolved_path not in self.duplicates[image_id]:
                            self.duplicates[image_id].append(resolved_path)
                    else:
                        self.image_map[image_id] = resolved_path

        logger.info(f"Indexed {len(self.image_map)} unique images across {len(self.image_dirs)} directories.")
        if self.duplicates:
            logger.warning(f"Found {len(self.duplicates)} duplicate image IDs across directories.")

        return self.image_map

    @staticmethod
    def verify_image(path: Path) -> Tuple[bool, Optional[str]]:
        """Verifies if an image can be opened and decoded without reading full pixel memory."""
        try:
            with Image.open(path) as img:
                img.verify()
            # Second pass: verify image can actually load pixel data
            with Image.open(path) as img:
                img.load()
            return True, None
        except Exception as e:
            return False, str(e)

