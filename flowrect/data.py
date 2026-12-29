from pathlib import Path
from typing import Optional

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class CocoImageFolder(Dataset):
    """Recursively load images and resize them to the training resolution."""

    def __init__(
        self, root: str, img_size: int = 512, max_images: Optional[int] = None
    ):
        self.root = Path(root)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted(
            path
            for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found under {self.root}")
        if max_images is not None and max_images > 0:
            self.paths = self.paths[:max_images]
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (img_size, img_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            path = self.paths[(index + 1) % len(self.paths)]
            image = Image.open(path).convert("RGB")
        return self.transform(image), str(path)
