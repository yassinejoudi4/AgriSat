"""Sort images by name and display the first 5 of each class."""
import os

from PIL import Image

# Project root is three levels up from this file
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data", "raw", "images-dataSAT_extracted", "images_dataSAT")
CLASSES = ["class_0_non_agri", "class_1_agri"]


def sort_images(folder):
    """Return the image paths of a folder, sorted by file name."""
    names = sorted(os.listdir(folder))  # listdir order is not guaranteed
    return [os.path.join(folder, n) for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]


def show_first(paths, title, n=5):
    """Display the first n images side by side."""
    images = [Image.open(p).convert("RGB").resize((200, 200)) for p in paths[:n]]
    grid = Image.new("RGB", (200 * len(images), 200))  # blank canvas
    for i, img in enumerate(images):
        grid.paste(img, (i * 200, 0))
    grid.show(title=title)  # opens the default image viewer


if __name__ == "__main__":
    for label in CLASSES:
        paths = sort_images(os.path.join(DATA_DIR, label))
        print(label, len(paths), [os.path.basename(p) for p in paths[:5]])
        show_first(paths, label)