from pathlib import Path

from PIL import Image


def split_tif_into_tif_patches(
    input_path: Path,
    output_dir: Path,
    patch_size: int = 256,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as img:
        # Use first frame/page if this is a multi-page TIFF.
        img = img.convert("RGB")
        width, height = img.size

        patch_index = 0
        for top in range(0, height, patch_size):
            for left in range(0, width, patch_size):
                right = left + patch_size
                bottom = top + patch_size

                # Skip incomplete edge patches.
                if right > width or bottom > height:
                    continue

                patch = img.crop((left, top, right, bottom))
                patch_name = f"patch_{patch_index:05d}_x{left}_y{top}.tif"
                patch.save(output_dir / patch_name, format="TIFF")
                patch_index += 1

    print(f"Saved {patch_index} TIFF patches to: {output_dir}")


if __name__ == "__main__":
    input_tif = Path(r"/home/omsin/projects/iit_rpr/d-dish/504586SK 1.tif")
    output_folder = Path(r"/home/omsin/projects/iit_rpr/d-dish/patches_256_tif")

    split_tif_into_tif_patches(input_tif, output_folder, patch_size=256)
