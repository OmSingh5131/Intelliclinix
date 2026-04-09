import io
import json
import zipfile
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image
from bson import ObjectId

from ..cvat_push_base import CvatBase


NUCLEUS_RGB = (138, 17, 157)
GENE_CLASS_INFO = {
    0: ("HER2_Cluster3", (184, 61, 245)),
    1: ("HER2_Cluster6", (89, 89, 255)),
    3: ("Fusion(Her2+Chr17)", (250, 250, 55)),
    4: ("Chr17", (240, 147, 167)),
    5: ("Her2", (0, 0, 0)),
}
LABEL_ORDER = [
    "background",
    "nucleus",
    "HER2_Cluster3",
    "HER2_Cluster6",
    "Fusion(Her2+Chr17)",
    "Chr17",
    "Her2",
]
CLASS_RGB = {
    "background": (0, 0, 0),
    "nucleus": NUCLEUS_RGB,
    "HER2_Cluster3": GENE_CLASS_INFO[0][1],
    "HER2_Cluster6": GENE_CLASS_INFO[1][1],
    "Fusion(Her2+Chr17)": GENE_CLASS_INFO[3][1],
    "Chr17": GENE_CLASS_INFO[4][1],
    "Her2": (255, 255, 255),
}
NUCLEUS_LABELS = ["background", "nucleus"]
GENE_LABELS = [
    "background",
    "HER2_Cluster3",
    "HER2_Cluster6",
    "Fusion(Her2+Chr17)",
    "Chr17",
    "Her2",
]


def _voc_color(index: int):
    """PASCAL VOC-style deterministic color for an integer label id."""
    r = g = b = 0
    cid = int(index)
    for i in range(8):
        r |= ((cid >> 0) & 1) << (7 - i)
        g |= ((cid >> 1) & 1) << (7 - i)
        b |= ((cid >> 2) & 1) << (7 - i)
        cid >>= 3
    return r, g, b


def _to_class_rgb(class_map: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*class_map.shape, 3), np.uint8)
    for class_id, label in enumerate(LABEL_ORDER):
        rgb[class_map == class_id] = CLASS_RGB[label]
    return rgb


def _to_instance_rgb(mask_int: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_int.shape, 3), np.uint8)
    labels = np.unique(mask_int)
    labels = labels[labels > 0]
    for label in labels:
        out[mask_int == label] = _voc_color(int(label))
    return out


def _to_rgb_from_label_map(label_map: np.ndarray, label_order: List[str], color_map: Dict[str, tuple]) -> np.ndarray:
    rgb = np.zeros((*label_map.shape, 3), np.uint8)
    for class_id, label in enumerate(label_order):
        rgb[label_map == class_id] = color_map[label]
    return rgb


def _build_instance_mask(height: int, width: int, nuclei: List[Dict]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint16)
    for idx, nucleus in enumerate(nuclei, start=1):
        polygon = nucleus.get("polygon") or []
        if not polygon:
            continue

        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            continue

        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, max(0, width - 1))
        points[:, 1] = np.clip(points[:, 1], 0, max(0, height - 1))
        cv2.fillPoly(mask, [points], int(idx))
    return mask


def _build_class_map(height: int, width: int, nuclei: List[Dict], genes: List[Dict]) -> np.ndarray:
    class_map = np.zeros((height, width), dtype=np.uint8)

    # Mark nucleus area first (class id 1)
    for nucleus in nuclei:
        polygon = nucleus.get("polygon") or []
        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            continue
        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, max(0, width - 1))
        points[:, 1] = np.clip(points[:, 1], 0, max(0, height - 1))
        cv2.fillPoly(class_map, [points], 1)

    # Overlay class-specific gene circles.
    for gene in genes:
        bbox = gene.get("bbox") or {}
        try:
            x1 = float(bbox.get("x1", 0.0))
            y1 = float(bbox.get("y1", 0.0))
            x2 = float(bbox.get("x2", 0.0))
            y2 = float(bbox.get("y2", 0.0))
        except (TypeError, ValueError):
            continue

        cls_id = gene.get("cls_id")
        if cls_id not in GENE_CLASS_INFO:
            continue

        cx = int(round((x1 + x2) / 2.0))
        cy = int(round((y1 + y2) / 2.0))
        radius = int(round(max(2.0, min(abs(x2 - x1), abs(y2 - y1)) / 2.0)))

        if cx < 0 or cy < 0 or cx >= width or cy >= height:
            continue

        class_index = LABEL_ORDER.index(GENE_CLASS_INFO[int(cls_id)][0])
        cv2.circle(class_map, (cx, cy), radius, int(class_index), thickness=-1)

    return class_map


def _build_nucleus_class_map(height: int, width: int, nuclei: List[Dict]) -> np.ndarray:
    class_map = np.zeros((height, width), dtype=np.uint8)
    for nucleus in nuclei:
        polygon = nucleus.get("polygon") or []
        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            continue
        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, max(0, width - 1))
        points[:, 1] = np.clip(points[:, 1], 0, max(0, height - 1))
        cv2.fillPoly(class_map, [points], 1)
    return class_map


def _build_gene_class_and_instance_maps(height: int, width: int, genes: List[Dict]) -> tuple:
    class_map = np.zeros((height, width), dtype=np.uint8)
    instance_map = np.zeros((height, width), dtype=np.uint16)
    next_instance_id = 1

    for gene in genes:
        bbox = gene.get("bbox") or {}
        try:
            x1 = int(round(float(bbox.get("x1", 0.0))))
            y1 = int(round(float(bbox.get("y1", 0.0))))
            x2 = int(round(float(bbox.get("x2", 0.0))))
            y2 = int(round(float(bbox.get("y2", 0.0))))
        except (TypeError, ValueError):
            continue

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        cls_id = gene.get("cls_id")
        if cls_id not in GENE_CLASS_INFO:
            continue

        class_name = GENE_CLASS_INFO[int(cls_id)][0]
        class_index = GENE_LABELS.index(class_name)

        class_map[y1:y2, x1:x2] = class_index
        instance_map[y1:y2, x1:x2] = next_instance_id
        next_instance_id += 1

    return class_map, instance_map


def _overlay_gene_instances(instance_int: np.ndarray, genes: List[Dict], start_id: int) -> np.ndarray:
    next_id = max(1, int(start_id))
    height, width = instance_int.shape[:2]

    for gene in genes:
        bbox = gene.get("bbox") or {}
        try:
            x1 = float(bbox.get("x1", 0.0))
            y1 = float(bbox.get("y1", 0.0))
            x2 = float(bbox.get("x2", 0.0))
            y2 = float(bbox.get("y2", 0.0))
        except (TypeError, ValueError):
            continue

        cx = int(round((x1 + x2) / 2.0))
        cy = int(round((y1 + y2) / 2.0))
        radius = int(round(max(2.0, min(abs(x2 - x1), abs(y2 - y1)) / 2.0)))

        if cx < 0 or cy < 0 or cx >= width or cy >= height:
            continue

        cv2.circle(instance_int, (cx, cy), radius, int(next_id), thickness=-1)
        next_id += 1

    return instance_int


class DDishModel(CvatBase):
    def get_labels(self) -> List[Dict[str, str]]:
        return [
            {"name": "background", "color": "#000000"},
            {"name": "nucleus", "color": "#8A119D"},
            {"name": "HER2_Cluster3", "color": "#B83DF5"},
            {"name": "HER2_Cluster6", "color": "#5959FF"},
            {"name": "Fusion(Her2+Chr17)", "color": "#FAFA37"},
            {"name": "Chr17", "color": "#F093A7"},
            {"name": "Her2", "color": "#FFFFFF"},
        ]

    def get_nucleus_labels(self) -> List[Dict[str, str]]:
        return [
            {"name": "background", "color": "#000000"},
            {"name": "nucleus", "color": "#8A119D"},
        ]

    def get_gene_labels(self) -> List[Dict[str, str]]:
        return [
            {"name": "background", "color": "#000000"},
            {"name": "HER2_Cluster3", "color": "#B83DF5"},
            {"name": "HER2_Cluster6", "color": "#5959FF"},
            {"name": "Fusion(Her2+Chr17)", "color": "#FAFA37"},
            {"name": "Chr17", "color": "#F093A7"},
            {"name": "Her2", "color": "#FFFFFF"},
        ]

    def load_data(self, run_id: str):
        run_doc = self.db.inferences.find_one({"_id": ObjectId(run_id)})
        if not run_doc:
            raise ValueError(f"Run document with ID {run_id} not found")

        image_files = []
        image_data_map = {}

        for result in run_doc.get("results", []):
            source_filename = result.get("source_filename")
            source_image_gridfs_id = result.get("source_image_gridfs_id")

            if not source_filename or not source_image_gridfs_id:
                continue

            grid_out = self.fs.get(ObjectId(source_image_gridfs_id))
            image_bytes = grid_out.read()

            file_obj = io.BytesIO(image_bytes)
            file_obj.name = source_filename
            image_files.append(file_obj)

            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            width, height = img.size

            nuclei = []
            genes = []
            for artifact in result.get("artifacts", []):
                gridfs_id = artifact.get("gridfs_id")
                if not gridfs_id:
                    continue

                kind = artifact.get("kind")
                try:
                    payload = self.fs.get(ObjectId(gridfs_id)).read()
                    data = json.loads(payload.decode("utf-8"))
                    if kind == "nuclei_json":
                        nuclei = data.get("nuclei", [])
                    elif kind == "gene_detections_json":
                        genes = data.get("detections", [])
                except Exception:
                    if kind == "nuclei_json":
                        nuclei = []
                    elif kind == "gene_detections_json":
                        genes = []

            image_data_map[source_filename] = {
                "width": width,
                "height": height,
                "nuclei": nuclei,
                "genes": genes,
            }

        return image_files, image_data_map

    def prepare_annotations(self, image_data_map: Dict[str, Dict]) -> io.BytesIO:
        """Legacy combined package kept for backward compatibility."""
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            ids_list = []

            for filename, data in image_data_map.items():
                image_id = filename.rsplit(".", 1)[0]
                ids_list.append(image_id)

                instance_int = _build_instance_mask(
                    height=int(data["height"]),
                    width=int(data["width"]),
                    nuclei=data.get("nuclei", []),
                )
                class_map = _build_class_map(
                    height=int(data["height"]),
                    width=int(data["width"]),
                    nuclei=data.get("nuclei", []),
                    genes=data.get("genes", []),
                )
                genes = data.get("genes", [])
                instance_int = _overlay_gene_instances(
                    instance_int,
                    genes,
                    int(instance_int.max()) + 1,
                )

                class_rgb = _to_class_rgb(class_map)
                instance_rgb = _to_instance_rgb(instance_int)

                class_img = Image.fromarray(class_rgb, mode="RGB")
                class_buf = io.BytesIO()
                class_img.save(class_buf, format="PNG")
                zf.writestr(f"SegmentationClass/{image_id}.png", class_buf.getvalue())

                instance_img = Image.fromarray(instance_rgb, mode="RGB")
                inst_buf = io.BytesIO()
                instance_img.save(inst_buf, format="PNG")
                zf.writestr(f"SegmentationObject/{image_id}.png", inst_buf.getvalue())

            zf.writestr("ImageSets/Segmentation/default.txt", "\n".join(ids_list))

            labelmap_content = (
                "# label:color_rgb:parts:actions\n"
                "background:0,0,0::\n"
                "nucleus:138,17,157::\n"
                "HER2_Cluster3:184,61,245::\n"
                "HER2_Cluster6:89,89,255::\n"
                "Fusion(Her2+Chr17):250,250,55::\n"
                "Chr17:240,147,167::\n"
                "Her2:255,255,255::\n"
            )
            zf.writestr("labelmap.txt", labelmap_content)

        zip_buffer.seek(0)
        return zip_buffer

    def prepare_nucleus_annotations(self, image_data_map: Dict[str, Dict]) -> io.BytesIO:
        zip_buffer = io.BytesIO()

        nucleus_colors = {
            "background": (0, 0, 0),
            "nucleus": NUCLEUS_RGB,
        }

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            ids_list = []
            for filename, data in image_data_map.items():
                image_id = filename.rsplit(".", 1)[0]
                ids_list.append(image_id)

                instance_int = _build_instance_mask(
                    height=int(data["height"]),
                    width=int(data["width"]),
                    nuclei=data.get("nuclei", []),
                )
                class_map = _build_nucleus_class_map(
                    height=int(data["height"]),
                    width=int(data["width"]),
                    nuclei=data.get("nuclei", []),
                )

                class_rgb = _to_rgb_from_label_map(class_map, NUCLEUS_LABELS, nucleus_colors)
                instance_rgb = _to_instance_rgb(instance_int)

                class_img = Image.fromarray(class_rgb, mode="RGB")
                class_buf = io.BytesIO()
                class_img.save(class_buf, format="PNG")
                zf.writestr(f"SegmentationClass/{image_id}.png", class_buf.getvalue())

                inst_img = Image.fromarray(instance_rgb, mode="RGB")
                inst_buf = io.BytesIO()
                inst_img.save(inst_buf, format="PNG")
                zf.writestr(f"SegmentationObject/{image_id}.png", inst_buf.getvalue())

            zf.writestr("ImageSets/Segmentation/default.txt", "\n".join(ids_list))
            zf.writestr(
                "labelmap.txt",
                "# label:color_rgb:parts:actions\n"
                "background:0,0,0::\n"
                "nucleus:138,17,157::\n",
            )

        zip_buffer.seek(0)
        return zip_buffer

    def prepare_gene_annotations(self, image_data_map: Dict[str, Dict]) -> io.BytesIO:
        zip_buffer = io.BytesIO()

        gene_colors = {
            "background": (0, 0, 0),
            "HER2_Cluster3": (184, 61, 245),
            "HER2_Cluster6": (89, 89, 255),
            "Fusion(Her2+Chr17)": (250, 250, 55),
            "Chr17": (240, 147, 167),
            "Her2": (255, 255, 255),
        }

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            ids_list = []
            for filename, data in image_data_map.items():
                image_id = filename.rsplit(".", 1)[0]
                ids_list.append(image_id)

                class_map, instance_int = _build_gene_class_and_instance_maps(
                    height=int(data["height"]),
                    width=int(data["width"]),
                    genes=data.get("genes", []),
                )
                class_rgb = _to_rgb_from_label_map(class_map, GENE_LABELS, gene_colors)
                instance_rgb = _to_instance_rgb(instance_int)

                class_img = Image.fromarray(class_rgb, mode="RGB")
                class_buf = io.BytesIO()
                class_img.save(class_buf, format="PNG")
                zf.writestr(f"SegmentationClass/{image_id}.png", class_buf.getvalue())

                inst_img = Image.fromarray(instance_rgb, mode="RGB")
                inst_buf = io.BytesIO()
                inst_img.save(inst_buf, format="PNG")
                zf.writestr(f"SegmentationObject/{image_id}.png", inst_buf.getvalue())

            zf.writestr("ImageSets/Segmentation/default.txt", "\n".join(ids_list))
            zf.writestr(
                "labelmap.txt",
                "# label:color_rgb:parts:actions\n"
                "background:0,0,0::\n"
                "HER2_Cluster3:184,61,245::\n"
                "HER2_Cluster6:89,89,255::\n"
                "Fusion(Her2+Chr17):250,250,55::\n"
                "Chr17:240,147,167::\n"
                "Her2:255,255,255::\n",
            )

        zip_buffer.seek(0)
        return zip_buffer

    def get_annotation_format(self) -> str:
        return "PASCAL VOC 1.1"
