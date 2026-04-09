from flask import Blueprint, request, jsonify, current_app
from services.storage import save_file_to_gridfs, save_bytes_to_gridfs
from blueprints.models import get_model_by_id
from services.inference_manager import start_managed_inference
from bson.objectid import ObjectId
import json as _json
from db import get_db
import datetime
from utils.security import jwt_required 
from pathlib import Path
import io
import re

from PIL import Image

datasets_bp = Blueprint('datasets', __name__)


PATCH_SIZE = 256


def _is_tiff_filename(filename: str) -> bool:
    lower = (filename or "").lower()
    return lower.endswith('.tif') or lower.endswith('.tiff')


def _series_name_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    series = re.sub(r"\s*-\s*\d+$", "", stem).strip()
    return series or stem


def _iter_tiff_patches(file_bytes: bytes, patch_size: int = PATCH_SIZE):
    with Image.open(io.BytesIO(file_bytes)) as img:
        img = img.convert("RGB")
        width, height = img.size

        for top in range(0, height, patch_size):
            for left in range(0, width, patch_size):
                right = left + patch_size
                bottom = top + patch_size
                if right > width or bottom > height:
                    continue

                patch = img.crop((left, top, right, bottom))
                patch_buf = io.BytesIO()
                patch.save(patch_buf, format="TIFF")
                yield left, top, patch_buf.getvalue()

@datasets_bp.route('/upload', methods=['POST'])
@jwt_required
def upload_dataset(current_user_id):
    db = get_db()
    if 'files' not in request.files:
        return jsonify({"error": "No files part in the request"}), 400
    
    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        return jsonify({"error": "No files selected"}), 400

    dataset_name = request.form.get('name', 'Untitled Dataset')

    # Model-aware validation
    model_id  = request.form.get('model_id', '')
    model_def = get_model_by_id(model_id) if model_id else None
    input_type = model_def.get("input_type", "flat") if model_def else "flat"

    if input_type == "grouped_5" and len(files) != 5:
        return jsonify({"error": "This model requires exactly 5 images (DAPI, FITC, ORANGE, AQUA, SKY)."}), 400

    file_references = []
    intelliclinix_root = Path(__file__).resolve().parents[2]
    data_root = intelliclinix_root / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    for file in files:
        try:
            if _is_tiff_filename(file.filename):
                tiff_bytes = file.read()
                series_name = _series_name_from_filename(file.filename)
                series_dir = data_root / series_name
                series_dir.mkdir(parents=True, exist_ok=True)

                parent_stem = Path(file.filename).stem
                patch_count = 0
                for left, top, patch_bytes in _iter_tiff_patches(tiff_bytes, patch_size=PATCH_SIZE):
                    patch_name = f"{parent_stem}_patch_x{left:05d}_y{top:05d}.tif"

                    # Persist local patch copy for traceability and offline workflows.
                    with open(series_dir / patch_name, "wb") as f:
                        f.write(patch_bytes)

                    gridfs_id = save_bytes_to_gridfs(
                        patch_bytes,
                        filename=patch_name,
                        metadata={
                            'type': 'image',
                            'uploader': current_user_id,
                            'source_tiff': file.filename,
                            'series_name': series_name,
                            'patch_size': PATCH_SIZE,
                            'patch_x': left,
                            'patch_y': top,
                        },
                    )
                    file_references.append({
                        "gridfs_id": gridfs_id,
                        "filename": patch_name,
                        "type": "image",
                    })
                    patch_count += 1

                if patch_count == 0:
                    return jsonify({"error": f"No complete {PATCH_SIZE}x{PATCH_SIZE} patches generated for {file.filename}"}), 400
            else:
                gridfs_id = save_file_to_gridfs(
                    file,
                    metadata={'type': 'image', 'uploader': current_user_id}
                )
                file_references.append({
                    "gridfs_id": gridfs_id,
                    "filename": file.filename,
                    "type": "image"
                })
        except Exception as e:
            return jsonify({"error": f"Failed to save file {file.filename}: {e}"}), 500

    dataset_doc = {
        "name": dataset_name,
        "owner_id": ObjectId(current_user_id),
        "created_at": datetime.datetime.utcnow(),
        "model_id": model_id,
        "input_type": input_type,
        "files": file_references
    }
    dataset_id = db.datasets.insert_one(dataset_doc).inserted_id


    response_payload = {
        "message": "Dataset created successfully",
        "dataset_id": str(dataset_id)
    }

    # Optional: Run inference immediately after upload
    run_inference_flag = request.form.get('run_inference') or request.form.get('run')
    if run_inference_flag and str(run_inference_flag).lower() in {'1', 'true', 'yes', 'on'}:
        # Determine model and params
        model_id = request.form.get('model_id', 'cellpose_default')
        model_def = get_model_by_id(model_id)
        if not model_def:
            return jsonify({"error": f"Unknown model_id '{model_id}'"}), 400

        params_raw = request.form.get('params')
        try:
            params = _json.loads(params_raw) if params_raw else {}
        except Exception:
            return jsonify({"error": "Invalid JSON in params"}), 400

        params.setdefault('diameter', None)
        params.setdefault('channels', [0, 0])

        inference_doc = {
            "dataset_id": ObjectId(dataset_id),
            "requested_by": ObjectId(current_user_id),
            "params": params,
            "model_id": model_id,
            "runner_name": model_def.get('runner_name'),
            "status": "queued",
            "created_at": datetime.datetime.utcnow(),
            "results": []
        }

        inference_id = db.inferences.insert_one(inference_doc).inserted_id

        # Start inference synchronously (same behavior as /inferences/start endpoint)
        try:
            start_managed_inference(str(inference_id))
            response_payload['inference_id'] = str(inference_id)
        except Exception as e:
            # update inference doc to failed
            db.inferences.update_one({"_id": inference_id}, {"$set": {"status": "failed", "finished_at": datetime.datetime.utcnow(), "notes": str(e)}})
            current_app.logger.error(f"Failed to run inference created from upload: {e}")
            return jsonify({"error": f"Dataset saved but inference failed to start: {str(e)}"}), 500

    return jsonify(response_payload), 201

@datasets_bp.route('/', methods=['GET'])
@jwt_required
def list_datasets(current_user_id):
    """Lists all datasets owned by the current user."""
    db = get_db()
    datasets = list(db.datasets.find({"owner_id": ObjectId(current_user_id)}))
    
    for ds in datasets:
        ds['_id'] = str(ds['_id'])
        ds['owner_id'] = str(ds['owner_id'])
        for f in ds.get('files', []):
            f['gridfs_id'] = str(f['gridfs_id'])

    return jsonify(datasets), 200

@datasets_bp.route('/<dataset_id>', methods=['DELETE'])
@jwt_required
def delete_dataset(current_user_id, dataset_id):
    db = get_db()
    
    try:
        dataset_obj_id = ObjectId(dataset_id)
    except Exception:
        return jsonify({"error": "Invalid dataset_id format"}), 400

    dataset = db.datasets.find_one({"_id": dataset_obj_id})
    if not dataset:
        return jsonify({"error": "Dataset not found"}), 404

    if str(dataset['owner_id']) != current_user_id:
        return jsonify({"error": "Forbidden"}), 403

    # Delete dataset files from GridFS
    try:
        from db import get_fs
        fs = get_fs()
        for f in dataset.get('files', []):
            if 'gridfs_id' in f:
                fs.delete(ObjectId(f['gridfs_id']))
    except Exception as e:
        current_app.logger.error(f"Failed to delete files for dataset {dataset_id}: {e}")

    associated_inferences = list(db.inferences.find({"dataset_id": dataset_obj_id}))
    for inference in associated_inferences:
        try:
            for res in inference.get('results', []):
                artifacts = res.get('artifacts', [])
                for a in artifacts:
                    gf = a.get('gridfs_id')
                    if gf:
                        fs.delete(ObjectId(gf))
        except Exception as e:
             current_app.logger.warning(f"Failed to delete gridfs file while deleting inference for dataset {dataset_id}: {e}")
             
    db.inferences.delete_many({"dataset_id": dataset_obj_id})
    
    # Finally, delete the dataset document
    db.datasets.delete_one({"_id": dataset_obj_id})

    return jsonify({"message": "Dataset deleted successfully"}), 200