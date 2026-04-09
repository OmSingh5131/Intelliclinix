
import time
import json
from http import HTTPStatus
from typing import Dict, Type, List, Optional, Tuple
from flask import current_app
from bson.objectid import ObjectId
import gridfs
from cvat_sdk.api_client import Configuration, ApiClient, exceptions
from cvat_sdk.api_client.models import DataRequest, AnnotationFileRequest
from db import get_db

from services.cvat_push.cvat_model.cellpose_cvat_push import CellposeModel
from services.cvat_push.cvat_model.d_dish_cvat_push import DDishModel
from services.cvat_push.cvat_push_base import CvatBase

CVAT_MODEL_REGISTRY: Dict[str, Type[CvatBase]] = {
    "cellpose": CellposeModel,
    "d_dish": DDishModel,
}

class CvatService:
    def __init__(self):
        self.db = get_db()
        self.fs = gridfs.GridFS(self.db)
        self.cvat_host = current_app.config["CVAT_API_URL"]
        self.cvat_user = current_app.config.get('CVAT_ADMIN_USER')
        self.cvat_pass = current_app.config.get('CVAT_ADMIN_PASSWORD')

        # D-DISH workspace defaults (free-plan friendly)
        self.ddish_project_name = current_app.config.get("CVAT_DDISH_PROJECT", "D-DISH-HBCH")
        self.nucleus_task_name = current_app.config.get("CVAT_DDISH_NUCLEUS_TASK", "Nucleus")
        self.gene_task_name = current_app.config.get("CVAT_DDISH_GENE_TASK", "Gene")
        self.task_segment_size = int(current_app.config.get("CVAT_DDISH_SEGMENT_SIZE", 50))
        self.task_overlap = int(current_app.config.get("CVAT_DDISH_OVERLAP", 0))

    def push_inference_to_cvat(self, inference_id, user_id, filenames: Optional[List[str]] = None):
        inference_doc = self.db.inferences.find_one({"_id": ObjectId(inference_id)})
        if not inference_doc:
            raise ValueError("Inference not found")

        runner_name = inference_doc.get("runner_name", "cellpose")
        if runner_name == "d_dish":
            return self._push_ddish_inference_to_cvat(inference_id, filenames)

        return self._push_standard_inference_to_cvat(inference_id, runner_name, filenames)

    def _push_standard_inference_to_cvat(self, inference_id, runner_name: str, filenames: Optional[List[str]] = None):
        model_class = CVAT_MODEL_REGISTRY.get(runner_name)
        if not model_class:
            raise ValueError(f"No CVAT model handler found for runner: {runner_name}")

        model = model_class(self.db, self.fs)
        image_files, image_data_map = model.load_data(inference_id)
        image_files, image_data_map = self._filter_loaded_data(image_files, image_data_map, filenames)
        if not image_files:
            raise ValueError("No images found in inference results")

        configuration = Configuration(
            host=self.cvat_host,
            username=self.cvat_user,
            password=self.cvat_pass,
        )

        with ApiClient(configuration) as client:
            tasks_api = client.tasks_api
            requests_api = client.requests_api

            task_name = f"Inference_{inference_id}"
            task_spec = {
                "name": task_name,
                "labels": model.get_labels(),
            }

            try:
                task_data, _ = tasks_api.create(task_spec)
                task_id = task_data.id
                current_app.logger.info(f"Task created with ID: {task_id}")
            except exceptions.ApiException as e:
                current_app.logger.error(f"Failed to create task: {e}")
                raise

            self._upload_images_to_task(tasks_api, requests_api, task_id, image_files)

            zip_buffer = model.prepare_annotations(image_data_map)
            self._upload_annotations_to_task(
                tasks_api=tasks_api,
                task_id=task_id,
                annotation_format=model.get_annotation_format(),
                zip_buffer=zip_buffer,
            )

            return {
                "mode": "single-task",
                "task_id": task_id,
                "url": f"{self.cvat_host}/tasks/{task_id}",
                "uploaded_images": len(image_files),
            }

    def _push_ddish_inference_to_cvat(self, inference_id, filenames: Optional[List[str]] = None):
        inference_doc = self.db.inferences.find_one({"_id": ObjectId(inference_id)})
        dataset_name = f"dataset_{inference_id}"
        if inference_doc:
            dataset_doc = self.db.datasets.find_one({"_id": inference_doc.get("dataset_id")})
            if dataset_doc and dataset_doc.get("name"):
                dataset_name = str(dataset_doc["name"])

        model = DDishModel(self.db, self.fs)
        image_files, image_data_map = model.load_data(inference_id)
        image_files, image_data_map = self._filter_loaded_data(image_files, image_data_map, filenames)
        if not image_files:
            raise ValueError("No images found in D-DISH inference results")

        configuration = Configuration(
            host=self.cvat_host,
            username=self.cvat_user,
            password=self.cvat_pass,
        )

        with ApiClient(configuration) as client:
            tasks_api = client.tasks_api
            requests_api = client.requests_api
            projects_api = client.projects_api

            # One shared project in personal space; each dataset/inference gets fresh tasks.
            project_labels = self._merge_labels(model.get_nucleus_labels(), model.get_gene_labels())
            project_id = self._ensure_project(
                projects_api=projects_api,
                project_name=self.ddish_project_name,
                labels=project_labels,
            )

            task_suffix = self._sanitize_task_suffix(f"{dataset_name}_{str(inference_id)[-8:]}")
            nucleus_task_id = self._create_task(
                tasks_api=tasks_api,
                task_name=f"{self.nucleus_task_name}_{task_suffix}",
                project_id=project_id,
            )
            gene_task_id = self._create_task(
                tasks_api=tasks_api,
                task_name=f"{self.gene_task_name}_{task_suffix}",
                project_id=project_id,
            )

            self._upload_images_to_task(tasks_api, requests_api, nucleus_task_id, image_files)
            self._upload_images_to_task(tasks_api, requests_api, gene_task_id, image_files)

            nucleus_zip = model.prepare_nucleus_annotations(image_data_map)
            gene_zip = model.prepare_gene_annotations(image_data_map)

            self._upload_annotations_to_task(
                tasks_api=tasks_api,
                task_id=nucleus_task_id,
                annotation_format=model.get_annotation_format(),
                zip_buffer=nucleus_zip,
            )
            self._upload_annotations_to_task(
                tasks_api=tasks_api,
                task_id=gene_task_id,
                annotation_format=model.get_annotation_format(),
                zip_buffer=gene_zip,
            )

            return {
                "mode": "d_dish_single_project_fresh_tasks",
                "project": {
                    "id": project_id,
                    "name": self.ddish_project_name,
                },
                "tasks": {
                    "nucleus": {
                        "id": nucleus_task_id,
                        "name": self.nucleus_task_name,
                        "url": f"{self.cvat_host}/tasks/{nucleus_task_id}",
                    },
                    "gene": {
                        "id": gene_task_id,
                        "name": self.gene_task_name,
                        "url": f"{self.cvat_host}/tasks/{gene_task_id}",
                    },
                },
                "uploaded_images": len(image_files),
            }

    @staticmethod
    def _sanitize_task_suffix(raw: str) -> str:
        import re

        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
        return cleaned[:80] if cleaned else "inference"

    @staticmethod
    def _merge_labels(*label_sets: List[Dict[str, str]]) -> List[Dict[str, str]]:
        merged: List[Dict[str, str]] = []
        seen = set()
        for labels in label_sets:
            for label in labels:
                name = label.get("name")
                if not name or name in seen:
                    continue
                merged.append(label)
                seen.add(name)
        return merged

    def _filter_loaded_data(
        self,
        image_files: List,
        image_data_map: Dict[str, Dict],
        filenames: Optional[List[str]],
    ) -> Tuple[List, Dict[str, Dict]]:
        if not filenames:
            return image_files, image_data_map

        selected = {name for name in filenames if isinstance(name, str) and name.strip()}
        if not selected:
            return image_files, image_data_map

        filtered_map = {
            name: data for name, data in image_data_map.items() if name in selected
        }
        filtered_files = [f for f in image_files if getattr(f, "name", None) in selected]
        return filtered_files, filtered_map

    def _clone_image_files(self, image_files: List):
        cloned = []
        for file_obj in image_files:
            content = file_obj.getvalue()
            new_obj = self._bytes_to_file_obj(content, getattr(file_obj, "name", "image.png"))
            cloned.append(new_obj)
        return cloned

    @staticmethod
    def _bytes_to_file_obj(content: bytes, name: str):
        import io

        file_obj = io.BytesIO(content)
        file_obj.name = name
        return file_obj

    def _upload_images_to_task(self, tasks_api, requests_api, task_id: int, image_files: List):
        data_request = DataRequest(
            client_files=self._clone_image_files(image_files),
            image_quality=75,
        )

        result, response = tasks_api.create_data(
            id=task_id,
            data_request=data_request,
            _content_type="multipart/form-data",
            _check_status=False,
            _parse_response=False,
        )

        if response.status == HTTPStatus.ACCEPTED:
            response_data = json.loads(response.data)
            rq_id = response_data.get("rq_id")
            current_app.logger.info(f"Upload started for task {task_id}, request ID: {rq_id}")

            max_attempts = 300
            for _ in range(max_attempts):
                request_details, _ = requests_api.retrieve(rq_id)
                status = request_details.status.value
                message = request_details.message

                if status == 'finished':
                    current_app.logger.info(f"Images uploaded successfully to task {task_id}")
                    return
                if status == 'failed':
                    raise Exception(f"Image upload failed for task {task_id}: {message}")

                time.sleep(1)

            raise Exception(f"Image upload timed out for task {task_id}")

        if response.status == HTTPStatus.CREATED:
            current_app.logger.info(f"Images uploaded immediately to task {task_id}")
            return

        response_body = None
        try:
            raw = response.data
            if isinstance(raw, (bytes, bytearray)):
                response_body = raw.decode("utf-8", errors="replace")
            else:
                response_body = str(raw)
        except Exception:
            response_body = "<unable to decode response body>"

        current_app.logger.error(
            "Unexpected status during image upload for task %s: %s body=%s",
            task_id,
            response.status,
            response_body,
        )
        raise Exception(
            f"Unexpected status during image upload for task {task_id}: {response.status}; "
            f"body={response_body}"
        )

    def _upload_annotations_to_task(self, tasks_api, task_id: int, annotation_format: str, zip_buffer):
        zip_buffer.seek(0)
        zip_buffer.name = "annotations.zip"
        annotation_file_request = AnnotationFileRequest(annotation_file=zip_buffer)

        tasks_api.create_annotations(
            id=task_id,
            format=annotation_format,
            annotation_file_request=annotation_file_request,
            _content_type="multipart/form-data",
        )
        current_app.logger.info(f"Uploaded annotations to task {task_id}")

    def _list_entities(self, api_list_method, **kwargs):
        try:
            data, _ = api_list_method(page_size=200, **kwargs)
        except TypeError:
            data, _ = api_list_method(**kwargs)

        results = getattr(data, "results", None)
        if results is None:
            return []
        return list(results)

    def _ensure_project(self, projects_api, project_name: str, labels: List[Dict[str, str]]):
        projects = self._list_entities(projects_api.list)
        for project in projects:
            if getattr(project, "name", None) != project_name:
                continue
            return getattr(project, "id", None)

        spec = {
            "name": project_name,
            "labels": labels,
        }

        try:
            project_data, _ = projects_api.create(spec)
            current_app.logger.info(f"Created CVAT project '{project_name}'")
            return project_data.id
        except exceptions.ApiException as e:
            current_app.logger.error(f"Failed to create project '{project_name}': {e}")
            raise

    def _create_task(self, tasks_api, task_name: str, project_id: int):
        task_spec = {
            "name": task_name,
            "project_id": project_id,
            "segment_size": self.task_segment_size,
            "overlap": self.task_overlap,
        }

        try:
            task_data, _ = tasks_api.create(task_spec)
            current_app.logger.info(f"Created CVAT task '{task_name}'")
            return task_data.id
        except exceptions.ApiException as e:
            current_app.logger.error(f"Failed to create task '{task_name}': {e}")
            raise
