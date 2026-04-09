import io
import mimetypes

from flask import Blueprint, Response, request
from PIL import Image
from db import get_fs
from bson.objectid import ObjectId
from utils.security import jwt_required

files_bp = Blueprint('files', __name__)

@files_bp.route('/<file_id>')
@jwt_required
def get_gridfs_file(current_user_id, file_id):
    fs = get_fs()
    try:
        gridfs_file = fs.get(ObjectId(file_id))

        file_bytes = gridfs_file.read()
        content_type = mimetypes.guess_type(gridfs_file.filename)[0] or 'application/octet-stream'

        # Optional preview mode converts TIFF to PNG for browser rendering while
        # preserving original TIFF storage/export behavior.
        preview = request.args.get('preview', '').lower() in {'1', 'true', 'yes'}
        if preview and content_type in {'image/tiff', 'image/x-tiff'}:
            try:
                with Image.open(io.BytesIO(file_bytes)) as img:
                    png_buffer = io.BytesIO()
                    img.convert('RGB').save(png_buffer, format='PNG')
                    return Response(png_buffer.getvalue(), mimetype='image/png')
            except Exception:
                # Fall back to original bytes if conversion fails.
                pass

        return Response(file_bytes, mimetype=content_type)
    except Exception as e:
        return Response(f"Error retrieving file: {e}", status=404)