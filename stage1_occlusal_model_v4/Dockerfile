FROM public.ecr.aws/lambda/python:3.12

ENV YOLO_CONFIG_DIR=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    YOLO_VERBOSE=False \
    YOLO_OFFLINE=True

COPY requirements.txt requirements-torch.txt requirements-ultralytics.txt /tmp/build/

RUN python -m pip install --no-cache-dir -r /tmp/build/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/build/requirements-torch.txt && \
    python -m pip check
# Ultralytics declares opencv-python, while the image intentionally uses
# opencv-python-headless. Install it without dependencies and validate imports below.
RUN python -m pip install --no-cache-dir --no-deps -r /tmp/build/requirements-ultralytics.txt && \
    python -c "import cv2, importlib.metadata as m, numpy, PIL, sys, torch, ultralytics; assert sys.version_info[:2] == (3, 12); assert torch.__version__ == '2.6.0+cpu'; assert m.version('torchvision') == '0.21.0+cpu'; assert torch.version.cuda is None; assert ultralytics.__version__ == '8.4.89'; assert m.version('ultralytics-thop') == '2.0.20'; assert numpy.__version__ == '2.2.6'; assert PIL.__version__ == '12.1.1'; assert cv2.__version__ == '4.12.0'; assert m.version('opencv-python-headless') == '4.12.0.88'; assert not any(d.metadata.get('Name', '').lower() == 'opencv-python' for d in m.distributions())"

COPY __init__.py _defaults.py schemas.py service.py lambda_handler.py \
    ${LAMBDA_TASK_ROOT}/stage1_occlusal_model_v4/
COPY runtime/ ${LAMBDA_TASK_ROOT}/stage1_occlusal_model_v4/runtime/
COPY model_assets/ ${LAMBDA_TASK_ROOT}/model_assets/

ENV MODEL_ASSETS_ROOT=${LAMBDA_TASK_ROOT}/model_assets

RUN python -c "import hashlib, json, pathlib; root = pathlib.Path('${LAMBDA_TASK_ROOT}/model_assets'); checkpoint = root / 'checkpoints/checkpoint.pt'; info = json.loads((root / 'model_info.json').read_text(encoding='utf-8')); assert checkpoint.stat().st_size > 1024 * 1024, 'checkpoint.pt appears to be a Git LFS pointer; run git lfs pull before docker build'; actual = hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest().upper(); expected = str(info['sha256']).upper(); assert actual == expected, 'checkpoint SHA-256 mismatch; run git lfs pull or update model_info.json'"
RUN python -c "from stage1_occlusal_model_v4.runtime.model_loader import get_runtime; import torch; r = get_runtime(); assert r.device == 'cpu'; assert torch.version.cuda is None; assert next(r.model.model.parameters()).device.type == 'cpu'"
RUN python -m pip freeze --all > ${LAMBDA_TASK_ROOT}/image-freeze.txt

CMD ["stage1_occlusal_model_v4.lambda_handler.handler"]
