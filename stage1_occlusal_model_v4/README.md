# Stage 1 Occlusal Tooth Segmentation

Independent AWS Lambda container for tooth instance segmentation on 1024 x 1024 occlusal
images. The model runs on CPU, is loaded once when the Lambda execution
environment starts, and is reused by warm requests.

## Model

```text
model id:          stage1_occlusal_model_v4
adapter:           stage1_occlusal_model_v4_aws
architecture:      yolo26l-seg
task:              segment
device:            cpu
training imgsz:    1024
training rect:     false
mask_ratio:        4
```

V4 was fine-tuned on corrected annotations.

The checkpoint is stored at:

```text
model_assets/checkpoints/checkpoint.pt
```

Its expected SHA-256 is:

```text
05CACA3C9DD477C2DE2A3DCC1D8734F2DA4FC4F3F3B5EAF198FF8ACCA5218452
```

During Docker build, the checkpoint SHA-256 is verified against
`model_info.json`. At cold start, the runtime verifies:

1. The checkpoint task is `segment`.
2. `model.names` exactly matches the following class map:

```text
0  molar
1  premolar
2  canine
3  upper_central_incisor
4  upper_lateral_incisor
5  lower_incisor
```

A substituted or incompatible checkpoint fails during runtime initialization
instead of silently changing the response API.

## Expected Image

The expected Stage 1 input size is:

```text
width:  1024 px
height: 1024 px
```

The PNG should use the same occlusal rendering convention and orientation as
the training dataset. A different image size emits an
`input_size_mismatch` warning but does not stop inference. Ultralytics
resizes or pads the image according to the pinned inference settings, and the
returned instance-mask is restored to the original input dimensions.

The expected left-to-right FDI order is recorded in `model_info.json`:

```text
upper: 18 17 16 15 14 13 12 11 | 21 22 23 24 25 26 27 28
lower: 48 47 46 45 44 43 42 41 | 31 32 33 34 35 36 37 38
```

This metadata documents render orientation only. The Lambda does not assign
FDI numbers.

## Request

The Lambda handler accepts a JSON object. The only required field is:

```json
{
  "image_png_b64": "<base64-encoded PNG bytes>"
}
```

Client contract errors return `ClientInputError`. Internal runtime/configuration
failures are logged as `server_error` and return a generic `ServerError`
without exposing internal paths or checkpoint details.

Image requirements:

- valid base64;
- decoded bytes must contain one valid PNG image;

Additional fields are opaque to the model and are copied into
`response.request`. For example:

```json
{
  "image_png_b64": "<base64-encoded PNG bytes>",
  "case_id": "demo-case-001",
  "jaw": "lower",
  "metadata": {
    "source": "local-test"
  },
  "future_field": "preserved"
}
```

`jaw` is optional and is not used by the segmentation model. Unknown fields
are accepted. `image_png_b64` is intentionally omitted from the response.

## Response

Successful response:

```json
{
  "schema_version": 1,
  "request": {
    "case_id": "demo-case-001",
    "jaw": "lower",
    "metadata": {
      "source": "local-test"
    },
    "future_field": "preserved"
  },
  "model": {
    "id": "stage1_occlusal_model_v4",
    "adapter": "stage1_occlusal_model_v4_aws"
  },
  "prediction": {
    "instance_mask_png_b64": "<base64 PNG>",
    "mask_encoding": {
      "background": [0, 0, 0]
    },
    "instances": [
      {
        "instance_id": 1,
        "color": [230, 25, 75],
        "class_id": 0,
        "class_name": "molar",
        "confidence": 0.97
      }
    ]
  }
}
```

The decoded mask is an RGB PNG. A pixel equal to
`mask_encoding.background` is background. Every other pixel belongs to the
single `instances[]` record whose `color` array exactly equals that pixel's
`[R, G, B]` value. The color encodes the production instance ID; it does not
encode tooth class or FDI. Consumers must read class information from the
matched JSON record.

An empty prediction is valid:

- `instances` is empty;
- the returned PNG is black;
- its dimensions equal the input image dimensions.

The response does not contain overlays, bounding boxes, polygons, raw masks,
or FDI assignment.

## Processing

The request remains in memory:

```text
base64 JSON field
-> PNG BytesIO
-> PIL image
-> preprocessing
-> Ultralytics prediction
-> instance postprocessing
-> RGB PNG BytesIO
-> base64 response field
```

No temporary input or output directory is created.

### Preprocessing

The pinned configuration is in
`model_assets/config/inference_config.json`:

- grayscale images are replicated to three RGB channels;
- RGBA alpha is discarded;
- `normalize.enabled = auto`;
- uint8 images remain unchanged;
- non-uint8 images use percentile normalization with range `0..100`;
- background value `0` is excluded while estimating the normalization range.

### Inference

Key pinned settings:

```text
imgsz:          1024
rect:           true
retina_masks:   true
conf:           0.20
iou:            0.7
agnostic_nms:   false
```

Request fields cannot override these settings.

### Instance Filtering

Production postprocessing:

1. Remove empty masks.
2. Apply class-agnostic mask NMS at IoU `>= 0.8`.
3. Resolve overlaps by confidence.
4. Remove an instance if fewer than 1024 visible pixels remain or if less than
   1 percent of its original mask remains visible.
5. Rebuild the winner mask after filtering.
6. Assign continuous instance IDs from left to right.

This prevents one-pixel remnants and unstable JSON/color mappings while
retaining ordinary adjacent teeth.

## Logging

Logs are structured JSON records. Main events:

```text
model_loaded
request_start
image_decoded
image_preprocessed
input_size_mismatch
inference_start
request_done
client_input_error
server_error
```

`request_done` includes total duration, YOLO detection count, final instance
count, stage timings, effective thresholds, and per-instance areas. These fields
are log-only and do not change the Lambda response:

```json
{
  "event": "request_done",
  "request_id": "...",
  "model_id": "stage1_occlusal_model_v4",
  "elapsed_ms_total": 240,
  "yolo_detections_count": 2,
  "instances_count": 1,
  "thresholds": {
    "conf": 0.20,
    "instance_filter_enabled": true,
    "mask_nms_iou": 0.8,
    "min_visible_pixels": 1024,
    "min_retained_fraction": 0.01
  },
  "instances": [
    {
      "instance_id": 1,
      "class_name": "molar",
      "confidence": 0.4521,
      "original_pixels": 2100,
      "visible_pixels_at_filter": 1450,
      "output_pixels": 2100
    }
  ],
  "filtered": [
    {
      "class_name": "molar",
      "confidence": 0.7,
      "original_pixels": 700,
      "visible_pixels_at_filter": 700,
      "reason": "min_visible_pixels"
    }
  ],
  "stages": {
    "input_prep_ms": 18,
    "preprocessing_ms": 12,
    "model_predict_ms": 181,
    "postprocessing_ms": 29
  }
}
```

Area definitions:

- `original_pixels`: binary mask area after resizing to the input image size,
  before mask-NMS and overlap resolution, not the internal YOLO mask resolution.
- `visible_pixels_at_filter`: area in the initial overlap-resolved winner map,
  before visibility and area-based exclusions.
- `output_pixels`: final instance area in the output PNG after rebuilding.

YOLO provides independent instance masks, which can overlap. Our class-agnostic
mask-NMS removes duplicate candidates as whole instances. Our winner map then
assigns shared pixels to the higher-confidence candidate. The minimum-area and
retained-fraction checks also remove whole instances, not connected components.
The production minimum here is `1024 px`; the retained fraction is `0.01`.

Each excluded candidate has exactly one reason, using the first applicable
condition in this order:

| Reason | Meaning |
| --- | --- |
| `empty_mask` | The binary mask at input resolution has no pixels. |
| `mask_nms` | Our mask-NMS suppressed the candidate at the configured mask IoU threshold. |
| `fully_occluded` | The candidate received zero pixels in the initial winner map. |
| `min_visible_pixels` | Initial visible area is below the configured minimum. |
| `min_retained_fraction` | Initial visible area divided by original area is below the configured fraction. |

The map is rebuilt using survivors only. A survivor's final area can increase,
as in the example, but excluded candidates are never restored, even if the
candidate covering them is also excluded. Area checks are not repeated after
rebuilding.

With `instance_filter.enabled=false`, mask-NMS and both area thresholds are
inactive; empty and fully occluded masks are still excluded and logged.

Filtered entries follow the original YOLO candidate order; retained entries
follow final instance IDs. For `empty_mask` and `mask_nms`,
`visible_pixels_at_filter` is absent because no winner-map area was evaluated.
The `filtered` field is omitted when nothing was excluded. Thus no YOLO
candidates gives `instances: []` without `filtered`, whereas removing all
candidates gives `instances: []` with their reasons in `filtered`.

`yolo_detections_count = len(instances) + len(filtered)`, treating an absent
`filtered` as an empty list. Candidates removed inside Ultralytics are not
included in this diagnostic. Confidence is rounded to four decimal places in
these logs only. Existing request ID/context handling is unchanged.

Bounding boxes, colors, base64 payloads, images, and masks are not included in
the new instance diagnostics. No additional per-instance log events are emitted.

## Build And Run Locally

Run commands from the repository root.

The image uses Python 3.12 on the AWS Lambda `linux/amd64` base.
`requirements.txt` pins runtime dependencies, `requirements-torch.txt` selects
CPU Torch and torchvision, and `requirements-ultralytics.txt` pins Ultralytics.
The full transitive dependency tree is not locked. The Docker build verifies
package versions and CPU-only execution, checks the checkpoint SHA-256, fully
loads the local model with Ultralytics in offline mode, and writes the actual
installed dependency set to `/var/task/image-freeze.txt`. This diagnostic
snapshot documents the built image; it is not a dependency lock file.

After a fresh clone, run `git lfs pull` before building so
`model_assets/checkpoints/checkpoint.pt` contains the model rather than an LFS
pointer.

Build for the AWS Lambda x86_64 runtime:

```powershell
docker build --platform linux/amd64 `
  -t stage1-occlusal-model-v4:local `
  ml-ios-segmentation/stage1_occlusal_model_v4
```

Start the Lambda Runtime Interface Emulator:

```powershell
docker run --rm --name stage1-occlusal-model-v4 `
  -p 9000:8080 `
  stage1-occlusal-model-v4:local
```

Inspect the exact dependency set stored in the image:

```bash
docker run --rm --entrypoint cat \
  stage1-occlusal-model-v4:local \
  /var/task/image-freeze.txt
```

Invoke it from another PowerShell terminal:

```powershell
curl.exe -X POST `
  "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  --data-binary "@D:\path\to\request.json" `
  -o "D:\path\to\response.json"
```

The first request includes model initialization. Later requests to the same
container reuse the loaded model.

## Directory Layout

```text
stage1_occlusal_model_v4/
  __init__.py
  _defaults.py
  lambda_handler.py
  schemas.py
  service.py
  runtime/
    input_io.py
    image_io.py
    model_loader.py
    output.py
    predictor.py
  model_assets/
    checkpoints/checkpoint.pt
    config/inference_config.json
    model_info.json
    predict_instance_palette.json
  Dockerfile
  requirements.txt
  requirements-torch.txt
  requirements-ultralytics.txt
  README.md
```
