# ML IOS Segmentation Releases

This repository contains eight independent AWS Lambda container releases:

- `stage1_occlusal_model_v1`
- `stage2_cylindrical_model_v1`
- `stage1_occlusal_model_v2`
- `stage2_cylindrical_model_v2`
- `stage1_occlusal_model_v3`
- `stage1_occlusal_model_v4`
- `stage2_cylindrical_v3_gray`
- `stage2_cylindrical_v3_color`

Some training annotations for the V2 and V3 models are incomplete or incorrect.
Stage 1 V3 uses seven training views per jaw: a base view at `phi=0, theta=0`
and six views at `phi=15` in 60-degree azimuth increments. Stage 1 V4 was
fine-tuned on corrected annotations. It uses `conf=0.20` and a minimum visible
instance area of 1024 pixels after overlap resolution.

Stage 2 V3 has two variants for 1280 x 320 cylindrical renders. The default
grayscale variant requires 800 visible pixels after overlap resolution.
Select the RGB variant explicitly for color inputs; its minimum is 32 pixels.

Each release contains its own code, checkpoint, inference configuration,
dependency files, and Dockerfile.

## Runtime Dependencies

All images use:

- Python 3.12 on the AWS Lambda Amazon Linux 2023 base image;
- exact runtime dependencies in `requirements.txt`;
- CPU Torch and torchvision in `requirements-torch.txt`;
- Ultralytics and ultralytics-thop in `requirements-ultralytics.txt`.

Direct and compatibility-critical versions are pinned. The complete transitive
dependency tree is not locked, so rebuilding later can resolve newer compatible
transitive packages. The Docker build checks versions and CPU-only execution,
verifies the checkpoint SHA-256, and fully loads the model with Ultralytics in
offline mode. At runtime the loader requires the SHA-256 metadata field; the
file digest is verified during the image build.

Do not add an unpinned `pip --upgrade`. Updating the base image or any
requirements file requires rebuilding and smoke-testing all images.

## Adding a new model variant

1. Create the directory at the repo root with its own code and `model_assets/`.
2. Add its `checkpoint.pt` to `.gitattributes` for Git LFS.
3. Add an entry to `models.yaml` with `variant`, `type`, `name`, `description`.
4. To make it the default, change `default_by_type`.
5. Mark the old variant `deprecated: true` and leave it deployed for rollback.

## A note on the variant names

`stage1_occlusal_model_v2` and friends still spell out a stage. That is history:
`type` replaced `stage`, but a variant name is also its directory, its ECR
repository and its Lambda function name, so renaming one is a migration rather
than an edit. New variants need not follow the pattern.

# License

The source code in this repository is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`). The full text is in [LICENSE](LICENSE).
