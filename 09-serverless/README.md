# Homework 9: Serverless Deep Learning

Course: [Machine Learning Zoomcamp (2026 Cohort)](https://courses.datatalks.club/ml-zoomcamp-2026)  
Module: **09 - Serverless Deep Learning**

---

## Overview

In this homework, we package the Straight vs Curly Hair classifier (`hair_classifier_v1.onnx`) behind an AWS Lambda-compatible Python 3.13 handler using ONNX Runtime (`CPUExecutionProvider`), verify preprocessing and local inference, and run the Lambda container locally to confirm identical predictions.

---

## Reference Assets & Checksums

Downloaded and verified against `asset_manifest.json`:

- `hair_classifier_v1.onnx` (`2b1adcb51745b73609ac7efebf3b6199483a931ed6dfe35ab925978f4357c2d8`)
- `hair_classifier_v1.onnx.data` (`6ba88582d6098a535f918d9a56ad23800f919ad7bd5aad67e5b2bb3e289e5a7e`)
- `sample.jpeg` (`6b3ae4003b5b6d54b51ee4d5fc5f183126bb1be0bf7066e5a846785fdcbfd2f5`)

---

## Homework Questions & Verified Answers

### Question 1: Output name
- **Answer**: `output`
- **Verification**: `session.get_inputs()` -> `[('input', ['s77', 3, 200, 200], 'tensor(float)')]`, `session.get_outputs()` -> `[('output', ['s77', 1], 'tensor(float)')]`.

### Question 2: Target size
- **Answer**: `200x200`
- **Verification**: `prepare_image` resizes to `(200, 200)` with `Image.Resampling.BILINEAR`.

### Question 3: First normalized R value
- **Answer**: `-1.056`
- **Verification**: `tensor[0, 0, 0, 0] = -1.0561692714691162` -> `-1.056`.

### Question 4: Local inference probability
- **Answer**: `0.728`
- **Verification**: `smoke_test.py` and direct ONNX Runtime CPU inference returned `0.7276966571807861` (`straight_probability: 0.727697`, `straight: True`).

### Question 5: Lambda base image
- **Answer**: `public.ecr.aws/lambda/python:3.13`
- **Verification**: Declared on line 1 of `Dockerfile`.

### Question 6: Container inference probability
- **Answer**: `0.728`
- **Verification**: Invoking `http://localhost:9000/2015-03-31/functions/function/invocations` on the built `mlzoomcamp-2026-serverless` container returned `{"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": "{\"straight_probability\": 0.727697, \"straight\": true}"}`.

### Question 7: Practical takeaway
- Replacing the heavy PyTorch training stack with ONNX Runtime inside an AWS Lambda container image while keeping preprocessing parameters (resize interpolation, RGB channel order, ImageNet normalization) identical ensures deterministic parity between local tests and containerized serverless inference.

---

## Local Verification Commands

```bash
python smoke_test.py

docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
curl -s -XPOST "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -H "Content-Type: application/json" \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```
