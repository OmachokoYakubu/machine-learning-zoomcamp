# Module 09: Serverless Deep Learning (Homework 9)

**Course Portal Form:** [ML Zoomcamp 2026 — Homework 9](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw09)  
**Frozen Model & Sample Assets ([`asset_manifest.json`](./asset_manifest.json)):**
- `hair_classifier_v1.onnx` (`SHA-256: 2b1adcb51745b73609ac7efebf3b6199483a931ed6dfe35ab925978f4357c2d8`)
- `hair_classifier_v1.onnx.data` (`SHA-256: 6ba88582d6098a535f918d9a56ad23800f919ad7bd5aad67e5b2bb3e289e5a7e`)
- `sample.jpeg` (`SHA-256: 6b3ae4003b5b6d54b51ee4d5fc5f183126bb1be0bf7066e5a846785fdcbfd2f5`, `1024x1024` RGB JPEG)

---

## 1. Verified Homework 9 Solutions

| # | Question | Raw Output / Evidence | Submitted Answer |
| :---: | :--- | :--- | :--- |
| **Q1** | **ONNX Output Node Name** | `session.get_outputs()[0].name` (`shape=['s77', 1]`) | **`output`** |
| **Q2** | **Target Size in `prepare_image`** | `image.resize((200, 200), Image.Resampling.BILINEAR)` | **`200x200`** |
| **Q3** | **First R-Channel Value (`tensor[0, 0, 0, 0]`)** | `-1.05616927` (rounded to 3dp, tol `±0.01`) | **`-1.056`** |
| **Q4** | **Local ONNX Inference Probability** | `0.72769666` (rounded to 3dp, tol `±0.02`) | **`0.728`** |
| **Q5** | **Lambda Dockerfile Base Image** | `FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4...` | **`public.ecr.aws/lambda/python:3.13`** |
| **Q6** | **Containerized Lambda `straight_probability`** | `{"straight_probability": 0.727697, "straight": true}` (3dp, tol `±0.02`) | **`0.728`** |

---

## 2. Reproducing Locally & in Docker

```bash
# 1. Download and verify frozen assets
PREFIX="https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
curl -fL -o hair_classifier_v1.onnx.data "${PREFIX}/hair_classifier_v1.onnx.data"
curl -fL -o hair_classifier_v1.onnx "${PREFIX}/hair_classifier_v1.onnx"
curl -fL -o sample.jpeg "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
sha256sum hair_classifier_v1.onnx hair_classifier_v1.onnx.data sample.jpeg

# 2. Verify locally with uv (CPU ONNX Runtime 1.23.2)
uv run --python 3.11 --with-requirements requirements.txt python homework_9.py
uv run --python 3.11 --with-requirements requirements.txt python smoke_test.py

# 3. Build and invoke the AWS Lambda container locally
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

