---
title: AI Visual Assistant
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: "3.10.13"
models:
  - Qwen/Qwen3-VL-2B-Instruct
pinned: false
---

# AI Visual Assistant

An educational, multilingual visual-assistance prototype built with Gradio and Qwen3-VL-2B-Instruct. The interface supports Persian (Dari/Persian), English, and French. It includes image understanding, document/text reading, voice interaction, currency recognition, object localization, hazard-scanning, and basic route-planning functions.

## Live demonstration

The project demonstration is hosted at:

https://zahravisual2026-ai-visual-assistant-for-blinds.hf.space/

This source package is provided for reviewing and reproducing the application. The live demo and this source archive are separate: uploading this ZIP is not required for the hosted demo to operate.

## Main files

- `app.py` — application interface, model integration, image and voice workflows, and route-planning logic.
- `requirements.txt` — Python dependencies.
- `packages.txt` — system packages used by OCR and media processing.
- `README.md` — project and deployment information.
- `DEPLOYMENT_FA.md` — optional deployment notes in Persian.

## Technology

- Python and Gradio
- Qwen/Qwen3-VL-2B-Instruct for vision-language tasks
- Whisper (when available) for speech transcription
- Edge TTS for speech output
- Tesseract OCR for text extraction
- OpenStreetMap/Nominatim and Valhalla for basic place and route information

## Run / deploy

For a Hugging Face Space, create or open a Gradio Space and place these files in the repository root (do not upload the ZIP as a single file). Select compatible GPU hardware for model inference. Build behavior, hardware availability, quotas, and dependency compatibility depend on the Space configuration and may change. Check the Space build and runtime logs after deployment.

## Important limitations and safety

This is an educational prototype, not a certified accessibility, medical, hazard-detection, or mobility device. AI-generated descriptions, text, banknote interpretations, and route suggestions can be inaccurate. Hazard scanning is experimental and must not replace a white cane, guide, traffic awareness, or independent safety checks. Video scanning samples recorded frames; it is not continuous real-time hazard detection. Route planning is basic and does not guarantee step-free, accessible, or safe paths. External mapping services may be unavailable or rate-limited.

Do not upload sensitive identity, financial, or medical documents to a public demonstration. The application does not provide permanent user accounts or a persistent personal history. Voice output and some external services require an internet connection.
