"""AI Visual Assistant — Hugging Face Spaces adaptation (Gradio + Qwen3-VL).

Derived from the supplied Google Colab notebook. All inference requires a GPU.
For ZeroGPU choose the ZeroGPU hardware flavor before building this Space.
This is a demonstration prototype, not a certified mobility or medical device.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

# ZeroGPU must patch torch before any CUDA-touching import.
os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")
import spaces
import torch
import gradio as gr
import requests
import edge_tts
import pytesseract
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

try:
    import whisper
except ImportError:
    whisper = None

TITLE = os.getenv("APP_TITLE", "AI Visual Assistant")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-VL-2B-Instruct")
OUTPUTS = {"Persian": "فارسی (دری/فارسی)", "English": "English", "French": "Français"}
RULES = {
    "Persian": "Write only in natural Persian, using Persian script.",
    "English": "Write only in English.",
    "French": "Réponds uniquement en français.",
}
VOICES = {"Persian": "fa-IR-DilaraNeural", "English": "en-US-AriaNeural", "French": "fr-FR-DeniseNeural"}
WHISPER_LANGS = {"Persian": "fa", "English": "en", "French": "fr"}

# Load once at module scope (mandatory for ZeroGPU's efficient CUDA weight handling).
# A dedicated GPU Space also uses this same code. Do NOT load inside @spaces.GPU.
# ZeroGPU exposes no CUDA device at import time, so detect it via its env flag.
DEVICE = "cuda" if os.getenv("SPACES_ZERO_GPU") or torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(
    MODEL_ID, min_pixels=224 * 224, max_pixels=1024 * 1024
)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16,
    low_cpu_mem_usage=True, attn_implementation="sdpa"
).to(DEVICE)
model.eval()

_whisper_model = None
_whisper_lock = threading.Lock()
_nominatim_lock = threading.Lock()
_nominatim_last = 0.0


def _as_image(image):
    if image is None:
        raise ValueError("Please upload an image or use the camera.")
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1280, 1280))
    return image


def _qwen(prompt: str, image: Image.Image | None = None, max_tokens: int = 280) -> str:
    """Run the original Qwen3-VL model using its documented multimodal processor API."""
    content = ([{"type": "image", "image": image}] if image is not None else []) + [
        {"type": "text", "text": prompt}
    ]
    messages = [{"role": "user", "content": content}]
    # Qwen3-VL's multimodal chat-template processes both text and PIL images.
    # Using tokenize=False followed by manual images risks dropping image metadata.
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(DEVICE)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.06,
        )
    result = processor.batch_decode(
        output[:, inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    if not result:
        raise RuntimeError("The vision model returned no response.")
    return result


def _speech_to_text(audio_path: str | None, language: str) -> str:
    if not audio_path:
        return ""
    global _whisper_model
    if whisper is None:
        raise RuntimeError("Whisper is not installed; voice input is unavailable.")
    with _whisper_lock:
        if _whisper_model is None:
            _whisper_model = whisper.load_model("tiny", device="cpu")
        result = _whisper_model.transcribe(audio_path, fp16=False,
                     language=WHISPER_LANGS.get(language))
    return (result.get("text") or "").strip()


def _tts(text: str, language: str) -> str | None:
    """Speech is optional; a TTS outage must never discard the text result."""
    if not text:
        return None
    # Edge voices are an external online service, not suitable for an offline app.
    # Use a unique temporary file per interaction; Gradio copies it into its own cache.
    with tempfile.NamedTemporaryFile(prefix="visual_assistant_", suffix=".mp3", delete=False) as f:
        path = f.name
    try:
        async def speak():
            await edge_tts.Communicate(text[:4000], VOICES[language], rate="-5%").save(path)
        asyncio.run(speak())
        return path if os.path.getsize(path) > 100 else None
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        return None


def _ocr(image: Image.Image) -> str:
    try:
        gray = ImageOps.autocontrast(image.convert("L"))
        return pytesseract.image_to_string(gray, lang="fas+eng+fra", config="--psm 11").strip()
    except Exception:
        return ""


def _prompt(feature: str, lang: str, question: str, prior_report: str = "") -> str:
    prompts = {
        "1": "Describe the scene for a blind or low-vision user. Give layout from left to right and near to far, important objects and approximate positions, relevant visible text, and uncertainty. Never infer identity or exact distances.",
        "2": "Read and explain this document faithfully. Preserve names, dates, quantities, warnings and medicine details as shown. Mark illegible fields [unclear]. Never invent unreadable details.",
        "3": "Transcribe ALL visible text faithfully in its original order and script. Preserve numbers. Mark unreadable parts [unclear]. If no readable text exists, say so. If an output language is requested, provide a faithful translation afterward.",
        "4": "Answer the user's question about the image clearly for a blind or low-vision person. Describe approximate visible positions and avoid claiming exact distance or reachability.",
        "5": "Inspect visible banknotes or coins. Identify currency, country and denomination only when visible evidence supports it. List visible clues. Do not guess; do not determine authenticity.",
        "6": "Find the requested object in the image. Explain whether it appears and its approximate position (left/right/center, top/bottom, foreground/background) relative to nearby objects. Do not guess physical distance or reachability.",
        "7": "Identify potential hazards visible in this image: traffic, stairs, edges, holes, obstacles, cables, fire, smoke, dangerous objects and uncertain areas. State approximate positions and visual evidence. Never guarantee safety or tell someone to proceed.",
        "follow-up": "Answer a follow-up about the SAME banknote image, using only visual evidence. Never authenticate a banknote.",
    }
    task = prompts[feature]
    if prior_report:
        task += f"\nPrior visual report: {prior_report[:1400]}"
    if question:
        task += f"\nUser request: {question[:700]}"
    task += f"\nOutput language: {lang}. {RULES[lang]} State uncertainty rather than guessing."
    return task


@spaces.GPU(duration=60)
def analyze_image(feature, image, question_text, question_audio, input_lang,
                  output_lang, last_context):
    """Same registered GPU handler powers all seven original vision features."""
    try:
        image = _as_image(image)
        request_text = (question_text or "").strip()
        if question_audio:
            spoken = _speech_to_text(question_audio, input_lang)
            if spoken:
                request_text = f"{request_text}\nSpoken request: {spoken}".strip()
        if feature == "4" and not request_text:
            return "Please record a question or enter a question.", None, last_context
        if feature == "6" and not request_text:
            return "Say or type the name of the object to find.", None, last_context
        prior = (last_context or {}).get("report", "") if feature == "follow-up" else ""
        if feature == "follow-up" and not prior:
            return "First identify the banknote in Feature 5.", None, last_context
        prompt = _prompt(str(feature), output_lang, request_text, prior)
        if feature == "2":
            raw = _ocr(image)
            if raw:
                prompt += "\nSupporting OCR transcription (may be wrong):\n" + raw[:5000]
        result = _qwen(prompt, image, max_tokens=380 if feature in {"2", "3", "7"} else 280)
        audio = _tts(result, output_lang)
        context = {"report": result, "image": image} if feature in {"5", "follow-up"} else None
        return result, audio, context
    except Exception as exc:
        return f"Processing error: {type(exc).__name__}: {exc}", None, last_context


@spaces.GPU(duration=60)
def follow_banknote(previous, question_text, question_audio, input_lang, output_lang):
    if not previous or previous.get("image") is None:
        return "First identify a banknote in Feature 5.", None, previous
    return analyze_banknote_follow(previous, question_text, question_audio, input_lang, output_lang)


def analyze_banknote_follow(previous, question_text, question_audio, input_lang, output_lang):
    try:
        image = previous["image"]
        question = (question_text or "").strip()
        if question_audio:
            question = (question + " " + _speech_to_text(question_audio, input_lang)).strip()
        if not question:
            return "Please ask a follow-up question.", None, previous
        report = _qwen(_prompt("follow-up", output_lang, question, previous.get("report", "")), image)
        return report, _tts(report, output_lang), {"report": report, "image": image}
    except Exception as exc:
        return f"Follow-up error: {exc}", None, previous


@spaces.GPU(duration=70)
def analyze_clip(video_file, output_lang):
    """Sample only two frames from a recorded clip. NOT real-time hazard detection."""
    if not video_file:
        return "Record or upload a short video first.", None
    try:
        with tempfile.TemporaryDirectory(prefix="visual_scan_") as d:
            filename = os.path.join(d, "frame_%02d.jpg")
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-i", str(video_file), "-vf",
                            "fps=1/2,scale='min(960,iw)':-2", "-frames:v", "2", filename],
                           capture_output=True, text=True, timeout=35, check=True)
            images = sorted(Path(d).glob("frame_*.jpg"))
            if not images:
                return "No image frames were extracted from the clip.", None
            descriptions = []
            for i, path in enumerate(images, 1):
                with Image.open(path) as src:
                    desc = _qwen(_prompt("7", output_lang, ""), _as_image(src), max_tokens=220)
                descriptions.append(f"Frame {i}: {desc}")
            answer = "\n\n".join(descriptions)
            return answer, _tts(answer, output_lang)
    except Exception as exc:
        return f"Video analysis error: {type(exc).__name__}: {exc}", None


def _distance_m(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    delta1, delta2 = math.radians(c - a), math.radians(d - b)
    h = math.sin(delta1/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(delta2/2)**2
    return 2 * 6371000.0 * math.asin(min(1, math.sqrt(h)))


def find_places(lat, lon, query, radius):
    global _nominatim_last
    try:
        lat, lon, radius = float(lat), float(lon), int(radius)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Latitude or longitude out of range.")
        if not (query or "").strip():
            raise ValueError("Enter a destination name.")
        dlat = radius / 111320.0
        dlon = radius / max(1000.0, 111320.0 * abs(math.cos(math.radians(lat))))
        viewbox = f"{lon-dlon},{lat+dlat},{lon+dlon},{lat-dlat}"
        repo_id = os.environ.get("SPACE_ID", "")
        # Nominatim public service should not be used as a high-volume backend.
        agent = f"AIVisualAssistantDemo/1.0 (https://huggingface.co/spaces/{repo_id})" if repo_id else "AIVisualAssistantDemo/1.0"
        with _nominatim_lock:
            pause = max(0.0, 1.2 - (time.monotonic() - _nominatim_last))
            if pause:
                time.sleep(pause)
            response = requests.get("https://nominatim.openstreetmap.org/search",
                    params={"q": query, "format": "jsonv2", "limit": 10, "viewbox": viewbox,
                            "bounded": 1, "addressdetails": 1},
                    headers={"User-Agent": agent}, timeout=25)
            _nominatim_last = time.monotonic()
        response.raise_for_status()
        items = []
        for row in response.json():
            y, x = float(row["lat"]), float(row["lon"])
            dist = _distance_m(lat, lon, y, x)
            if dist <= radius:
                items.append({"name": row.get("name") or row.get("display_name", "Place"),
                              "lat": y, "lon": x, "distance": dist,
                              "address": row.get("display_name", "")})
        items.sort(key=lambda r: r["distance"])
        choices = [(f"{row['name']} — {row['distance']:.0f} m", str(i))
                   for i, row in enumerate(items)]
        desc = "\n".join(f"{i+1}. {row['name']} ({row['distance']:.0f} m)\n{row['address']}"
                         for i, row in enumerate(items)) or "No matches found."
        return desc, gr.update(choices=choices, value="0" if choices else None), items
    except Exception as exc:
        return f"Place search error: {exc}", gr.update(choices=[], value=None), []


@spaces.GPU(duration=40)
def make_route(lat, lon, selected, candidates, output_lang):
    if not candidates or selected is None:
        return "Search for and select a destination first.", None, ""
    try:
        dest = candidates[int(selected)]
        lat, lon = float(lat), float(lon)
        map_url = "https://www.google.com/maps/dir/?" + urlencode({
            "api": "1", "origin": f"{lat},{lon}",
            "destination": f"{dest['lat']},{dest['lon']}", "travelmode": "walking"})
        data = {"locations": [{"lat": lat, "lon": lon},
                              {"lat": dest["lat"], "lon": dest["lon"]}],
                "costing": "pedestrian", "units": "kilometers",
                "language": "fr-FR" if output_lang == "French" else "en-US",
                "directions_type": "instructions"}
        response = requests.post("https://valhalla1.openstreetmap.de/route", json=data,
                                 headers={"User-Agent": "AIVisualAssistantDemo/1.0"}, timeout=40)
        response.raise_for_status()
        trip = response.json().get("trip", {})
        legs = trip.get("legs", [])
        if not legs:
            return "No walking route returned. Use the map link below.", None, map_url
        instructions = []
        for item in legs[0].get("maneuvers", []):
            if item.get("instruction"):
                instructions.append(str(item["instruction"]))
        route_text = "\n".join(f"{i+1}. {x}" for i, x in enumerate(instructions))
        if not route_text:
            return "No route steps returned. Use the map link below.", None, map_url
        if output_lang == "Persian":
            translated = _qwen("Translate the following walking route accurately into Persian, "
                    "preserving all numbers, street names and left/right turns exactly. "
                    "Return only the translated route:\n" + route_text, max_tokens=400)
            # Avoid speaking a potentially unsafe translation if step counts change.
            if re.findall(r"\d+", translated) != re.findall(r"\d+", route_text):
                return route_text + "\n\nTranslation numbers changed; use the original route.", None, map_url
            route_text = translated
        return route_text, _tts(route_text, output_lang if output_lang != "Persian" or
                              "Translation numbers changed" not in route_text else "English"), map_url
    except Exception as exc:
        return f"Routing service unavailable: {exc}. Use the map link if provided.", None, map_url if "map_url" in locals() else ""


CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
#brand {background: linear-gradient(110deg,#08476d,#077795); border-radius: 16px;
        color:white; padding: 20px; margin-bottom: 18px;}
#brand h1 {font-size: 2rem; margin:0; color:white;}
"""

# Chrome/Edge/Samsung fire beforeinstallprompt only on the top-level *.hf.space page,
# never inside the huggingface.co/spaces iframe; Safari/iOS never fire it.
INSTALL_HEAD = """
<script>
(() => {
  let deferred = null;
  window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); deferred = e; });
  window.addEventListener('appinstalled', () => { deferred = null; });
  window.aiVisualAssistantInstall = async () => {
    const live = document.getElementById('install-help');
    if (live) { live.setAttribute('aria-live', 'polite'); live.setAttribute('role', 'status'); }
    let framed = false;
    try { framed = window.self !== window.top; } catch (err) { framed = true; }
    // window.open must run synchronously inside the click to keep user activation.
    if (framed && !deferred) { window.open(location.origin + '/', '_blank', 'noopener'); }
    setTimeout(() => document.querySelectorAll('#install-help a').forEach((a) => { a.target = '_blank'; a.rel = 'noopener'; }), 400);
    await new Promise((r) => setTimeout(r, 50));
    const ua = navigator.userAgent;
    const ios = /iPad|iPhone|iPod/.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    const android = /Android/i.test(ua);
    if (window.matchMedia('(display-mode: standalone)').matches || navigator.standalone) {
      return 'The app is already installed and running as an app.';
    }
    if (deferred) {
      deferred.prompt();
      const choice = await deferred.userChoice;
      deferred = null;
      return choice.outcome === 'accepted'
        ? 'Installed. Open **AI Visual Assistant** from your home screen or app list.'
        : 'Installation cancelled. You can press Install App again at any time.';
    }
    if (framed) {
      return 'The app was opened on its own page in a new tab; press **Install App** there. If no tab opened, use this link: [' + location.origin + '](' + location.origin + '/).';
    }
    if (ios) {
      return '**iPhone / iPad:** in Safari (or Chrome/Edge on iOS 16.4+), tap the **Share** button, choose **Add to Home Screen**, then tap **Add**.';
    }
    if (android) {
      return '**Android:** in Chrome, open the **⋮** menu and choose **Install app** or **Add to Home screen**. In Samsung Internet: menu → **Add page to** → **Home screen**.';
    }
    return '**Computer:** in Chrome or Edge, use the install icon at the right of the address bar, or the browser menu → **Install AI Visual Assistant** (Edge: Apps → Install). In Safari on macOS: **File → Add to Dock**.';
  };
})();
</script>
"""

with gr.Blocks(title=TITLE, css=CSS, head=INSTALL_HEAD) as demo:
    gr.HTML(f"<div id='brand'><h1>{TITLE}</h1>" 
            "<p>Accessible visual assistance · فارسی | English | Français</p></div>")
    gr.Markdown("**Educational prototype.** AI image descriptions can be wrong. "
                "Hazard scanning is not a reliable navigation or safety aid. "
                "Never use it instead of a cane, guide or independent safety checks.")
    gr.Markdown("**AI engine:** Qwen3-VL-2B-Instruct (Qwen team). **App:** independent educational prototype built with Gradio.")
    with gr.Row():
        install_button = gr.Button("Install App", variant="secondary", elem_id="install-app", scale=0)
        install_help = gr.Markdown(elem_id="install-help")
    install_button.click(fn=None, inputs=None, outputs=install_help,
                         js="() => window.aiVisualAssistantInstall ? window.aiVisualAssistantInstall() : 'Use your browser menu to install or add this app to your home screen.'")

    with gr.Tabs():
        tabs = [
            ("1 · Image Description", "1", "Describe Image", "Optional instruction"),
            ("2 · Document Reader", "2", "Read Document", "Optional instruction"),
            ("3 · Smart Text Reader", "3", "Read Text", "Optional instruction"),
            ("4 · Voice Q&A", "4", "Answer Question", "Question (or record below)"),
            ("5 · Currency Recognition", "5", "Identify Currency", "Optional question"),
            ("6 · Object Localization", "6", "Find Object", "Which object? (or record below)"),
            ("7 · Hazard Detection", "7", "Inspect Hazards", "Optional safety question"),
        ]
        for label, code, action, question_label in tabs:
            with gr.Tab(label):
                pic = gr.Image(label="Photo / camera", sources=["upload", "webcam"], type="pil")
                with gr.Row():
                    il = gr.Dropdown(["Auto", "Persian", "English", "French"], value="Auto", label="Input audio language")
                    ol = gr.Dropdown(list(OUTPUTS), value="Persian", label="Answer language")
                question = gr.Textbox(label=question_label, placeholder="Type here or use the microphone", lines=2)
                voice = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Optional spoken question")
                button = gr.Button(action, variant="primary")
                answer = gr.Textbox(label="AI response", lines=7)
                spoken = gr.Audio(label="Spoken response", autoplay=False)
                context = gr.State(None)
                button.click(fn=analyze_image,
                             inputs=[gr.State(code), pic, question, voice, il, ol, context],
                             outputs=[answer, spoken, context])
                if code == "5":
                    gr.Markdown("**Follow-up about the same banknote**")
                    follow_text = gr.Textbox(label="Follow-up question")
                    follow_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Spoken follow-up")
                    follow_button = gr.Button("Ask Follow-up")
                    follow_answer = gr.Textbox(label="Follow-up answer", lines=4)
                    follow_spoken = gr.Audio(label="Spoken follow-up")
                    follow_button.click(fn=follow_banknote,
                            inputs=[context, follow_text, follow_audio, il, ol],
                            outputs=[follow_answer, follow_spoken, context])
                if code == "7":
                    gr.Markdown("**Recorded video scan.** Two frames are sampled after recording; not live warnings.")
                    clip = gr.Video(label="Record short clip", sources=["webcam", "upload"])
                    clip_button = gr.Button("Analyze short clip")
                    clip_answer = gr.Textbox(label="Frame analysis", lines=5)
                    clip_spoken = gr.Audio(label="Spoken frame report")
                    clip_button.click(fn=analyze_clip, inputs=[clip, ol], outputs=[clip_answer, clip_spoken])

        with gr.Tab("8 · Navigation (route planner)"):
            gr.Markdown("A rough walking-route planner, **not** turn-by-turn guidance or step-free access verification.")
            with gr.Row():
                latitude = gr.Textbox(label="Latitude", placeholder="34.5")
                longitude = gr.Textbox(label="Longitude", placeholder="69.2")
            gps = gr.Button("Use My Location (GPS)")
            gps.click(fn=lambda a,b: (a,b), inputs=[latitude, longitude],
                      outputs=[latitude, longitude],
                      js="""async (a,b) => await new Promise(resolve => {
                        if (!navigator.geolocation) return resolve([a,b]);
                        navigator.geolocation.getCurrentPosition(
                            pos => resolve([String(pos.coords.latitude), String(pos.coords.longitude)]),
                            err => resolve([a,b]),
                            {enableHighAccuracy:true,timeout:12000,maximumAge:0});
                      })""")
            destination = gr.Textbox(label="Find nearby", placeholder="hospital, pharmacy, bus station...")
            radius = gr.Slider(minimum=300, maximum=10000, value=2500, step=100,
                               label="Search radius (metres)")
            search = gr.Button("Search nearby destinations")
            candidates = gr.State([])
            candidates_info = gr.Textbox(label="Search results", lines=6)
            selected = gr.Dropdown(label="Select a destination", choices=[])
            search.click(fn=find_places, inputs=[latitude, longitude, destination, radius],
                         outputs=[candidates_info, selected, candidates])
            route_lang = gr.Dropdown(list(OUTPUTS), value="English", label="Route language")
            route_button = gr.Button("Get walking route", variant="primary")
            route_text = gr.Textbox(label="Walking directions", lines=8)
            route_audio = gr.Audio(label="Spoken directions")
            route_link = gr.Textbox(label="Map link")
            route_button.click(fn=make_route,
                               inputs=[latitude, longitude, selected, candidates, route_lang],
                               outputs=[route_text, route_audio, route_link])
            gr.Markdown("Place names from © OpenStreetMap contributors. "
                        "Public Nominatim and Valhalla services have usage limits and no SLA.")

    gr.Markdown("---\n**Privacy:** Images/audio are processed on the server. "
                "Do not upload private identity or medical documents into a publicly shared demo. "
                "This demo does not implement permanent history or persistent user accounts.")

demo.queue(default_concurrency_limit=1, max_size=12)

if __name__ == "__main__":
    demo.launch(pwa=True)
