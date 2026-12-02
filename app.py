from io import BytesIO
import os
from pathlib import Path
import tempfile
import wave

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import uvicorn

from pipeline import ComicError, DEFAULT_STYLE, DEFAULT_VOICE, Services, Story, image_bytes, image_prompt
from vision import detect, merge_vlm_result

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="漫画导演")
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
MAX_UPLOAD = 8 * 1024 * 1024
STUDIO_VERSION = "story-arc-v2"


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/templates")
def templates():
    return {"version": STUDIO_VERSION, "style": DEFAULT_STYLE, "voice": DEFAULT_VOICE}


def normalized(upload):
    if upload is None:
        return None
    try:
        raw = upload.file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "照片过大，请选 8 MiB 以内的图片。")
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 32_000_000:
                raise HTTPException(413, "照片像素过多，请缩小后重试。")
            return image_bytes(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "请上传有效的照片。") from None


@app.exception_handler(ComicError)
async def comic_error(_, error):
    return Response(content=str(error), status_code=422, media_type="text/plain")


@app.post("/api/analyze")
def analyze(photo: UploadFile = File(...)):
    raw = normalized(photo)
    result = detect(raw)
    if os.getenv("VISION_PROVIDER", "").strip().lower() != "local":
        try:
            service = Services()
            if service.vision_provider != "local":
                vlm = service.describe_image(raw)
                if vlm:
                    result = merge_vlm_result(result, vlm)
                    result["message"] = "已结合视觉大模型与本地几何分析识别主体及随身物品，可直接核对或补充细节。"
        except ComicError as error:
            result["message"] = f"在线视觉识别暂不可用（{error}），已回退为本地识别。"
    if not result["objects"] and result.get("vision_source") != "hybrid":
        result["message"] = "没有检测到常见物体。可以直接手写角色名称和外形。"
    return result


class PlanInput(BaseModel):
    observation: str = Field(default="", max_length=6000)
    request: str = Field(min_length=1, max_length=2000)
    style: str = Field(default=DEFAULT_STYLE, max_length=600)
    voice: str = Field(default=DEFAULT_VOICE, max_length=600)


@app.post("/api/plan")
def plan(body: PlanInput):
    if not body.request.strip():
        raise ComicError("请写一句故事灵感，例如角色、场景和大概会发生的事。")
    story = Services().plan(body.observation.strip(), body.request.strip(), body.style, body.voice)
    return {**story.model_dump(), "image_prompts": [image_prompt(story, i) for i in range(len(story.panels))]}


class PromptInput(BaseModel):
    story: Story
    revision: str = Field(default="", max_length=500)
    reference_count: int = Field(default=0, ge=0, le=4)
    has_style_anchor: bool = False
    edit_current: bool = False


@app.post("/api/image-prompt/{index}")
def preview_image_prompt(index: int, body: PromptInput):
    if not 0 <= index < len(body.story.panels):
        raise HTTPException(400, "没有这一格分镜。")
    return {"prompt": image_prompt(
        body.story, index, body.revision,
        reference_count=body.reference_count,
        has_style_anchor=body.has_style_anchor,
        edit_current=body.edit_current,
    )}


@app.post("/api/revise-prompt/{index}")
def revise_image_prompt(index: int, body: PromptInput):
    if not 0 <= index < len(body.story.panels):
        raise HTTPException(400, "没有这一格分镜。")
    rewritten = Services().revise_panel_prompt(body.story, index, body.revision)
    panels = list(body.story.panels)
    panels[index] = panels[index].model_copy(update={"prompt": rewritten})
    updated = body.story.model_copy(update={"panels": panels})
    return {
        "panel_prompt": rewritten,
        "prompt": image_prompt(
            updated, index, "",
            reference_count=body.reference_count,
            has_style_anchor=body.has_style_anchor,
            edit_current=False,
        ),
    }


@app.post("/api/illustrate/{index}")
def illustrate(index: int, story: str = Form(...),
               revision: str = Form(""),
               edit_mode: str = Form("generate"),
               seed: int | None = Form(None),
               photo: list[UploadFile] | None = File(None),
               previous: UploadFile | None = File(None),
               anchor: UploadFile | None = File(None),
               current: UploadFile | None = File(None)):
    if not 0 <= index < 6 or len(revision) > 500 or len(story) > 40000:
        raise HTTPException(400, "分镜编号或描述有误。")
    if edit_mode not in ("generate", "edit"):
        raise HTTPException(400, "生图模式无效。")
    try:
        script = Story.model_validate_json(story)
    except ValueError:
        raise ComicError("分镜内容无效，请重新规划。") from None
    if index >= len(script.panels):
        raise HTTPException(400, "没有这一格分镜。")
    service = Services()
    if len(photo or []) > 4:
        raise HTTPException(400, "最多提供 4 张参考图。")
    originals = [normalized(upload) for upload in photo or []] if service.image_mode in ("reference", "auto") else []
    if service.image_mode == "reference" and not originals:
        raise ComicError("参考图模式需要原照片。")
    last = normalized(previous)
    reference = Image.open(BytesIO(last)) if last else None
    anchor_raw = normalized(anchor)
    anchor_img = Image.open(BytesIO(anchor_raw)) if anchor_raw else None
    current_raw = normalized(current)
    current_img = Image.open(BytesIO(current_raw)) if current_raw else None
    image = service.illustrate(
        script, index, originals, reference, revision,
        anchor=anchor_img, current=current_img, edit_mode=edit_mode, seed=seed,
    )
    result = BytesIO()
    image.save(result, "PNG")
    return Response(content=result.getvalue(), media_type="image/png")


class NarrationInput(BaseModel):
    story: Story


@app.post("/api/narrate/{index}")
def narrate(index: int, body: NarrationInput):
    if not 0 <= index < len(body.story.panels):
        raise HTTPException(400, "分镜编号无效。")
    rate, pcm = Services().narrate(body.story, index)
    result = BytesIO()
    with wave.open(result, "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return Response(content=result.getvalue(), media_type="audio/wav")


@app.post("/api/transcribe")
def transcribe(audio: UploadFile = File(...)):
    data = audio.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "录音过大，请缩短后再试。")
    try:
        with wave.open(BytesIO(data), "rb") as track:
            if track.getsampwidth() != 2 or track.getnchannels() not in (1, 2):
                raise ValueError()
    except (ValueError, wave.Error, EOFError):
        raise ComicError("请上传 16 位 PCM WAV，或直接使用页面录音。") from None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "speech.wav"
        path.write_bytes(data)
        return {"text": Services().transcribe(path)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("COMIC_PORT", "7863")))
