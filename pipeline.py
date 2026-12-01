import base64
import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
import wave

from dotenv import dotenv_values
import httpx
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


ROOT = Path(__file__).resolve().parent
HTTP = httpx.Client(timeout=httpx.Timeout(150, connect=10))
DEFAULT_STYLE = "温暖的手绘水彩绘本，淡淡的纸纹和柔和轮廓，角色表情清楚。"
DEFAULT_VOICE = "温暖自然的中文有声绘本。每格用一句旁白交代动机、情节变化或转场，角色需要开口时再配对白。"
DIRECTOR_PROMPT = (ROOT / "prompts" / "director.md").read_text(encoding="utf-8")
REVIEWER_PROMPT = (ROOT / "prompts" / "reviewer.md").read_text(encoding="utf-8")


class ComicError(ValueError):
    pass


class Character(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=30)
    appearance: str = Field(min_length=1)
    voice_id: Literal["stella", "tide"] | None = None


class Line(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    speaker: str
    text: str = Field(min_length=1, max_length=120)


class Panel(BaseModel):
    beat: Literal["开端", "发展", "转折", "高潮", "结局"]
    action: str = Field(min_length=1)
    visible_characters: list[str] = Field(max_length=4)
    state_before: str = Field(min_length=1)
    state_after: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    narration: str = Field(default="", max_length=140)
    lines: list[Line] = Field(max_length=4)
    visual_checks: list[str] = Field(default_factory=list, max_length=3)

    @field_validator("visual_checks")
    @classmethod
    def usable_visual_checks(cls, value):
        checks = [item.strip() for item in value]
        if checks and (len(checks) < 2 or len(set(checks)) != len(checks)
                       or any(not item or len(item) > 100 for item in checks)):
            raise ValueError("成图验收项须为 2–3 条简短且不同的检查")
        return checks


class Story(BaseModel):
    title: str = Field(min_length=1, max_length=60)
    synopsis: str = Field(min_length=1)
    narrator_voice: Literal["stella", "tide"] = "stella"
    characters: list[Character] = Field(min_length=1, max_length=4)
    setting: str = Field(min_length=1, max_length=500)
    continuity: str = Field(min_length=1)
    art_style: str = Field(default=DEFAULT_STYLE, min_length=1, max_length=600)
    panels: list[Panel] = Field(min_length=2, max_length=6)

    @model_validator(mode="after")
    def valid_speakers(self):
        characters = {character.name: character for character in self.characters}
        if len(characters) != len(self.characters):
            raise ValueError("角色名称重复")
        if self.panels[0].beat != "开端" or self.panels[-1].beat != "结局":
            raise ValueError("首格必须是开端，末格必须是结局")
        if any(panel.beat in ("开端", "结局") for panel in self.panels[1:-1]):
            raise ValueError("中间格应为发展、转折或高潮")
        for i, panel in enumerate(self.panels, 1):
            if len(set(panel.visible_characters)) != len(panel.visible_characters):
                raise ValueError(f"第 {i} 格有重复的出场角色")
            if any(name not in characters for name in panel.visible_characters):
                raise ValueError(f"第 {i} 格有未登记的出场角色")
            for line in panel.lines:
                character = characters.get(line.speaker)
                if character is None:
                    raise ValueError(f"第 {i} 格有未登记的说话角色")
                if character.voice_id is None:
                    raise ValueError(f"第 {i} 格有说话角色未分配音色")
        return self


def story_issue(error):
    issue = error.errors(include_input=False, include_url=False)[0]
    if issue["type"] == "value_error" and not issue["loc"]:
        return str(issue["ctx"]["error"])
    fields = {"panels": "分镜", "characters": "角色", "lines": "对白", "synopsis": "故事梗概",
              "state_before": "开始状态", "state_after": "结束状态", "action": "动作", "prompt": "生图提示词",
              "name": "角色名称", "appearance": "外形", "voice_id": "音色", "speaker": "说话角色",
              "text": "台词", "title": "标题", "continuity": "跨格设定", "art_style": "画风",
              "narration": "旁白", "narrator_voice": "旁白音色", "visual_checks": "成图验收项",
              "setting": "固定场景", "beat": "剧情阶段", "visible_characters": "本格出场角色"}
    path = " → ".join(str(part + 1) if isinstance(part, int) else fields.get(part, part) for part in issue["loc"])
    reason = {"missing": "缺少必填内容", "too_short": "数量不足", "too_long": "数量超限"}.get(
        issue["type"], "内容或格式无效")
    if issue["type"] == "literal_error":
        reason = "须为开端、发展、转折、高潮或结局" if "beat" in issue["loc"] else "音色须为 stella 或 tide"
    return f"{path or '整个分镜'}：{reason}"


def image_bytes(image, limit=1536):
    clean = ImageOps.exif_transpose(image).convert("RGB")
    clean.thumbnail((limit, limit))
    buffer = BytesIO()
    clean.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def image_prompt(story, index, revision=""):
    panel = story.panels[index]
    cast = "\n".join(f"{c.name}：{c.appearance}" for c in story.characters
                     if c.name in panel.visible_characters)
    adjustment = revision.strip()
    return (
        "绘制有声绘本中的一页横版彩色插画，只画一个静止瞬间。\n"
        f"全书画风：{story.art_style}\n固定场景设定：{story.setting}\n"
        f"跨页固定特征（仅约束本页已出现的对象，不因此增画其他角色或道具）：{story.continuity}\n"
        f"本页出场角色及固定外形：\n{cast or '无角色出场，只画场景或道具'}\n"
        f"本格画面：{panel.prompt}\n"
        + (f"额外画面调整：{adjustment}\n" if adjustment else "")
        + "以本格画面为准，只呈现截至本页已经发生且此刻可见的变化；不要提前画出后续事件。"
          "保持角色颜色和轮廓，清楚表现道具所属及动作对象。不要添加未列出的角色，不要画文字、字幕或气泡。"
    )


class Services:
    def __init__(self, client=None, settings=None):
        local = {**dotenv_values(ROOT / ".env"), **os.environ} if settings is None else settings
        parent = dotenv_values(ROOT.parent / ".env") if settings is None else {}
        self.deepseek_key = local.get("DEEPSEEK_API_KEY") or parent.get("LLM_API_KEY")
        self.dashscope_key = local.get("DASHSCOPE_API_KEY")
        self.school_key = local.get("SCHOOL_API_KEY")
        self.school_url = (local.get("SCHOOL_BASE_URL") or "").rstrip("/")
        self.siliconflow_key = local.get("SILICONFLOW_API_KEY")
        self.siliconflow_url = (local.get("SILICONFLOW_BASE_URL") or "https://api.siliconflow.cn/v1").rstrip("/")
        self.llm_provider = local.get("LLM_PROVIDER") or "school"
        self.tts_provider = local.get("TTS_PROVIDER") or "edge"
        self.asr_provider = local.get("ASR_PROVIDER") or "siliconflow"
        self.image_provider = local.get("IMAGE_PROVIDER") or "siliconflow"
        self.llm_model = local.get("LLM_MODEL") or "Qwen/Qwen3.5-4B"
        self.image_key = local.get("IMAGE_API_KEY")
        self.image_url = (local.get("IMAGE_BASE_URL") or "https://api.foxcoding.ai/v1").rstrip("/")
        self.image_model = local.get("IMAGE_MODEL") or (
            "Kwai-Kolors/Kolors" if self.image_provider == "siliconflow" else
            "qwen-image-3.0" if self.image_provider == "dashscope" else "gpt-image-2")
        self.image_mode = local.get("IMAGE_MODE") or ("auto" if self.image_provider == "dashscope" else "prompt")
        self.dashscope_url = (local.get("DASHSCOPE_BASE_URL") or "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
        self.dashscope_chat_url = (local.get("DASHSCOPE_COMPATIBLE_BASE_URL") or
                                   self.dashscope_url.removesuffix("/api/v1") + "/compatible-mode/v1").rstrip("/")
        self.client = client if client is not None else HTTP

    def request(self, url, key, label, **kwargs):
        if not key:
            raise ComicError(f"请先配置{label}的 API Key。")
        try:
            response = self.client.post(url, headers={"Authorization": f"Bearer {key}"}, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            try:
                payload = error.response.json()
                detail = payload.get("error", payload)
                code = detail.get("code", "") if isinstance(detail, dict) else ""
            except (ValueError, AttributeError, TypeError):
                code = ""
            if code == "Arrearage":
                raise ComicError(f"{label}返回账户欠费或额度不足（Arrearage）。请检查百炼账户余额。") from None
            if error.response.status_code == 402 or str(code) == "30001":
                raise ComicError(f"{label}返回账户余额不足（HTTP 402）。请检查对应平台的余额或试用额度。") from None
            raise ComicError(f"{label}返回 HTTP {error.response.status_code}。请检查权限、额度或请求配置。") from None
        except httpx.RequestError as error:
            cause = error
            while cause.__cause__ is not None:
                cause = cause.__cause__
            if getattr(cause, "winerror", None) == 10013:
                raise ComicError(f"{label}的外网连接被当前运行环境拦截（WinError 10013）。"
                                 "请在自己的 PowerShell 中启动应用后重试。") from None
            raise ComicError(f"{label}连接失败或超时。请检查网络后重试。") from None
        return response

    def deepseek(self, text, system):
        response = self.request("https://api.deepseek.com/chat/completions", self.deepseek_key, "DeepSeek", json={
            "model": "deepseek-flash", "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"}, "max_tokens": 4600,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        })
        try:
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            raise ComicError("DeepSeek 未返回可读取的 JSON，请重试。") from None

    def qwen(self, text, system):
        response = self.request(f"{self.dashscope_chat_url}/chat/completions", self.dashscope_key,
                                "百炼故事规划", json={
            "model": "qwen-plus", "response_format": {"type": "json_object"}, "max_tokens": 6000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        })
        try:
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            raise ComicError("百炼故事规划未返回可读取的 JSON，请重试。") from None

    def siliconflow(self, text, system):
        response = self.request(f"{self.siliconflow_url}/chat/completions", self.siliconflow_key,
                                "硅基流动故事规划", json={
            "model": self.llm_model, "response_format": {"type": "json_object"},
            "enable_thinking": False, "max_tokens": 6000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        })
        try:
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            raise ComicError("硅基流动故事规划未返回可读取的 JSON，请重试。") from None

    def school(self, text, system):
        if not self.school_url:
            raise ComicError("请先配置 SCHOOL_BASE_URL。")
        response = self.request(f"{self.school_url}/chat/completions", self.school_key,
                                "学校故事规划", json={
            "model": "deepseek-chat", "response_format": {"type": "json_object"},
            "max_tokens": 6000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        })
        try:
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            raise ComicError("学校故事规划未返回可读取的 JSON，请重试。") from None

    def plan(self, observation, request, style=DEFAULT_STYLE, voice=DEFAULT_VOICE):
        style = style.strip() or DEFAULT_STYLE
        voice = voice.strip() or DEFAULT_VOICE
        format_example = {
            "title": "标题", "synopsis": "用连贯自然的叙事散文写出完整故事，有起因、转折和结局",
            "narrator_voice": "tide",
            "characters": [{"name": "角色名", "appearance": "稳定外形", "voice_id": "stella"}],
            "setting": "各页共享的地点、时代、季节、固定场景与色彩锚点",
            "continuity": "各页始终不变的角色外形和关键道具特征，不写尚未发生的事件",
            "panels": [{"beat": "开端/发展/转折/高潮/结局之一",
                        "action": "谁用什么对谁做什么", "visible_characters": ["本格实际可见的角色名"],
                        "state_before": "动作开始时道具及角色状态",
                        "state_after": "动作完成后留下的变化",
                        "prompt": "场景光线、构图、角色外形和位置、单一动作、此刻可见的前情痕迹",
                        "narration": "补充本格人物动机或前后衔接的一句旁白",
                        "visual_checks": ["可从成图判断的主要动作", "可见的关键道具或跨格变化"],
                        "lines": [{"speaker": "角色名", "text": "简短中文台词"}]}],
        }
        payload = {"照片观察": observation, "用户要求": request, "画风描述": style, "配音描述": voice,
                   "JSON结构": format_example}
        planner = {"school": self.school, "siliconflow": self.siliconflow, "dashscope": self.qwen,
                   "deepseek": self.deepseek}.get(self.llm_provider)
        if planner is None:
            raise ComicError("LLM_PROVIDER 只能是 school、siliconflow、dashscope 或 deepseek。")
        draft = planner(json.dumps(payload, ensure_ascii=False), DIRECTOR_PROMPT)
        review = {**payload, "原分镜": draft}
        try:
            Story.model_validate(draft)
        except ValidationError as error:
            review["校验问题"] = story_issue(error)
        reviewed = planner(json.dumps(review, ensure_ascii=False), REVIEWER_PROMPT)
        for attempt in range(2):
            try:
                story = Story.model_validate(reviewed)
                panels = [
                    panel if panel.visual_checks else panel.model_copy(update={
                        "visual_checks": [
                            f"核对主要动作：{panel.action[:87]}",
                            "核对本格可见角色、道具归属和已经出现的图案。",
                        ],
                    })
                    for panel in story.panels
                ]
                return story.model_copy(update={"art_style": style, "panels": panels})
            except ValidationError as error:
                issue = story_issue(error)
                if attempt:
                    raise ComicError(f"分镜修复后仍未通过校验。{issue}。") from None
                repair = {**payload, "原分镜": reviewed, "校验问题": issue,
                          "修复要求": "只输出修正后的完整 JSON。先核对角色名单、各页出场角色和说话人完全一致，再核对所有必填字段；保留故事因果和已确定的角色外形。"}
                reviewed = planner(json.dumps(repair, ensure_ascii=False), REVIEWER_PROMPT)

    def illustrate(self, story, index, originals, previous=None, revision=""):
        prompt = image_prompt(story, index, revision)
        if self.image_provider == "siliconflow":
            payload = {"model": self.image_model, "prompt": prompt, "image_size": "1024x1024",
                       "num_inference_steps": 20, "guidance_scale": 7.5}
            if self.image_mode in ("auto", "reference"):
                reference = image_bytes(previous) if previous is not None else originals[0] if originals else None
                if reference is not None:
                    payload["image"] = "data:image/jpeg;base64," + base64.b64encode(reference).decode("ascii")
            response = self.request(f"{self.siliconflow_url}/images/generations", self.siliconflow_key,
                                    "硅基流动可图生图", json=payload)
            try:
                item = response.json()["images"][0]
            except (ValueError, KeyError, IndexError, TypeError):
                raise ComicError("硅基流动可图未返回可读取的图片地址。") from None
        elif self.image_provider == "dashscope":
            content = []
            if self.image_mode in ("auto", "reference"):
                refs = originals[:2] if previous is not None else originals[:3]
                if previous is not None:
                    refs = [*refs, image_bytes(previous)]
                content.extend({"image": "data:image/jpeg;base64," + base64.b64encode(ref).decode("ascii")}
                               for ref in refs)
            content.append({"text": prompt})
            response = self.request(f"{self.dashscope_url}/services/aigc/multimodal-generation/generation",
                                    self.dashscope_key, "百炼生图", json={
                "model": self.image_model,
                "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": {"size": "1536*1024", "n": 1, "prompt_extend": False},
            })
            try:
                result = response.json()["output"]["choices"][0]["message"]["content"]
                source = next(item["image"] for item in result if item.get("image"))
                item = {"b64_json": source.split(",", 1)[1]} if source.startswith("data:") else {"url": source}
            except (ValueError, KeyError, IndexError, TypeError, StopIteration, AttributeError):
                raise ComicError("百炼生图未返回可读取的图片地址。") from None
        elif self.image_mode == "reference":
            payload = {"model": self.image_model, "prompt": prompt, "size": "1536x1024", "quality": "high", "n": 1}
            files = [("image[]", (f"reference-{i}.jpg", original, "image/jpeg"))
                     for i, original in enumerate(originals, 1)]
            if previous is not None:
                files.append(("image[]", ("previous-panel.jpg", image_bytes(previous), "image/jpeg")))
            response = self.request(f"{self.image_url}/images/edits", self.image_key, "生图接口",
                                    data={**payload, "n": "1"}, files=files)
            item = None
        else:
            payload = {"model": self.image_model, "prompt": prompt, "size": "1536x1024", "quality": "high", "n": 1}
            response = self.request(f"{self.image_url}/images/generations", self.image_key, "生图接口", json=payload)
            item = None
        try:
            item = item if item is not None else response.json()["data"][0]
            if item.get("b64_json"):
                raw = base64.b64decode(item["b64_json"], validate=True)
            else:
                url = item["url"]
                if urlsplit(url).scheme != "https":
                    raise ValueError("unsupported download URL")
                with self.client.stream("GET", url, follow_redirects=True) as download:
                    download.raise_for_status()
                    chunks = bytearray()
                    for chunk in download.iter_bytes():
                        chunks.extend(chunk)
                        if len(chunks) > 24 * 1024 * 1024:
                            raise ValueError("download too large")
                    raw = chunks
            with Image.open(BytesIO(raw)) as picture:
                return picture.convert("RGB")
        except (ValueError, KeyError, IndexError, AttributeError, TypeError, OSError, httpx.HTTPError):
            raise ComicError("生图接口未返回可读取的图片。") from None

    def transcribe(self, path):
        if self.asr_provider == "siliconflow":
            with Path(path).open("rb") as audio:
                response = self.request(f"{self.siliconflow_url}/audio/transcriptions", self.siliconflow_key,
                                        "硅基流动语音转写", data={"model": "FunAudioLLM/SenseVoiceSmall"},
                                        files={"file": ("story.wav", audio, "audio/wav")})
            try:
                text = response.json()["text"].strip()
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ComicError("硅基流动语音转写未返回可读文字。") from None
            if not text:
                raise ComicError("未听清故事要求，请重新录音或直接输入。")
            return text
        if self.asr_provider == "dashscope":
            data = "data:audio/wav;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")
            response = self.request(f"{self.dashscope_chat_url}/chat/completions", self.dashscope_key,
                                    "百炼语音转写", json={
                "model": "qwen3-asr-flash",
                "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data}}]}],
                "asr_options": {"language": "zh"},
            })
            try:
                text = response.json()["choices"][0]["message"]["content"].strip()
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise ComicError("百炼语音转写未返回可读文字。") from None
            if not text:
                raise ComicError("未听清故事要求，请重新录音或直接输入。")
            return text
        if self.asr_provider != "deepseek":
            raise ComicError("ASR_PROVIDER 只能是 siliconflow、dashscope 或 deepseek。")
        with Path(path).open("rb") as audio:
            response = self.request("https://api.deepseek.com/v1/tools/asr", self.deepseek_key, "语音转写",
                                    files={"file": ("story.wav", audio, "audio/wav")})
        try:
            text = response.json()["text"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ComicError("语音转写未返回可读文字。") from None
        if not text:
            raise ComicError("未听清故事要求，请重新录音或直接输入。")
        return text

    def narrate(self, story, index):
        voices = {character.name: character.voice_id for character in story.characters}
        panel = story.panels[index]
        segments = [(line.text, voices[line.speaker]) for line in panel.lines]
        if panel.narration.strip():
            segments.insert(0, (panel.narration.strip(), story.narrator_voice))
        if not segments:
            raise ComicError("这一格没有旁白或对白。")
        parts = []
        rate = 24000
        for content, voice_id in segments:
            if self.tts_provider == "edge":
                parts.append(self.edge_speech(content, voice_id))
            elif self.tts_provider == "dashscope":
                response = self.request(f"{self.dashscope_url}/services/aigc/multimodal-generation/generation",
                                        self.dashscope_key, "百炼语音合成", json={
                    "model": "qwen3-tts-flash",
                    "input": {"text": content, "voice": "Cherry" if voice_id == "stella" else "Ethan",
                              "language_type": "Chinese"},
                })
                try:
                    audio = response.json()["output"]["audio"]
                    if audio.get("data"):
                        raw = base64.b64decode(audio["data"], validate=True)
                    else:
                        url = audio["url"]
                        if urlsplit(url).scheme not in ("http", "https"):
                            raise ValueError("unsupported audio URL")
                        with self.client.stream("GET", url, follow_redirects=True) as download:
                            download.raise_for_status()
                            raw = download.read()
                    with wave.open(BytesIO(raw), "rb") as source:
                        if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != rate:
                            raise ValueError("incompatible WAV")
                        raw = source.readframes(source.getnframes())
                    parts.append(np.frombuffer(raw, dtype="<i2"))
                except (ValueError, KeyError, TypeError, OSError, wave.Error, httpx.HTTPError):
                    raise ComicError("百炼语音合成未返回兼容的 24 kHz 单声道 WAV。") from None
            elif self.tts_provider == "deepseek":
                response = self.request("https://api.deepseek.com/v1/tools/tts", self.deepseek_key, "语音合成",
                                        json={"text": content, "voice_id": voice_id, "format": "pcm"})
                if not response.content or len(response.content) % 2 or not response.headers.get("content-type", "").startswith("audio/"):
                    raise ComicError("配音接口未返回兼容的 PCM 音频。")
                parts.append(np.frombuffer(response.content, dtype="<i2"))
            else:
                raise ComicError("TTS_PROVIDER 只能是 edge、dashscope 或 deepseek。")
        silence = np.zeros(rate // 4, dtype=np.int16)
        return rate, np.concatenate([segment for i, part in enumerate(parts)
                                     for segment in ((silence, part) if i else (part,))])

    @staticmethod
    def edge_speech(content, voice_id):
        import edge_tts
        import miniaudio

        async def synthesize():
            data = bytearray()
            voice = "zh-CN-XiaoxiaoNeural" if voice_id == "stella" else "zh-CN-YunxiNeural"
            async for chunk in edge_tts.Communicate(content, voice).stream():
                if chunk["type"] == "audio":
                    data.extend(chunk["data"])
            return bytes(data)

        try:
            encoded = asyncio.run(synthesize())
            if not encoded:
                raise ValueError("empty audio")
            sound = miniaudio.decode(encoded, output_format=miniaudio.SampleFormat.SIGNED16,
                                     nchannels=1, sample_rate=24000)
            return np.frombuffer(sound.samples.tobytes(), dtype="<i2")
        except Exception:
            raise ComicError("免费在线配音失败。请检查网络，稍后重试这一页。") from None
