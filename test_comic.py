import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import httpx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from pipeline import ComicError, Services, Story, image_bytes


SCRIPT = {
    "title": "水果画家", "synopsis": "两位水果画家轮流给彼此画图。",
    "characters": [{"name": "苹果", "appearance": "红色", "voice_id": "tide"},
                   {"name": "香蕉", "appearance": "黄色", "voice_id": "stella"}],
    "setting": "窗边的木桌与白色果盘", "continuity": "苹果始终为红色，香蕉始终为黄色", "panels": [
        {"beat": "开端", "action": "苹果给香蕉画蓝星", "visible_characters": ["苹果", "香蕉"],
         "state_before": "苹果拿笔", "state_after": "香蕉已有蓝星", "prompt": "果盘左边",
         "lines": [{"speaker": "苹果", "text": "画颗星吧"}, {"speaker": "香蕉", "text": "好呀"}]},
        {"beat": "结局", "action": "香蕉给苹果画花", "visible_characters": ["苹果", "香蕉"],
         "state_before": "香蕉带蓝星并拿笔", "state_after": "苹果得到一朵花",
         "prompt": "果盘右边", "lines": [{"speaker": "香蕉", "text": "轮到我了"}]},
    ],
}
IMAGE = Image.new("RGB", (100, 60), "pink")


class ComicTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.settings = {"DEEPSEEK_API_KEY": "vision-test", "IMAGE_API_KEY": "image-test",
                         "LLM_PROVIDER": "deepseek", "TTS_PROVIDER": "deepseek", "ASR_PROVIDER": "deepseek",
                         "IMAGE_PROVIDER": "openai_compatible"}
        self.client = httpx.Client(transport=httpx.MockTransport(self.provider))
        self.addCleanup(self.client.close)

    def provider(self, request):
        self.requests.append(request)
        if request.url.path.endswith("/chat/completions"):
            if json.loads(request.content)["model"] == "qwen3-asr-flash":
                return httpx.Response(200, json={"choices": [{"message": {"content": "水果互相画画"}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(SCRIPT)}}]})
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": "水果互相画画"})
        if request.url.path.endswith("/multimodal-generation/generation"):
            model = json.loads(request.content)["model"]
            if model == "qwen3-tts-flash":
                buf = BytesIO()
                with wave.open(buf, "wb") as sound:
                    sound.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    sound.writeframes(b"\x01\x00" * 10)
                return httpx.Response(200, json={"output": {"audio": {"data": base64.b64encode(buf.getvalue()).decode()}}})
            buf = BytesIO()
            IMAGE.save(buf, "PNG")
            return httpx.Response(200, json={"output": {"choices": [{"message": {"content": [
                {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}]}}]}})
        if request.url.path.endswith("/tts"):
            return httpx.Response(200, content=b"\x01\x00" * 10, headers={"content-type": "audio/pcm"})
        if request.url.path.endswith("/asr"):
            return httpx.Response(200, json={"text": "水果互相画画"})
        buf = BytesIO()
        IMAGE.save(buf, "PNG")
        if request.url.path.endswith("/images/generations"):
            model = json.loads(request.content)["model"]
            if model in ("Kwai-Kolors/Kolors", "Qwen/Qwen-Image", "Qwen/Qwen-Image-Edit-2509", "Qwen/Qwen-Image-Edit"):
                return httpx.Response(200, json={"images": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]})
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]})

    def test_planner_sends_text_observations_only(self):
        service = Services(self.client, self.settings)
        story = service.plan("红苹果和黄香蕉", "互相画画", "彩铅", "苹果说话俏皮")
        self.assertEqual(story.panels[1].action, "香蕉给苹果画花")
        data = json.loads(self.requests[0].content)
        self.assertEqual(data["model"], "deepseek-flash")
        payload = json.loads(data["messages"][1]["content"])
        self.assertEqual(payload["照片观察"], "红苹果和黄香蕉")
        self.assertEqual(payload["画风描述"], "彩铅")
        self.assertEqual(payload["配音描述"], "苹果说话俏皮")
        self.assertEqual(story.art_style, "彩铅")
        self.assertEqual([req.url.path for req in self.requests], ["/chat/completions"] * 2)

    def test_local_analysis_route_without_network(self):
        from app import app
        fake = {"objects": [], "description": "", "vision_source": "local"}
        with patch.dict("os.environ", {"VISION_PROVIDER": "local"}), \
             patch("app.detect", return_value=fake) as detect, \
             patch("app.Services", side_effect=AssertionError):
            result = TestClient(app).post("/api/analyze", files={"photo": ("photo.jpg", image_bytes(IMAGE), "image/jpeg")})
        self.assertEqual(result.status_code, 200)
        self.assertIn("手写", result.json()["message"])
        detect.assert_called_once()

    def test_three_panel_plan_and_immediate_continuity(self):
        third = {**SCRIPT["panels"][1], "action": "水果一起展示作品",
                 "state_before": "双方图案已经画好", "state_after": "合照拍完",
                 "prompt": "正面中景，香蕉展示已有蓝星，苹果展示橙花，画笔放在桌上。", "lines": []}
        parts = {**SCRIPT, "panels": [SCRIPT["panels"][0],
                                      {**SCRIPT["panels"][1], "beat": "发展"}, third]}
        service = Services(self.client, self.settings)
        with patch.object(service, "deepseek", return_value=parts) as planning:
            story = service.plan("苹果香蕉", "交换画笔")
            self.assertNotIn("分镜数量", json.loads(planning.call_args.args[0]))
        self.assertEqual(len(story.panels), 3)
        with self.assertRaisesRegex(ComicError, "没有旁白或对白"):
            service.narrate(story, 2)
        service.illustrate(story, 2, image_bytes(IMAGE))
        prompt = json.loads(self.requests[-1].content)["prompt"]
        self.assertIn("香蕉展示已有蓝星，苹果展示橙花", prompt)
        self.assertNotIn("合照拍完", prompt)
        self.assertNotIn("双方图案已经画好", prompt)

    def test_valid_but_wrong_speaker_goes_through_separate_review(self):
        line = {"speaker": "苹果", "text": "快拍，趁你的小花还没干"}
        draft = {**SCRIPT, "panels": [SCRIPT["panels"][0], {**SCRIPT["panels"][1], "lines": [line]}]}
        reviewed = {**SCRIPT, "panels": [SCRIPT["panels"][0],
                    {**SCRIPT["panels"][1], "beat": "发展"},
                    {**SCRIPT["panels"][1], "prompt": "两位水果靠拢展示各自的图案。",
                     "lines": [{**line, "speaker": "香蕉"}]}]}
        request = "最后香蕉催苹果快拍，趁苹果身上的小花还没干。"
        service = Services(self.client, self.settings)
        with patch.object(service, "deepseek", side_effect=[draft, reviewed]) as planner:
            story = service.plan("两个水果", request)
        provenance, prompt = planner.call_args.args
        self.assertEqual(json.loads(provenance)["用户要求"], request)
        self.assertIn("说话人", prompt)
        self.assertEqual(len(story.panels), 3)
        self.assertEqual(story.panels[-1].lines[0].speaker, "香蕉")
        self.assertEqual(self.requests, [])

    def test_opencv_crop_color(self):
        from vision import palette
        import numpy as np
        self.assertEqual(palette(np.asarray(Image.new("RGB", (12, 12), "#dc2525")), None), "红")

    def test_unrecognized_subject_still_has_local_features(self):
        from vision import detect
        import numpy as np
        picture = Image.new("RGB", (160, 160), "white")
        ImageDraw.Draw(picture).ellipse((40, 40, 120, 120), fill="#dc2525")
        model = SimpleNamespace(predict=lambda *args, **kwargs: [
            SimpleNamespace(boxes=SimpleNamespace(xyxy=np.array([]), cls=np.array([]), conf=np.array([])))])
        with patch("vision.load_model", return_value=model):
            result = detect(image_bytes(picture))
        self.assertEqual(len(result["objects"]), 1)
        self.assertIsNone(result["objects"][0]["confidence"])
        self.assertIn("轮廓偏圆", result["description"])
        self.assertIn("主要色彩：红", result["description"])

    def test_blocked_network_error_explains_where_to_start(self):
        cause = PermissionError("socket denied")
        cause.winerror = 10013
        failure = httpx.ConnectError("network restricted")
        failure.__cause__ = cause
        with patch.object(self.client, "post", side_effect=failure):
            with self.assertRaisesRegex(ComicError, r"WinError 10013.*PowerShell"):
                Services(self.client, self.settings).plan("苹果", "画画")

    def test_rejects_wrong_speaker(self):
        invalid = {**SCRIPT, "characters": SCRIPT["characters"][:1], "panels": [
            {**panel, "visible_characters": ["苹果"]} for panel in SCRIPT["panels"]]}
        with patch.object(Services, "deepseek", return_value=invalid) as planner:
            with self.assertRaisesRegex(ComicError, "第 1 格有未登记的说话角色"):
                Services(self.client, self.settings).plan("水果", "画画")
            self.assertEqual(planner.call_count, 3)

    def test_repairs_reviewed_story_after_schema_failure(self):
        invalid = {**SCRIPT, "panels": [SCRIPT["panels"][0],
                    {**SCRIPT["panels"][1], "visible_characters": ["未登记角色"]}]}
        with patch.object(Services, "deepseek", side_effect=[SCRIPT, invalid, SCRIPT]) as planner:
            story = Services(self.client, self.settings).plan("水果", "画画")
        self.assertEqual(story.title, SCRIPT["title"])
        self.assertEqual(planner.call_count, 3)
        self.assertIn("未登记的出场角色", json.loads(planner.call_args.args[0])["校验问题"])

    def test_repair_missing_panel_field_and_accept_valid_plan(self):
        panel = {key: value for key, value in SCRIPT["panels"][0].items() if key != "state_after"}
        incomplete = {**SCRIPT, "panels": [panel, SCRIPT["panels"][1]]}
        with patch.object(Services, "deepseek", side_effect=[incomplete, SCRIPT]) as planner:
            story = Services(self.client, self.settings).plan("水果", "拍合照")
            self.assertEqual(story.title, SCRIPT["title"])
            self.assertEqual(planner.call_count, 2)
            self.assertIn("分镜 → 1 → 结束状态", json.loads(planner.call_args.args[0])["校验问题"])

    def test_generation_and_style(self):
        story = Story.model_validate({**SCRIPT, "art_style": "彩铅绘本"})
        panel = Services(self.client, self.settings).illustrate(story, 1, image_bytes(IMAGE),
                                                               revision="背景有雨")
        request = self.requests[0]
        self.assertEqual(request.url.path, "/v1/images/generations")
        self.assertEqual(request.headers["authorization"], "Bearer image-test")
        data = json.loads(request.content)
        self.assertEqual(data["model"], "gpt-image-2")
        self.assertIn("彩铅", data["prompt"])
        self.assertIn("窗边的木桌", data["prompt"])
        self.assertIn("苹果：红色", data["prompt"])
        self.assertIn("背景有雨", data["prompt"])
        self.assertEqual(panel.size, IMAGE.size)

    def test_dashscope_one_key_plans_story(self):
        service = Services(self.client, {"DASHSCOPE_API_KEY": "qwen-test", "LLM_PROVIDER": "dashscope"})
        story = service.plan("红苹果", "水果互相画画")
        self.assertEqual(story.title, SCRIPT["title"])
        self.assertEqual(len(self.requests), 2)
        self.assertTrue(all(request.url.path.endswith("/chat/completions") for request in self.requests))
        self.assertTrue(all(json.loads(request.content)["model"] == "qwen-plus" for request in self.requests))

    def test_siliconflow_free_story_model(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test", "LLM_PROVIDER": "siliconflow"})
        story = service.plan("红苹果", "水果互相画画")
        self.assertEqual(story.title, SCRIPT["title"])
        self.assertEqual(len(self.requests), 2)
        request = json.loads(self.requests[0].content)
        self.assertEqual(request["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertFalse(request["enable_thinking"])
        self.assertEqual(self.requests[0].headers["authorization"], "Bearer sf-test")

    def test_siliconflow_insufficient_balance_is_actionable(self):
        client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
            402, json={"code": 30001, "message": "Sorry, your account balance is insufficient"})))
        self.addCleanup(client.close)
        with self.assertRaisesRegex(ComicError, "账户余额不足.*HTTP 402"):
            Services(client, {"SILICONFLOW_API_KEY": "sf-test", "LLM_PROVIDER": "siliconflow"}).plan("苹果", "画画")

    def test_school_deepseek_chat_is_default_planner(self):
        service = Services(self.client, {"SCHOOL_API_KEY": "school-test",
                                              "SCHOOL_BASE_URL": "https://school.example/api/v1"})
        story = service.plan("红苹果", "水果互相画画")
        self.assertEqual(story.title, SCRIPT["title"])
        self.assertEqual(len(self.requests), 2)
        self.assertTrue(all(request.url.path == "/api/v1/chat/completions" for request in self.requests))
        self.assertTrue(all(json.loads(request.content)["model"] == "deepseek-chat" for request in self.requests))
        self.assertEqual(self.requests[0].headers["authorization"], "Bearer school-test")

    def test_siliconflow_kolors_image_prompt_mode(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test",
                                         "IMAGE_MODEL": "Kwai-Kolors/Kolors", "IMAGE_MODE": "prompt"})
        picture = service.illustrate(Story.model_validate(SCRIPT), 0, [image_bytes(IMAGE)], previous=IMAGE)
        self.assertEqual(picture.size, IMAGE.size)
        request = self.requests[0]
        self.assertEqual(request.url.path, "/v1/images/generations")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "Kwai-Kolors/Kolors")
        self.assertEqual(payload["image_size"], "1024x1024")
        self.assertIn("negative_prompt", payload)
        self.assertIn("seed", payload)
        self.assertNotIn("image", payload)

    def test_siliconflow_reference_mode_locks_original_without_copying_prev_scene(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test"})
        service.illustrate(Story.model_validate(SCRIPT), 1, [image_bytes(IMAGE)], anchor=IMAGE)
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload["model"], "Qwen/Qwen-Image-Edit-2509")
        self.assertNotIn("image_size", payload)
        self.assertEqual(payload["cfg"], 4.0)
        self.assertTrue(payload["image"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("image2", payload)
        self.assertIn("严格保持图1中主角", payload["prompt"])

    def test_siliconflow_text_only_followup_uses_style_anchor(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test"})
        service.illustrate(Story.model_validate(SCRIPT), 1, [], anchor=IMAGE)
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload["model"], "Qwen/Qwen-Image-Edit-2509")
        self.assertTrue(payload["image"].startswith("data:image/jpeg;base64,"))
        self.assertIn("不要照搬图1的姿势和构图", payload["prompt"])

    def test_siliconflow_local_edit_mode_uses_current_and_original(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test"})
        service.illustrate(Story.model_validate(SCRIPT), 1, [image_bytes(IMAGE)],
                           revision="把书包改成天蓝色", current=IMAGE, edit_mode="edit")
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload["model"], "Qwen/Qwen-Image-Edit-2509")
        self.assertTrue(payload["image"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(payload["image2"].startswith("data:image/jpeg;base64,"))
        self.assertIn("请直接修改图1中的画面", payload["prompt"])
        self.assertIn("把书包改成天蓝色", payload["prompt"])

    def test_siliconflow_qwen_image_text_only_mode(self):
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test"})
        service.illustrate(Story.model_validate(SCRIPT), 0, [])
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload["model"], "Qwen/Qwen-Image")
        self.assertEqual(payload["image_size"], "1472x1140")
        self.assertEqual(payload["cfg"], 4.0)
        self.assertNotIn("image", payload)

    def test_low_confidence_sketch_box_is_filtered_locally(self):
        from vision import detect, palette
        import numpy as np
        picture = Image.new("RGB", (200, 160), "white")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((50, 40, 150, 120), outline="#1d4ed8", width=4)
        draw.ellipse((65, 55, 105, 95), fill="#8b4513")
        draw.rectangle((105, 55, 140, 95), fill="#1aa3e8")
        self.assertIn("棕", palette(np.asarray(Image.new("RGB", (12, 12), "#8b4513")), None))
        model = SimpleNamespace(
            predict=lambda *args, **kwargs: [SimpleNamespace(
                names={77: "teddy bear"},
                boxes=SimpleNamespace(
                    xyxy=np.array([[48, 38, 152, 122]]),
                    cls=np.array([77]),
                    conf=np.array([0.36]),
                ),
            )]
        )
        with patch("vision.load_model", return_value=model):
            result = detect(image_bytes(picture))
        self.assertEqual(len(result["objects"]), 1)
        self.assertIsNone(result["objects"][0]["confidence"])
        self.assertNotIn("玩偶", result["description"])
        self.assertIn("棕", result["objects"][0]["color"])
        self.assertIn("蓝", result["objects"][0]["color"])

    def test_vlm_hybrid_analysis_merges_and_falls_back(self):
        from app import app
        local = {
            "objects": [{"label": "前景区域（类别待补充）", "confidence": None, "color": "浅白、蓝、棕",
                         "shape": "横向较宽，宽高比约 1.4:1", "coverage": 30, "position": "中",
                         "box": [0.2, 0.2, 0.8, 0.8]}],
            "description": "前景区域", "vision_source": "local",
        }
        vlm_payload = {
            "image_type": "儿童手绘简笔画",
            "summary": "一只白色带棕色斑点的小狗，背着天蓝色双肩书包。",
            "subjects": [{"name": "小狗", "appearance": "白色短毛，右眼和左耳有棕色大斑块",
                          "accessories": ["天蓝色双肩书包"], "position": "中"}],
            "scene": "白纸背景",
        }
        vlm_service = SimpleNamespace(vision_provider="auto", describe_image=lambda raw: vlm_payload)
        with patch.dict("os.environ", {"VISION_PROVIDER": "auto"}), \
             patch("app.detect", return_value=local), \
             patch("app.Services", return_value=vlm_service):
            res = TestClient(app).post("/api/analyze", files={"photo": ("dog.jpg", image_bytes(IMAGE), "image/jpeg")})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["vision_source"], "hybrid")
        self.assertEqual(body["objects"][0]["label"], "小狗（天蓝色双肩书包）")
        self.assertIn("天蓝色双肩书包", body["description"])

        failing = SimpleNamespace(vision_provider="auto", describe_image=lambda raw: (_ for _ in ()).throw(ComicError("超时")))
        with patch.dict("os.environ", {"VISION_PROVIDER": "auto"}), \
             patch("app.detect", return_value=local), \
             patch("app.Services", return_value=failing):
            res_fb = TestClient(app).post("/api/analyze", files={"photo": ("dog.jpg", image_bytes(IMAGE), "image/jpeg")})
        self.assertEqual(res_fb.status_code, 200)
        self.assertEqual(res_fb.json()["vision_source"], "local")
        self.assertIn("回退为本地识别", res_fb.json()["message"])

    def test_revise_prompt_route_rewrites_conflicting_prompt(self):
        from app import app
        service = Services(self.client, self.settings)
        with patch("app.Services", return_value=service), \
             patch.object(service, "deepseek", return_value={"prompt": "中景，果盘右边下着细雨，香蕉给苹果画橙花"}):
            res = TestClient(app).post("/api/revise-prompt/1", json={"story": SCRIPT, "revision": "改成下雨天"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["panel_prompt"], "中景，果盘右边下着细雨，香蕉给苹果画橙花")
        self.assertIn("下着细雨", res.json()["prompt"])

    def test_free_edge_voice_and_siliconflow_asr(self):
        import numpy as np
        service = Services(self.client, {"SILICONFLOW_API_KEY": "sf-test"})
        with patch.object(service, "edge_speech", return_value=np.ones(10, dtype=np.int16)) as speech:
            rate, track = service.narrate(Story.model_validate(SCRIPT), 0)
        self.assertEqual((rate, len(track)), (24000, 6020))
        self.assertEqual([call.args[1] for call in speech.call_args_list], ["tide", "stella"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story.wav"
            path.write_bytes(b"RIFF-test")
            self.assertEqual(service.transcribe(path), "水果互相画画")
        self.assertEqual(self.requests[0].url.path, "/v1/audio/transcriptions")
        self.assertIn(b"FunAudioLLM/SenseVoiceSmall", self.requests[0].content)

    def test_dashscope_billing_error_is_actionable(self):
        client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
            400, json={"error": {"code": "Arrearage", "message": "Access denied"}})))
        self.addCleanup(client.close)
        with self.assertRaisesRegex(ComicError, "欠费或额度不足"):
            Services(client, {"DASHSCOPE_API_KEY": "qwen-test", "LLM_PROVIDER": "dashscope"}).plan("苹果", "画画")

    def test_dashscope_image_uses_native_reference_format(self):
        service = Services(self.client, {"DASHSCOPE_API_KEY": "qwen-test", "IMAGE_PROVIDER": "dashscope"})
        picture = service.illustrate(Story.model_validate(SCRIPT), 1,
                                     [image_bytes(IMAGE)] * 4, previous=IMAGE)
        self.assertEqual(picture.size, IMAGE.size)
        request = json.loads(self.requests[0].content)
        self.assertEqual(request["model"], "qwen-image-3.0")
        self.assertEqual(request["parameters"]["size"], "1536*1024")
        content = request["input"]["messages"][0]["content"]
        self.assertEqual(len([item for item in content if "image" in item]), 3)
        self.assertIn("本格画面", content[-1]["text"])

    def test_image_prompt_uses_only_visible_cast(self):
        from pipeline import image_prompt
        solo = {**SCRIPT["panels"][0], "visible_characters": ["苹果"]}
        story = Story.model_validate({**SCRIPT, "panels": [solo, SCRIPT["panels"][1]]})
        prompt = image_prompt(story, 0)
        self.assertIn("苹果：红色", prompt)
        self.assertNotIn("香蕉：黄色", prompt)

    def test_story_requires_clear_beginning_and_ending(self):
        wrong = {**SCRIPT, "panels": [{**SCRIPT["panels"][0], "beat": "发展"}, SCRIPT["panels"][1]]}
        with self.assertRaisesRegex(ValueError, "首格必须是开端"):
            Story.model_validate(wrong)

    def test_story_rejects_unknown_visible_character(self):
        wrong = {**SCRIPT, "panels": [{**SCRIPT["panels"][0], "visible_characters": ["橙子"]},
                                       SCRIPT["panels"][1]]}
        with self.assertRaisesRegex(ValueError, "未登记的出场角色"):
            Story.model_validate(wrong)

    def test_reference_mode_transmits_both_images(self):
        story = Story.model_validate(SCRIPT)
        Services(self.client, {**self.settings, "IMAGE_MODE": "reference"}).illustrate(
            story, 1, [image_bytes(IMAGE), image_bytes(IMAGE)], IMAGE)
        request = self.requests[0]
        self.assertEqual(request.url.path, "/v1/images/edits")
        self.assertIn(b'filename="reference-1.jpg"', request.content)
        self.assertIn(b'filename="reference-2.jpg"', request.content)
        self.assertIn(b'filename="previous-panel.jpg"', request.content)

    def test_model_cast_voice_pcm_join(self):
        rate, track = Services(self.client, self.settings).narrate(Story.model_validate(SCRIPT), 0)
        self.assertEqual((rate, len(track)), (24000, 6020))
        self.assertEqual([json.loads(r.content)["voice_id"] for r in self.requests], ["tide", "stella"])

    def test_dashscope_one_key_tts_and_asr(self):
        service = Services(self.client, {"DASHSCOPE_API_KEY": "qwen-test", "TTS_PROVIDER": "dashscope",
                                              "ASR_PROVIDER": "dashscope"})
        rate, track = service.narrate(Story.model_validate(SCRIPT), 0)
        self.assertEqual((rate, len(track)), (24000, 6020))
        voices = [json.loads(request.content)["input"]["voice"] for request in self.requests]
        self.assertEqual(voices, ["Ethan", "Cherry"])
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "story.wav"
            audio.write_bytes(b"RIFF-test")
            self.assertEqual(service.transcribe(audio), "水果互相画画")
        self.assertEqual(json.loads(self.requests[-1].content)["model"], "qwen3-asr-flash")

    def test_narration_makes_silent_panel_playable(self):
        intro = {**SCRIPT["panels"][0], "narration": "香蕉想合照，又怕自己的斑点被看见。", "lines": []}
        story = Story.model_validate({**SCRIPT, "narrator_voice": "tide",
                                      "panels": [intro, SCRIPT["panels"][1]]})
        rate, track = Services(self.client, self.settings).narrate(story, 0)
        self.assertEqual((rate, len(track)), (24000, 10))
        self.assertEqual(json.loads(self.requests[0].content),
                         {"text": intro["narration"], "voice_id": "tide", "format": "pcm"})

    def test_narration_precedes_dialogue_with_separate_voice(self):
        intro = {**SCRIPT["panels"][0], "narration": "香蕉悄悄退了半步。"}
        story = Story.model_validate({**SCRIPT, "narrator_voice": "stella", "panels": [intro, SCRIPT["panels"][1]]})
        _, track = Services(self.client, self.settings).narrate(story, 0)
        audio = [json.loads(r.content) for r in self.requests]
        self.assertEqual([item["text"] for item in audio], [intro["narration"], *(line["text"] for line in intro["lines"])])
        self.assertEqual([item["voice_id"] for item in audio], ["stella", "tide", "stella"])
        self.assertEqual(len(track), 12030)

    def test_one_sentence_story_works_without_photo_observation(self):
        from app import app
        brief = "苹果和香蕉在窗边想拍合照。"
        with patch("app.Services", return_value=Services(self.client, self.settings)):
            result = TestClient(app).post("/api/plan", json={"request": brief})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json()["panels"]), 2)
        direction = json.loads(self.requests[0].content)["messages"]
        self.assertIn("角色动机", direction[0]["content"])
        self.assertEqual(json.loads(direction[1]["content"])["用户要求"], brief)
        self.assertEqual(len(self.requests), 2)
        for panel in result.json()["panels"]:
            self.assertEqual(len(panel["visual_checks"]), 2)

    def test_reviewed_visual_checks_are_shown_but_not_sent_to_image_provider(self):
        from app import app
        checks = ["香蕉握笔并碰到苹果肚子", "蓝星仍在香蕉身上", "只出现一支画笔"]
        panel = {**SCRIPT["panels"][1], "visual_checks": checks}
        reviewed = {**SCRIPT, "panels": [SCRIPT["panels"][0], panel]}
        service = Services(self.client, self.settings)
        with patch("app.Services", return_value=service), patch.object(service, "deepseek", side_effect=[SCRIPT, reviewed]):
            response = TestClient(app).post("/api/plan", json={"request": "香蕉给苹果画花"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["panels"][1]["visual_checks"], checks)
        self.assertEqual(self.requests, [])
        for check in checks:
            self.assertNotIn(check, result["image_prompts"][1])

    def test_invalid_checklist_is_flagged_for_the_reviewer(self):
        invalid = {**SCRIPT, "panels": [
            {**SCRIPT["panels"][0], "visual_checks": ["同一项", "同一项"]}, SCRIPT["panels"][1],
        ]}
        service = Services(self.client, self.settings)
        with patch.object(service, "deepseek", side_effect=[invalid, SCRIPT]) as planner:
            service.plan("水果", "拍合照")
        review = json.loads(planner.call_args.args[0])
        self.assertIn("成图验收项", review["校验问题"])

    def test_speech_transcription_upload(self):
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "story.wav"
            audio.write_bytes(b"RIFF-test")
            result = Services(self.client, self.settings).transcribe(audio)
        self.assertEqual(result, "水果互相画画")
        self.assertEqual(self.requests[0].url.path, "/v1/tools/asr")
        self.assertIn(b'filename="story.wav"', self.requests[0].content)

    def test_one_panel_route_makes_one_provider_request(self):
        from app import app
        client = TestClient(app)
        with patch("app.Services", side_effect=AssertionError):
            preview = client.post("/api/image-prompt/1", json={"story": SCRIPT, "revision": "雨天"})
        self.assertEqual(preview.status_code, 200)
        with patch("app.Services", return_value=Services(self.client, self.settings)):
            result = client.post("/api/illustrate/1", data={"story": json.dumps(SCRIPT), "revision": "雨天"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["content-type"], "image/png")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(json.loads(self.requests[0].content)["prompt"], preview.json()["prompt"])
