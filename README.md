# 漫画导演（A Photo, and Then）

**图片驱动的多模态有声绘本生成工具**（人工智能交互技术课程项目，纯软件方案）。

用户上传或拍摄 1–4 张参考图片（支持儿童白纸手绘草图、玩具摆拍或生活照片），输入一句故事灵感或直接语音口述，系统即可完成**视觉识别 → 故事与有声分镜规划 → 角色一致的逐页插画生成 → 旁白与角色配音合成**，并在内置翻页阅读界面中逐页观看与自动播放配音，支持单格人工验收、局部修图重画与 PNG 合图导出。

---

## 核心功能与技术架构

```text
参考图片 ──► 智能识别（本地 YOLO26n + OpenCV + 硅基流动 VLM 语义增强，离线自动降级）──► 可编辑角色观察
                                                                                              │
文字 / 录音 ──► SenseVoiceSmall 语音转写 ──► 故事灵感 ────────────────────────────────────────┴──► 大模型导演编剧 + 审稿校验
                                                                                                          │
                          ┌───────────────────────────────────────────────────────────────────────────────┤
                          ▼                                                                               ▼
               逐格插画生成与单格局部修图                                                       逐格旁白与多角色配音
      （Qwen-Image-Edit-2509 原图锁定 / Qwen-Image）                                          （edge-tts + miniaudio）
                          │                                                                               │
                          └───────────────────────────────► 内置翻页有声绘本阅读器 & PNG 合图导出 ◄────────┘
```

- **视觉感知**（`vision.py`、`pipeline.py`）：本地 `YOLO26n` + `OpenCV` 提取检测框、闭合前景、轮廓几何与主色（含棕色识别与白底草图低置信度误报过滤）；在线默认结合硅基流动视觉大模型 `Qwen/Qwen3-VL-32B-Instruct` 精准识别手绘主体、花纹与随身物品，断网或设置 `VISION_PROVIDER=local` 时自动降级为纯本地识别。
- **大模型推理与分镜规划**（`pipeline.py`、`prompts/`）：采用「导演初稿 → 审稿校验 → 结构修复」流程，根据角色观察和故事灵感规划 2–6 页含开端/发展/转折/高潮/结局的完整分镜，输出固定视觉锚点、逐格动作状态、旁白、对白与人工验收项；支持 `POST /api/revise-prompt/{index}` 用 LLM 将修改需求无冲突融合进单格提示词。
- **AIGC 图像生成与一致性控制**（`pipeline.py`）：
  - 上传参考图时，默认调用 `Qwen/Qwen-Image-Edit-2509` 锚定原图角色外观（保持毛色、斑点与随身配饰跨页一致）并按分镜自由绘制新场景和姿态；
  - 单格调整重画支持「基于当前插画局部修改」或「融合重写提示词后重新构图」，并支持直接编辑单格画面描述；
  - 无参考图时使用 `Qwen/Qwen-Image`（`1472x1140` 横版），同时兼容 `Kwai-Kolors/Kolors`、阿里云百炼及 OpenAI 兼容接口。
- **语音交互**（`app.py`、`pipeline.py`）：浏览器录音自动转 16 kHz 单声道 PCM WAV，经硅基流动 `FunAudioLLM/SenseVoiceSmall` 转写；配音通过 `edge-tts`（`zh-CN-XiaoxiaoNeural` / `zh-CN-YunxiNeural`）分段合成并用 `miniaudio` 解码拼接为 24 kHz 单声道 WAV。

---

## 目录结构

```text
.
├── app.py                   # FastAPI 后端与接口路由
├── pipeline.py              # VLM 识别、故事编剧/审稿、提示词改写、生图、ASR/TTS 服务封装
├── vision.py                # 本地 YOLO26n 目标检测、OpenCV 色彩/前景分析与 VLM 结果融合
├── prompts/
│   ├── director.md          # 绘本导演编剧提示词模板
│   └── reviewer.md          # 生图前分镜审稿提示词模板
├── web/
│   ├── index.html           # 单页前端界面与内置有声绘本阅读弹窗
│   ├── studio.js            # 前端交互、录音转码、逐格预览/验收/局部修图与合图导出
│   └── style.css            # 页面样式
├── demo/                    # 演示视频与复现测试素材
│   ├── demo.mp4             # 软件运行演示视频
│   ├── 一句话故事概括.md      # 演示用例故事灵感
│   ├── 小孩草稿_背蓝书包的小狗.jpg
│   ├── 小孩草稿_戴皇冠撑红伞的小恐龙.jpg
│   ├── 小孩草稿_戴红围巾的小猫与小熊.jpg
│   ├── 小孩草稿_小兔子与红蓝火箭.jpg
│   └── 雨窗木桌上的红苹果与蓝咖啡杯.png
├── test_comic.py            # 离线自动化单元测试（39 项）
├── requirements.txt         # Python 依赖清单
├── .env.example             # 环境变量配置示例
└── .gitignore               # 忽略本地密钥（.env）、权重（*.pt）及临时文件
```

---

## 环境要求与安装步骤

### 1. 环境准备

- **Python 3.11+**（已在 Python 3.11 / 3.14 环境验证）
- 现代桌面浏览器（Chrome / Edge / Safari）

### 2. 安装依赖

在仓库根目录执行：

```bash
# 建议创建并激活虚拟环境
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### 3. 获取本地视觉权重（必要资源）

由于仓库不提交二进制模型文件（`.gitignore` 排除了 `*.pt`），请从 [Ultralytics YOLO26 (HuggingFace)](https://huggingface.co/Ultralytics/YOLO26) 下载 `yolo26n.pt`，放到仓库根目录（与 `app.py` 同级）；若课程实验环境上级目录已存在 `../lab/yolo26n.pt`，程序也会自动读取。

### 4. 配置环境变量

复制配置示例为本地 `.env`（`.env` 已被 `.gitignore` 忽略，**切勿提交真实 API Key**）：

```bash
# macOS / Linux
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

编辑 `.env`，按使用的接口填入 Key 与模型参数：

| 变量名 | 说明 | 推荐 / 默认值 |
| --- | --- | --- |
| `LLM_PROVIDER` | 故事规划服务商：`school` / `deepseek` / `siliconflow` / `dashscope` | `school`（或 `deepseek`） |
| `SCHOOL_API_KEY` / `SCHOOL_BASE_URL` | 学校接口 Key 与 Base URL（当 `LLM_PROVIDER=school` 时必填） | — |
| `DEEPSEEK_API_KEY` | DeepSeek API Key（当 `LLM_PROVIDER=deepseek` 时必填） | — |
| `SILICONFLOW_API_KEY` | 硅基流动 API Key（用于 VLM 识别、生图、语音转写） | — |
| `VISION_PROVIDER` | 视觉识别模式：`auto`（VLM+本地，失败自动降级）/ `local`（纯离线本地） | `auto` |
| `VLM_MODEL` | 硅基流动视觉模型 ID | `Qwen/Qwen3-VL-32B-Instruct` |
| `IMAGE_PROVIDER` | 生图服务商：`siliconflow` / `dashscope` / `openai_compatible` | `siliconflow` |
| `IMAGE_MODEL` | 纯文生图模型 ID（可改为 `Kwai-Kolors/Kolors` 使用免费文生图） | `Qwen/Qwen-Image` |
| `IMAGE_EDIT_MODEL` | 参考图锁定与单格修图模型 ID | `Qwen/Qwen-Image-Edit-2509` |
| `IMAGE_MODE` | `auto`（有参考图自动锁定角色）/ `prompt`（纯文生图） | `auto` |
| `ASR_PROVIDER` | 语音识别服务商：`siliconflow` / `dashscope` / `deepseek` | `siliconflow` |
| `TTS_PROVIDER` | 语音合成服务商：`edge`（免费免 Key，需联网）/ `dashscope` / `deepseek` | `edge` |

---

## 启动运行

```bash
python app.py
```

默认监听 <http://127.0.0.1:7863/>，在浏览器中打开即可使用。如需更换端口（例如 `7865`）：

```bash
# macOS / Linux
COMIC_PORT=7865 python app.py

# Windows PowerShell
$env:COMIC_PORT = "7865"
python app.py
```

> 若在 Windows 受限终端中报外网连接被拦截（`WinError 10013`），请在系统自带 PowerShell 中重新启动 `python app.py`。

---

## 复现步骤

### 方式一：使用内置素材复现完整绘本流程

1. **上传参考图并识别**：打开 <http://127.0.0.1:7863/>，点击「上传图片」，选择 `demo/小孩草稿_背蓝书包的小狗.jpg`（或 `demo/雨窗木桌上的红苹果与蓝咖啡杯.png`），点击「智能识别」。预览区会显示主体框与标签（如 `小狗（蓝色书包）`），下方「角色观察」自动填入主体外观、斑纹配色与随身物品，可按需手动微调。
2. **输入故事灵感**：在「故事灵感」中输入一句话（例如直接复制 `demo/一句话故事概括.md` 中的内容，或输入「背蓝书包的小狗在公园遇上下雨，借荷叶当雨伞开心回家」），也可点击「录音」口述并自动转写。
3. **规划分镜**：点击「规划故事与分镜」，查看生成的完整故事、2–6 页剧情阶段、旁白/对白、成图验收清单以及可直接编辑的单格提示词。
4. **生成与阅读有声绘本**：点击「生成整本绘本」，系统逐页生成角色一致的插画与配音，完成后自动弹出翻页阅读界面（支持按钮与键盘左右方向键翻页并自动播放本页音频）。
5. **单格验收、局部修图与导出**：若某格细节需调整，可在「成图验收」标记「需修正」并点击「将未通过项填入画面调整」，或在「调整这页的画面」直接输入修改指令（勾选「基于当前插画局部修改」可保留角色与场景仅改指定细节，取消勾选则由 LLM 融合改写提示词后重新构图），点击「重画这格」即可；全部满意后可点击「下载合图」导出 PNG。

### 方式二：运行离线自动化测试

测试使用 Mock 外部接口，无需联网、不消耗 API 额度：

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

预期结果：共 **39 项测试全部通过**（覆盖本地视觉色彩/前景/低置信度过滤、VLM 混合识别与离线降级、两阶段分镜校验与修复、提示词融合改写、原图锁定与局部修图请求构造、ASR/TTS 拼接及核心路由）。

可选前端语法检查（需本机安装 Node.js）：

```bash
node --check web/studio.js
```

---

## 主要后端接口

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/analyze` | `POST` | 上传图片，返回检测框、几何配色特征与 VLM 融合后的结构化观察 |
| `/api/transcribe` | `POST` | 上传 16 位 PCM WAV 录音，返回语音转写文本 |
| `/api/plan` | `POST` | 根据角色观察、故事灵感、画风与配音偏好规划并审稿生成分镜 JSON |
| `/api/image-prompt/{index}` | `POST` | 预览指定页实际发送给生图模型的完整提示词（不触发生图） |
| `/api/revise-prompt/{index}` | `POST` | 使用 LLM 将用户画面调整融合改写进该页提示词，消除新旧冲突 |
| `/api/illustrate/{index}` | `POST` | 生成或局部修改指定页插画，返回 PNG |
| `/api/narrate/{index}` | `POST` | 按顺序合成指定页的旁白与角色对白，返回 24 kHz 单声道 WAV |

---

## 开源与外部服务致谢

- 开源框架与库：[FastAPI](https://fastapi.tiangolo.com/)、[Ultralytics YOLO26](https://huggingface.co/Ultralytics/YOLO26)、[OpenCV](https://github.com/opencv/opencv)、[Pillow](https://python-pillow.org/)、[Pydantic](https://docs.pydantic.dev/)、[edge-tts](https://github.com/rany2/edge-tts)、[miniaudio](https://github.com/irmen/pyminiaudio)
- 在线模型服务：[硅基流动 SiliconFlow](https://siliconflow.cn/)（`Qwen/Qwen3-VL-32B-Instruct`、`Qwen/Qwen-Image-Edit-2509`、`Qwen/Qwen-Image`、`Kwai-Kolors/Kolors`、`FunAudioLLM/SenseVoiceSmall`）、DeepSeek / 校内大模型接口 / 阿里云百炼（可选配置）
