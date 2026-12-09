"""感知层（Perception）：把原始视频变成 LLM 可读的「多模态文档」。

真实链路（每条视频）：
  1. 抽关键帧：场景切分 / 均匀抽帧，例如
       ffmpeg -i video.mp4 -vf "select='gt(scene,0.3)',scale=512:-1" -vsync vfr frames/%03d.jpg
  2. ASR：语音转写（Whisper 类模型），得到 transcript；
  3. OCR：识别画面贴纸文字（"CURES ACNE IN 3 DAYS" 这类违规宣称常常只出现在贴纸里）；
  4. VLM：对关键帧做描述（产品是否清晰露出、场景、人物动作）；
  5. 多模态 Embedding：帧图像 + 文本进同一向量空间，供语义检索。

本 demo 的原始数据已经是 2~4 步的「预计算结果」（frames 字段即 VLM 描述 + OCR 文本），
所以默认用 PrecomputedPerception；ClaudeVisionPerception 展示了接入真实关键帧图像时如何调用 Claude 视觉能力。
"""
from __future__ import annotations

import base64
from pathlib import Path


class PrecomputedPerception:
    name = "precomputed"

    def perceive(self, post: dict) -> dict:
        return post


class ClaudeVisionPerception:
    """把关键帧图片交给 Claude，输出逐帧描述（含 OCR 文本与产品露出判断）。需要 Claude 凭证。"""
    name = "claude_vision"
    PROMPT = ("These are keyframes from one short-form video, in order. For each frame write one line: what is shown, any "
              "on-screen text verbatim (prefix with text overlay:), and whether a product is clearly visible. Be literal.")

    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def describe_keyframes(self, image_paths: list[str | Path]) -> list[str]:
        content: list[dict] = []
        for p in image_paths:
            data = base64.standard_b64encode(Path(p).read_bytes()).decode()
            media = "image/png" if str(p).lower().endswith(".png") else "image/jpeg"
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        content.append({"type": "text", "text": self.PROMPT})
        resp = self.client.messages.create(model=self.model, max_tokens=4000, output_config={"effort": "low"},
                                           messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in resp.content if b.type == "text")
        return [line.strip("-• ").strip() for line in text.splitlines() if line.strip()]
