"""GPT teacher and checkpoint-native Neso policy with the same image and sensor prompt."""

import base64
import io
import json
import os
from pathlib import Path

from .schema import MODEL, REVISION, TASK, TOOLS, parse_call, user_text


def rgb_image(rgb):
    from PIL import Image

    if isinstance(rgb, Image.Image):
        return rgb.convert("RGB")
    return Image.fromarray(rgb).convert("RGB")


def messages(rgb, obs, history):
    return [
        {"role": "system", "content": TASK},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb_image(rgb)},
                {"type": "text", "text": user_text(obs, history)},
            ],
        },
    ]


class GPTTeacher:
    def __init__(self, model):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("GPT collection needs OPENAI_API_KEY")
        from openai import OpenAI

        self.client = OpenAI(timeout=60.0, max_retries=1)
        self.model = model

    def act(self, rgb, observation, history):
        image = io.BytesIO()
        rgb_image(rgb).save(image, format="PNG")
        image_url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")
        msg = (
            self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": TASK},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": user_text(observation, history)},
                        ],
                    },
                ],
                tools=TOOLS,
                tool_choice="required",
                parallel_tool_calls=False,
            )
            .choices[0]
            .message
        )
        if len(msg.tool_calls or []) != 1:
            raise ValueError("GPT did not return exactly one tool call")
        call = msg.tool_calls[0].function
        return {"name": call.name, "arguments": json.loads(call.arguments)}


def load_base(model_id):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    # 优先使用本机已核对版本的权重。
    project_copy = Path(__file__).resolve().parents[1] / "models" / "Neso-4B"
    snapshot_meta = project_copy / ".cache/huggingface/download/config.json.metadata"
    if (
        model_id == MODEL
        and snapshot_meta.is_file()
        and snapshot_meta.read_text().splitlines()[0] == REVISION
        and len(list(project_copy.glob("model-*-of-*.safetensors"))) == 2
    ):
        model_id = str(project_copy)
    if model_id != MODEL and not Path(model_id).is_dir():
        raise ValueError("expected the pinned Neso-4B or a local Neso-4B snapshot directory")
    source = {} if Path(model_id).is_dir() else {"revision": REVISION}
    processor = AutoProcessor.from_pretrained(model_id, **source)
    if not processor.chat_template:
        raise ValueError("checkpoint has no multimodal chat template")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cpu" or torch.cuda.is_bf16_supported() else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, dtype=dtype, device_map={"": device}, **source
    )
    return processor, model


def encode(processor, messages, generation):
    return processor.apply_chat_template(
        messages,
        tools=TOOLS,
        add_generation_prompt=generation,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


class NesoPolicy:
    def __init__(self, model, adapter=None):
        self.processor, self.model = load_base(model)
        if adapter is not None:
            from peft import PeftModel

            # 只在 SFT 模式下加载训练得到的增量权重。
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.processor.tokenizer.padding_side = "left"

    def act(self, rgb, observation, history):
        import torch

        batch = encode(self.processor, messages(rgb, observation, history), True).to(self.model.device)
        with torch.inference_mode():
            ids = self.model.generate(**batch, do_sample=False, max_new_tokens=256)
        # 跳过输入部分，只解析本轮新生成的指令。
        output = self.processor.tokenizer.decode(
            ids[0, batch.input_ids.shape[-1] :], skip_special_tokens=False
        )
        return parse_call(output)


def make_policy(method, model=None, adapter=None):
    if method == "gpt":
        if os.getenv("GPT_TRANSPORT") == "codex-cli":
            from .cli_teacher import CLITeacher

            return CLITeacher(model or os.getenv("GPT_MODEL", "gpt-6.2-astra"))
        return GPTTeacher(model or os.environ.get("GPT_MODEL", "gpt-4.1"))
    if method == "sft" and adapter is None:
        raise ValueError("SFT deployment needs --adapter")
    if method not in ("neso", "sft") or (method == "neso" and adapter is not None):
        raise ValueError("invalid method/adapter combination")
    return NesoPolicy(model or MODEL, adapter)
