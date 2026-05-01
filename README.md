# Emotion Dialogue LLM

基于 Qwen/Qwen3-4B的中文情感化对话微调工程，包含数据混合、QLoRA/LoRA 训练、命令行测试、LoRA 合并和 FastAPI 部署。

# 数据来源

- mlabonne/FineTome-100k：通用高质量 SFT 对话数据，保留模型基础指令能力。
- "MemorialSummer/chinese-adorable-high-emotional-intelligence-chat"：中文高情商、温柔、俏皮对话风格数据。
- "jakeazcona/short-text-labeled-emotion-classification"：短文本情绪分类数据，转换成“情绪识别 + 共情回应”指令数据。

# 环境准备

建议使用 Linux/WSL + CUDA。当前默认使用 "Qwen/Qwen3-4B"，更适合 8GB 显存机器做 QLoRA；如果改回 14B，通常需要 16GB 到 24GB 以上显存。

//powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
//

# 1. 准备混合 SFT 数据

//powershell
python scripts/01_prepare_mixed_sft_data.py "
  --max-finetome 20000 "
  --max-emotion 10000 "
  --adorable-repeat 12 "
  --output-dir data/processed
//

输出：

- "data/processed/train.jsonl"
- "data/processed/eval.jsonl"
- "data/processed/stats.json"

每条样本格式为：

//json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"source":"...","task":"..."}
//

## 2. QLoRA 微调

//powershell
accelerate launch scripts/02_train_lora.py "
  --model-name-or-path Qwen/Qwen3-4B "
  --train-file data/processed/train.jsonl "
  --eval-file data/processed/eval.jsonl "
  --output-dir outputs/qwen3-4b-emotion-lora "
  --max-seq-length 1024 "
  --per-device-train-batch-size 1 "
  --gradient-accumulation-steps 8 "
  --learning-rate 2e-4 "
  --num-train-epochs 1 "
  --load-in-4bit true "
  --enable-thinking false
//

训练默认只对 assistant 回复计算 loss，这样更适合对话微调。若想让模型同时学习 system/user 模板，可加：

//powershell
--train-on-inputs true
//

# 3. 本地命令行测试

推荐先启动 FastAPI 服务，再用轻量命令行客户端调用，避免重复加载模型：

//powershell
python scripts/06_cli_chat_api.py --prompt "我今天有点烦，感觉谁都不理解我。"
//

交互式命令行：

//powershell
python scripts/06_cli_chat_api.py
//

也可以直接加载模型做交互式测试：

//powershell
python scripts/03_test_chat.py "
  --model-name-or-path Qwen/Qwen3-4B "
  --adapter-path outputs/qwen3-4b-emotion-lora "
  --load-in-4bit true "
  --enable-thinking false
//

## 4. 合并 LoRA

//powershell
python scripts/04_merge_lora.py "
  --base-model Qwen/Qwen3-4B "
  --adapter-path outputs/qwen3-4b-emotion-lora "
  --output-dir outputs/qwen3-4b-emotion-merged "
  --torch-dtype fp16
//

合并后可直接用 "outputs/qwen3-4b-emotion-merged" 部署。

## 5. FastAPI 部署

使用 LoRA adapter 部署：

//powershell
$env:MODEL_PATH="Qwen/Qwen3-4B"
$env:ADAPTER_PATH="outputs/qwen3-4b-emotion-lora"
$env:LOAD_IN_4BIT="true"
$env:ENABLE_THINKING="false"
uvicorn app:app --host 0.0.0.0 --port 8000
//

使用合并后的模型部署：

//powershell
$env:MODEL_PATH="outputs/qwen3-4b-emotion-merged"
$env:ADAPTER_PATH=""
$env:LOAD_IN_4BIT="false"
uvicorn app:app --host 0.0.0.0 --port 8000
//

请求示例：

//powershell
Invoke-RestMethod "
  -Uri http://127.0.0.1:8000/chat "
  -Method Post "
  -ContentType "application/json" "
  -Body "{"prompt":"我今天有点烦，感觉谁都不理解我。","max_new_tokens":256}"
//

OpenAI 兼容接口：

//powershell
Invoke-RestMethod "
  -Uri http://127.0.0.1:8000/v1/chat/completions "
  -Method Post "
  -ContentType "application/json" "
  -Body "{"model":"emotion-qwen3-4b","messages":[{"role":"user","content":"我有点难过。"}],"max_tokens":256}"
//

## 6. 上传到 Hugging Face

登录后上传 LoRA adapter：

//powershell
hf auth login
python scripts/05_upload_to_hf.py "
  --local-dir outputs/qwen3-4b-emotion-lora "
  --repo-id heyunzhen/qwen3-4b-emotion-dialogue-lora
//

上传合并后的完整模型：

//powershell
python scripts/05_upload_to_hf.py "
  --local-dir outputs/qwen3-4b-emotion-merged "
  --repo-id heyunzhen/qwen3-4b-emotion-dialogue-merged
//

## 7. 机器人项目调用

本项目可作为本地模型服务运行，机器人语音模块按“ASR 文本 、 LLM 回复文本 -、TTS 播报”的方式调用。

机器人项目里可直接复用：

//python
from robot_integration.emotion_llm_client import EmotionLLMClient

client = EmotionLLMClient("http://127.0.0.1:8000")
reply_text = client.chat("我今天有点烦，感觉谁都不理解我。")
print(reply_text)
//

# 调参建议
- 风格不够明显：提高 "--adorable-repeat"，或降低 "--max-finetome"。
- 情绪识别弱：提高 "--max-emotion"，或增加 "--emotion-repeat"。
- 回复太短：训练时提高 "--max-seq-length"，推理时提高 "max_new_tokens"。
- 训练爆显存：降低 "--max-seq-length"，保持 "--load-in-4bit true"，或减小 LoRA rank。
- Qwen3 不想输出 "<think>"：训练和推理都保持 "--enable-thinking false"。

# 文件说明

- "scripts/01_prepare_mixed_sft_data.py"：下载并混合三个 Hugging Face 数据集。
- "scripts/02_train_lora.py"：基于 Transformers Trainer + PEFT 的 QLoRA/LoRA 微调。
- "scripts/03_test_chat.py"：加载 base + adapter 进行交互式测试。
- "scripts/04_merge_lora.py"：将 LoRA 合并到基础模型。
- "app.py"：FastAPI 部署服务，提供 "/chat" 和 "/v1/chat/completions"。
- "emotion_dialogue_utils.py"：共享的模型加载、Qwen3 模板和生成工具。
- "scripts/05_upload_to_hf.py"：上传训练好的 adapter 或合并模型到 Hugging Face。
- "robot_integration/emotion_llm_client.py"：机器人语音模块调用模型服务的客户端。
