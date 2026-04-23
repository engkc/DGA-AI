import json
import os
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS

load_dotenv()

app = Flask(__name__)
CORS(app, origins=["*"])

# =============================================================================
# AWS Configuration — reads from .env so you only update creds in one place
# =============================================================================
AWS_REGION            = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_SESSION_TOKEN     = os.getenv("AWS_SESSION_TOKEN")
MODEL_ARN             = os.getenv("MODEL_ARN", "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0")

session = boto3.Session(
    aws_access_key_id     = AWS_ACCESS_KEY_ID,
    aws_secret_access_key = AWS_SECRET_ACCESS_KEY,
    aws_session_token     = AWS_SESSION_TOKEN,
    region_name           = AWS_REGION,
)
bedrock_rt = session.client("bedrock-runtime", region_name=AWS_REGION)

# =============================================================================
# Chat endpoint
# =============================================================================
@app.route("/api/chat", methods=["POST"])
def chat():
    body          = request.get_json()
    messages      = body.get("messages", [])
    system_prompt = body.get("system", "")

    bedrock_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]

    # Debug: log how much content each message contains
    for i, m in enumerate(bedrock_messages):
        print(f"[Debug] msg[{i}] role={m['role']} chars={len(m['content'])}")
        # Check if UPLOADED DOCUMENTS section is present and log each doc size
        if '--- UPLOADED DOCUMENTS ---' in m['content']:
            import re
            docs = re.findall(r'\[DOCUMENT: (.+?) \|.*?CHARS: (\d+)', m['content'])
            for name, chars in docs:
                print(f"[Debug]   doc={name} chars_in_context={chars}")

    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 8096,
        "temperature": 0.2,
        "system": system_prompt,
        "messages": bedrock_messages,
    }

    try:
        response = bedrock_rt.invoke_model(
            modelId     = MODEL_ARN,
            contentType = "application/json",
            accept      = "application/json",
            body        = json.dumps(payload),
        )
        result = json.loads(response["body"].read())
        # Log stop reason to help debug empty responses
        stop_reason = result.get("stop_reason", "unknown")
        text = result.get("content", [{}])[0].get("text", "")
        print(f"[Bedrock] stop_reason={stop_reason}, response_chars={len(text)}")
        if not text:
            return jsonify({"error": f"Model returned empty response. stop_reason={stop_reason}. Input may be too large."}), 500
        return jsonify({"text": text})
    except (BotoCoreError, ClientError) as exc:
        print(f"[Bedrock ERROR] {exc}")
        return jsonify({"error": str(exc)}), 500

# =============================================================================
# OCR endpoint
# =============================================================================
@app.route("/api/ocr", methods=["POST"])
def ocr():
    """Use AWS Textract to OCR a JPEG/PNG image (rendered from a PDF page)."""
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file_bytes = request.files['file'].read()

    try:
        textract = session.client("textract", region_name=AWS_REGION)
        response = textract.detect_document_text(Document={'Bytes': file_bytes})
        blocks   = response.get("Blocks", [])
        lines    = [b["Text"] for b in blocks if b["BlockType"] == "LINE"]
        text     = "\n".join(lines)
        print(f"[OCR] Textract extracted {len(lines)} lines from image")
        return jsonify({"text": text, "lines": len(lines)})
    except (BotoCoreError, ClientError) as exc:
        print(f"[OCR] Textract error: {exc}")
        return jsonify({"error": str(exc)}), 500

# =============================================================================
# Health check
# =============================================================================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_ARN, "region": AWS_REGION})

if __name__ == "__main__":
    print("JAVI-Q backend running on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
