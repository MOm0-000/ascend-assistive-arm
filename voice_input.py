"""科大讯飞 IAT 单次录音识别；凭据通过环境变量提供。"""
import base64
from email.utils import formatdate
import hashlib
import hmac
import json
import os
import threading
import time
from urllib.parse import urlencode


def _signed_url(api_key, api_secret):
    date = formatdate(usegmt=True)
    origin = f"host: ws-api.xfyun.cn\ndate: {date}\nGET /v2/iat HTTP/1.1"
    signature = base64.b64encode(hmac.new(api_secret.encode(), origin.encode(),
                                       hashlib.sha256).digest()).decode()
    authorization = (f'api_key="{api_key}", algorithm="hmac-sha256", '
                     f'headers="host date request-line", signature="{signature}"')
    query = urlencode({"authorization": base64.b64encode(authorization.encode()).decode(),
                       "date": date, "host": "ws-api.xfyun.cn"})
    return "wss://ws-api.xfyun.cn/v2/iat?" + query


def asr_recognize(max_duration=10.0, interval_sec=0.04, on_partial=None):
    import pyaudio
    import websocket

    app_id = os.environ["XFYUN_APP_ID"]
    url = _signed_url(os.environ["XFYUN_API_KEY"], os.environ["XFYUN_API_SECRET"])
    results = []
    errors = []
    stopped = threading.Event()

    def on_message(ws, message):
        payload = json.loads(message)
        if payload["code"] != 0:
            errors.append(RuntimeError(f"讯飞 IAT 错误: {payload['code']} {payload.get('message', '')}"))
            ws.close()
            return
        data = payload.get("data", {})
        text = "".join(word["cw"][0]["w"] for word in data.get("result", {}).get("ws", []))
        results.append(text)
        if on_partial:
            on_partial(text)
        if data.get("status") == 2:
            ws.close()

    def on_error(ws, error):
        errors.append(RuntimeError(f"语音识别连接失败: {error}"))
        ws.close()

    def on_close(ws, status, message):
        stopped.set()

    def record(ws):
        audio = pyaudio.PyAudio()
        stream = None
        try:
            samples = int(16000 * interval_sec)
            stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000,
                                input=True, frames_per_buffer=samples)
            deadline = time.monotonic() + max_duration
            first = True
            while not stopped.is_set() and time.monotonic() < deadline:
                chunk = stream.read(samples)
                packet = {"data": {"status": 0 if first else 1, "format": "audio/L16;rate=16000",
                                   "audio": base64.b64encode(chunk).decode(), "encoding": "raw"}}
                if first:
                    packet.update(common={"app_id": app_id}, business={"domain": "iat",
                                  "language": "zh_cn", "accent": "mandarin", "vad_eos": 10000})
                ws.send(json.dumps(packet))
                first = False
            if not stopped.is_set():
                ws.send(json.dumps({"data": {"status": 2, "format": "audio/L16;rate=16000",
                                             "audio": "", "encoding": "raw"}}))
        except Exception as error:
            errors.append(RuntimeError(f"录音或发送失败: {error}"))
            ws.close()
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            audio.terminate()

    def on_open(ws):
        threading.Thread(target=record, args=(ws,), daemon=True).start()

    ws = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message,
                                on_error=on_error, on_close=on_close)

    def timeout():
        errors.append(TimeoutError("语音识别未在录音结束后返回结果"))
        ws.close()

    # 原实现会在回调异常或服务不关闭时无限等待。
    timer = threading.Timer(max_duration + 15, timeout)
    timer.daemon = True
    timer.start()
    try:
        ws.run_forever()  # 保留默认 TLS 证书验证。
    finally:
        timer.cancel()
        stopped.set()
        ws.close()
    if errors:
        raise errors[0]
    return "".join(results)
