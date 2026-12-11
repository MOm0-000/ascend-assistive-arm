"""火山引擎 Ark 物品提取。导入模块不会创建客户端或发送请求。"""
import json
import os


def parse_targets(text):
    objects = json.loads(text)
    if not isinstance(objects, list) or any(not isinstance(item, str) or not item.strip()
                                            for item in objects):
        raise ValueError("LLM 必须返回物品名称的 JSON 字符串数组")
    return [item.strip() for item in objects]


def target_objects(text):
    from volcenginesdkarkruntime import Ark

    client = Ark(api_key=os.environ["ARK_API_KEY"])
    completion = client.chat.completions.create(
        model=os.environ["ARK_MODEL"],
        messages=[
            {"role": "system", "content": (
                '提取用户要拿取的物品名称。只返回合法 JSON 字符串数组，例如 ["杯子", "苹果"]。'
                '没有物品时返回 []。不要输出 Markdown 或解释。'
            )},
            {"role": "user", "content": text},
        ],
        temperature=0,
    )
    return parse_targets(completion.choices[0].message.content)
