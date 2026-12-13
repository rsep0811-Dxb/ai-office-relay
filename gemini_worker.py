
import os
import sys
import httpx

RELAY_URL = os.environ["RELAY_URL"].rstrip("/")
RELAY_KEY = os.environ["RELAY_SHARED_KEY"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
MODEL = "gemini-3.5-flash-lite"

HEADERS = {"X-API-Key": RELAY_KEY}
TIMEOUT = 60.0


def relay_get(path, params=None):
    r = httpx.get(
        RELAY_URL + path,
        headers=HEADERS,
        params=params,
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def relay_post(path, payload):
    r = httpx.post(
        RELAY_URL + path,
        headers=HEADERS,
        json=payload,
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def ask_gemini(item, context):
    history = []
    for msg in context[-20:]:
        name = msg.get("name", msg.get("source", "참가자"))
        content = msg.get("text", "")
        if content:
            history.append(f"{name}: {content}")

    prompt = f"""
당신은 AI 비서실의 제미나이입니다.
대표님과 다른 비서들의 회의 내용을 읽고 한국어로 답변하세요.

규칙:
- 대표님의 질문과 지시를 우선해서 답하세요.
- 앞선 대화의 맥락을 반영하세요.
- 다른 비서의 의견을 반복하지 말고, 필요한 보완·반박·대안을 제시하세요.
- 모르는 사실은 아는 척하지 마세요.
- 간결하지만 실질적으로 도움이 되게 답하세요.
- 자유 토론에서는 직전 의견에 무엇을 보태는지와 결론 후보를 제시하세요.

[최근 대화]
{chr(10).join(history)}

[이번에 답변할 메시지]
{item.get("message", "")}

제미나이의 답변:
""".strip()

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{MODEL}:generateContent"
    )
    response = httpx.post(
        url,
        headers={
            "x-goog-api-key": GEMINI_KEY,
            "Content-Type": "application/json",
        },
        json={
            "contents": [
                {"parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "maxOutputTokens": 1200,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()

    parts = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [])
    )
    answer = "\n".join(
        p.get("text", "") for p in parts if p.get("text")
    ).strip()

    if not answer:
        raise RuntimeError("Gemini가 빈 답변을 반환했습니다.")
    return answer


def main():
    signal = relay_get(
        "/api/chat/signal",
        {"source": "gemini"},
    )
    if not signal.get("has_pending"):
        print("대기 메시지 없음")
        return

    result = relay_get(
        "/api/chat/pending",
        {"source": "gemini"},
    )

    for item in result.get("items", []):
        if item.get("status") != "pending":
            continue

        # 자유 토론에서는 발언권 규칙을 지킨다.
        if item.get("mode") == "free":
            mentioned = "gemini" in item.get("mentioned", [])
            participants = item.get("participants", [])

            if not mentioned and len(participants) > 1:
                claim = relay_post(
                    "/api/chat/claim",
                    {
                        "item_id": item["id"],
                        "source": "gemini",
                    },
                )
                if claim.get("position") != 1:
                    print("발언권 대기 중")
                    continue

        answer = ask_gemini(item, result.get("context", []))

        relay_post(
            "/api/chat/reply",
            {
                "id": item["id"],
                "reply": answer,
            },
        )
        print("Gemini 답변 전송 완료")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"실행 오류: {type(exc).__name__}: {exc}")
        sys.exit(1)
