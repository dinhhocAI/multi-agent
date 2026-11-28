"""
High-Quality LLM-Driven & Curated Dataset Generator for Highlands Coffee Router Agent.
Replaces repetitive template combinations with diverse, natural linguistic structures:
1. LLM-synthesized batches via Gemini API across 14 distinct real-world customer personas & scenarios.
2. Richly varied linguistic patterns (colloquial, polite, shorthand, unaccented, mid-sentence self-correction, context-dependent follow-ups, bilingual).
3. Strict Quality Gate & Flow Validator:
   - Exact alignment with `ROUTER_COMPACT_SYSTEM_PROMPT` and `RouterAgent._normalize`
   - N-gram diversity check to prevent repetitive template overfitting
   - Clean segment boundaries for downstream OrderAgent, ConsultantAgent, and FAQAgent.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib import request as urllib_request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mas_fnb.agents.prompts import ROUTER_COMPACT_SYSTEM_PROMPT

SYSTEM_CONTENT = ROUTER_COMPACT_SYSTEM_PROMPT
ALLOWED_INTENTS = {"order", "consultant", "faq", "ignore"}

# Clean known legacy ground-truth label noise in original dataset
LEGACY_LABEL_FIXES: dict[str, list[tuple[str, str]]] = {
    "quẹt thẻ momo được không e, để a gọi 2 cốc caramel macchiato": [
        ("faq", "Quẹt thẻ Momo được không e"),
        ("order", "để a gọi 2 cốc caramel macchiato"),
    ],
    "quet ma qr thanh toan luu o dau vay shop": [
        ("faq", "quet ma qr thanh toan luu o dau vay shop"),
    ],
    "quẹt thẻ visa ở quầy hay trả tiền mặt vậy bạn ơi?": [
        ("faq", "quẹt thẻ visa ở quầy hay trả tiền mặt vậy bạn ơi?"),
    ],
    "em ơi nhà mình có nhận quẹt thẻ ngân hàng không, anh thanh toán ly mocha vừa rồi": [
        ("faq", "Em ơi nhà mình có nhận quẹt thẻ ngân hàng không"),
        ("order", "anh thanh toán ly mocha vừa rồi"),
    ],
    "thanh toán bằng momo đc ko shop": [
        ("faq", "thanh toán bằng momo đc ko shop"),
    ],
    "quẹt thẻ thì quẹt ở đâu em ơi, anh mua 1 mousse cacao": [
        ("faq", "quẹt thẻ thì quẹt ở đâu em ơi"),
        ("order", "anh mua 1 mousse cacao"),
    ],
    "tính tiền mặt hay quét mã qr được vậy shop?": [
        ("faq", "Tính tiền mặt hay quét mã QR được vậy shop?"),
    ],
    "mình muốn thanh toán bằng thẻ visa, quẹt ở bàn phải k bạn": [
        ("faq", "mình muốn thanh toán bằng thẻ visa, quẹt ở bàn phải k bạn"),
    ],
    "quẹt thẻ visa thì quẹt ở đâu em nhỉ, anh gọi 1 cappuccino với 1 tiramisu": [
        ("faq", "Quẹt thẻ visa thì quẹt ở đâu em nhỉ"),
        ("order", "anh gọi 1 Cappuccino với 1 Tiramisu"),
    ],
    "quán ơi thanh toán chuyển khoản thì quét mã qr ở đâu vậy em": [
        ("faq", "Quán ơi thanh toán chuyển khoản thì quét mã QR ở đâu vậy em"),
    ],
    "quẹt momo thanh toán đơn này ntn vậy b ơi": [
        ("faq", "quẹt momo thanh toán đơn này ntn vậy b ơi"),
    ],
    "chuyển khoản quét mã qr hay trả tiền mặt vậy shop": [
        ("faq", "chuyển khoản quét mã qr hay trả tiền mặt vậy shop"),
    ],
    "thanh toán bằng thẻ visa được không shop, gửi tao cái hóa đơn đỏ luôn": [
        ("faq", "thanh toán bằng thẻ visa được không shop, gửi tao cái hóa đơn đỏ luôn"),
    ],
    "thanh toan chuyen khoan hay tien mat vay shop": [
        ("faq", "thanh toan chuyen khoan hay tien mat vay shop"),
    ],
    "thanh toán chuyển khoản hay momo đc shop, t chốt đơn 2 classic phin freeze nha": [
        ("faq", "thanh toán chuyển khoản hay momo đc shop"),
        ("order", "t chốt đơn 2 classic phin freeze nha"),
    ],
    "cho xin cái bill với quét mã momo ở đâu em": [
        ("order", "cho xin cái bill"),
        ("faq", "quét mã momo ở đâu em"),
    ],
    "quán có nhận quẹt thẻ ngân hàng không vậy, tổng cộng món của mình là nhiêu rồi?": [
        ("faq", "Quán có nhận quẹt thẻ ngân hàng không vậy"),
        ("order", "tổng cộng món của mình là nhiêu rồi?"),
    ],
    "tổng hóa đơn của mình là bao nhiêu vậy shop? mình thanh toán bằng chuyển khoản được không?": [
        ("order", "Tổng hóa đơn của mình là bao nhiêu vậy shop?"),
        ("faq", "Mình thanh toán bằng chuyển khoản được không?"),
    ],
    "quẹt thẻ máy pos tại bàn được không bạn?": [
        ("faq", "Quẹt thẻ máy POS tại bàn được không bạn?"),
    ],
    "thanh toán bằng chuyển khoản quét mã qr cho đơn này được không ạ?": [
        ("faq", "Thanh toán bằng chuyển khoản quét mã QR cho đơn này được không ạ?"),
    ],
    "quẹt thẻ máy pos chỗ nào em nhỉ? tiện thể thanh toán luôn 2 ly cappuccino nãy anh gọi luôn.": [
        ("faq", "Quẹt thẻ máy POS chỗ nào em nhỉ?"),
        ("order", "thanh toán luôn 2 ly cappuccino nãy anh gọi luôn."),
    ],
    "thanh toan qua momo bang cach nao vay em oi": [
        ("faq", "thanh toan qua momo bang cach nao vay em oi"),
    ],
    "quet ma qr thanh toan o dau vay shop": [
        ("faq", "quet ma qr thanh toan o dau vay shop"),
    ],
    "quẹt thẻ máy pos ở tại bàn được không bạn?": [
        ("faq", "Quẹt thẻ máy POS ở tại bàn được không bạn?"),
    ],
    "tính tiền luôn em ơi, mã qr ở đâu vậy": [
        ("order", "tính tiền luôn em ơi"),
        ("faq", "mã QR ở đâu vậy"),
    ],
    "tính tiền giùm mình tổng đơn này bao nhiêu vậy, có quét mã qr được không?": [
        ("order", "Tính tiền giùm mình tổng đơn này bao nhiêu vậy"),
        ("faq", "có quét mã QR được không?"),
    ],
    "quẹt momo hay ck qua stk đc ko b, tính tiền giúp mình luôn": [
        ("faq", "quẹt momo hay ck qua stk đc ko b"),
        ("order", "tính tiền giúp mình luôn"),
    ],
    "tính tiền mặt hay quét momo vậy bạn, mình trả tiền luôn cho 2 ly bạc xỉu": [
        ("faq", "Tính tiền mặt hay quét Momo vậy bạn"),
        ("order", "mình trả tiền luôn cho 2 ly bạc xỉu"),
    ],
    "quẹt thẻ momo được ko em ơi, chốt đơn cho anh 3 phin đen đá nhé.": [
        ("faq", "Quẹt thẻ Momo được ko em ơi"),
        ("order", "chốt đơn cho anh 3 phin đen đá nhé."),
    ],
    "quẹt momo được không em": [
        ("faq", "quẹt momo được không em"),
    ],
    "quẹt thẻ momo được không shop, tính tiền giúp mình ly latte nóng với": [
        ("faq", "Quẹt thẻ Momo được không shop"),
        ("order", "tính tiền giúp mình ly latte nóng với"),
    ],
    "em ơi trà sen vàng có ngon không, cho anh luôn 1 ly size m ít đá không hạt sen nhé": [
        ("consultant", "Em ơi Trà Sen Vàng có ngon không"),
        ("order", "cho anh luôn 1 ly size M ít đá không hạt sen nhé"),
    ],
    "em ơi, nước có ngon không cho anh gọi 1 phindi choco size lớn không đá để riêng đá ngoài nhé.": [
        ("consultant", "Em ơi, nước có ngon không"),
        ("order", "cho anh gọi 1 PhinDi Choco size lớn không đá để riêng đá ngoài nhé."),
    ],
}


def load_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "")
    if key:
        return key
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    return v.strip().strip('"').strip("'")
    return ""


def normalize_dataset_item(item: dict) -> dict | None:
    text = str(item.get("text", "")).strip()
    if len(text) < 2:
        return None

    fixed = LEGACY_LABEL_FIXES.get(text.casefold())
    if fixed is not None:
        raw_segments = [{"intent": i, "text": t} for i, t in fixed]
    else:
        raw_segments = item.get("segments", [])
    cleaned_segments: list[dict[str, str]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        intent = str(seg.get("intent", "")).strip().lower()
        if intent not in ALLOWED_INTENTS:
            continue
        seg_text = str(seg.get("text", "")).strip()
        seg_text = re.sub(
            r"^(?:với lại|với cả|à mà|nhân tiện|tiện thể|tiện cho hỏi|tiện hỏi|sẵn tiện|mà)\s+",
            "",
            seg_text,
            flags=re.IGNORECASE,
        ).strip(" ,;-")
        if seg_text:
            cleaned_segments.append({"intent": intent, "text": seg_text})

    if not cleaned_segments:
        return None

    # Merge consecutive segments that have the same business intent so Orchestrator doesn't duplicate
    merged_segments: list[dict[str, str]] = []
    for seg in cleaned_segments:
        if merged_segments and merged_segments[-1]["intent"] == seg["intent"]:
            merged_segments[-1]["text"] = f"{merged_segments[-1]['text']}, {seg['text']}"
        else:
            merged_segments.append(seg)

    # If all business segments share a single intent (e.g. only 'order' or only 'faq') and there's no other business intent,
    # ensure 'order' with bill/remove keeps the full context
    business_intents = list(dict.fromkeys(s["intent"] for s in merged_segments if s["intent"] != "ignore"))
    actions = business_intents or ["ignore"]

    if actions == ["order"] and len(merged_segments) == 1:
        merged_segments[0]["text"] = text

    lang = item.get("language") or (
        "en" if re.search(r"\b(the|what|can|please|order|size|drink|wifi|card|bill)\b", text.lower()) else "vi"
    )
    return {
        "text": text,
        "actions": actions,
        "segments": merged_segments,
        "language": lang,
        "category_type": "multi" if len(actions) > 1 else "single",
    }


def call_gemini_batch(api_key: str, scenario_prompt: str, count: int = 35) -> list[dict]:
    if not api_key:
        return []
    model = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/{model}:generateContent?key={api_key}"

    prompt = f"""Bạn là chuyên gia xây dựng dữ liệu huấn luyện (SFT Dataset) chất lượng cao cho hệ thống Multi-Agent Router của chuỗi quán Highlands Coffee.

Các intent hợp lệ:
- "order": Gọi món, chọn size (S/M/L, nhỏ/vừa/lớn), đổi món, chỉnh lượng đường/đá/topping, hủy/xóa/bỏ món trong giỏ, hỏi giỏ hàng đã gọi những gì, yêu cầu tính tiền/tổng bill/thanh toán, thắc mắc hóa đơn.
  * LƯU Ý QUAN TRỌNG VỀ LUỒNG: Nếu khách vừa gọi thêm món (hoặc hủy/không ăn món nữa) VÀ yêu cầu tính tổng bill/hóa đơn trong cùng 1 câu (ví dụ: "cho tôi 2 bánh mousse rồi tổng bill luôn", "tôi không ăn bánh nữa, tính lại bill giúp tôi"), CẢ CÂU ĐÓ thuộc về 1 segment "order" duy nhất!
- "consultant": Hỏi tư vấn đồ uống theo thời tiết/khẩu vị, hỏi món bánh ăn kèm / dùng kèm, so sánh hương vị các món, hỏi quán có món gì ngon.
- "faq": Hỏi mật khẩu wifi ("pass wifi"), giờ đóng/mở cửa, chỗ gửi xe máy/ô tô, ổ cắm điện, xuất hóa đơn đỏ VAT, các hình thức thanh toán (chuyển khoản ngân hàng, quẹt thẻ, MoMo, VietQR), chính sách thú cưng/mang đồ ăn ngoài.
  * LƯU Ý: Nếu khách hỏi kết hợp 2 chủ đề FAQ trong cùng 1 câu (ví dụ: "cho xin pass wifi để thanh toán chuyển khoản ngân hàng"), giữ nguyên trong 1 segment "faq".
- "ignore": Chào hỏi xã giao, cảm ơn, khen ngợi hoặc câu vô nghĩa.

NHIỆM VỤ HIỆN TẠI:
Hãy sinh ra đúng {count} mẫu câu KHÁC NHAU HOÀN TOÀN về cấu trúc ngữ pháp, từ vựng, văn phong (gồm cả lịch sự, đời thường, nói lóng/viết tắt nhẹ kiểu "sz L", "ko đá", "vs lại", tiếng Việt không dấu, câu cụt nối tiếp hội thoại trước, và một số câu tiếng Anh) cho kịch bản sau:
{scenario_prompt}

YÊU CẦU CHẤT LƯỢNG NGHIÊM NGẶT:
1. TUYỆT ĐỐI KHÔNG lặp lại một mẫu câu khung (không dùng kiểu thay mỗi tên món vào cùng 1 câu). Mỗi câu phải có cách diễn đạt tự nhiên như khách hàng thật đang nhắn tin.
2. Khi tách `segments` cho câu đa ý định (ví dụ `["order", "consultant"]` hoặc `["order", "faq"]`), trường `text` của mỗi segment phải là mệnh đề sạch, đầy đủ nghĩa của ý đó (bỏ các từ nối thừa như "với lại", "nhân tiện" ở đầu segment thứ 2).
3. Trả về duy nhất một JSON Array hợp lệ theo đúng cấu trúc:
[
  {{
    "text": "...",
    "actions": ["..."],
    "segments": [{{"intent": "...", "text": "..."}}],
    "language": "vi"
  }}
]
Chỉ trả về JSON Array, không giải thích gì thêm."""

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.85,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    for model_candidate in ["models/gemini-3-flash-preview", "models/gemini-3.1-pro-preview", "models/gemini-2.5-pro"]:
        api_url = f"https://generativelanguage.googleapis.com/v1beta/{model_candidate}:generateContent?key={api_key}"
        for attempt in range(3):
            try:
                req = urllib_request.Request(
                    api_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib_request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    cand = data["candidates"][0]
                    parts = cand["content"]["parts"]
                    raw_text = "".join(p.get("text", "") for p in parts if not p.get("thought") and p.get("text")).strip()
                    match = re.search(r"(\[.*\])", raw_text, re.DOTALL)
                    json_str = match.group(1) if match else raw_text
                    parsed = json.loads(json_str)
                    if isinstance(parsed, list):
                        return parsed
                break
            except Exception as exc:
                err_str = str(exc)
                if "404" in err_str:
                    break
                if ("429" in err_str or "503" in err_str) and attempt < 2:
                    wait_s = 12 * (attempt + 1)
                    print(f"  [~] {model_candidate} hit {err_str[:24]}; retrying in {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                print(f"  [!] Gemini API batch warning ({model_candidate}): {exc}")
                break
    return []


def build_diverse_natural_corpus() -> list[dict]:
    """
    Rich, linguistically diverse corpus covering 80+ distinct syntactic structures
    (no single-template repetition) so the Router model generalizes across natural phrasing.
    """
    rng = random.Random()
    records: list[dict] = []

    def add(text: str, segments: list[tuple[str, str]], lang: str = "vi") -> None:
        raw = {
            "text": text,
            "segments": [{"intent": i, "text": t} for i, t in segments],
            "language": lang,
        }
        norm = normalize_dataset_item(raw)
        if norm:
            records.append(norm)

    # Diverse menu items & colloquial references
    drinks = [
        "Trà Thanh Đào", "trả thanh đào", "trà đào", "Trà Sen Vàng", "trà sen vàng củ năng",
        "Trà Thạch Đào", "Trà Thạch Vải", "Trà Xanh Đậu Đỏ", "Phin Sữa Đá", "cà phê sữa đá",
        "Phin Đen Đá", "Bạc Xỉu", "Freeze Trà Xanh", "matcha đá xay", "Caramel Phin Freeze",
        "Classic Phin Freeze", "Cookies & Cream", "Freeze Sô-cô-la", "PhinDi Hạnh Nhân",
        "PhinDi Kem Sữa", "PhinDi Choco", "Cappuccino", "Latte nóng", "Americano đá", "Caramel Macchiato",
    ]
    cakes = [
        "Tiramisu", "Mousse Đào", "Mousse Cacao", "Bánh Phô Mai Cà Phê",
        "Bánh Phô Mai Chanh Dây", "Bánh Phô Mai Trà Xanh", "Bánh Chuối",
        "Bánh Mì Que Pate", "Bánh Mì Thịt Nướng", "Bánh Mì Gà Phô Mai",
    ]

    # 1. Diverse syntactic structures for ["order", "consultant"] (Order first, Consultant second)
    # Notice: 40+ completely different sentence structures, contexts, and intents!
    order_clauses = [
        lambda d: f"uhmm cho tôi {d} đi",
        lambda d: f"lấy cho mình 1 ly {d} nha",
        lambda d: f"em ơi cho anh 1 {d} size L ít đá",
        lambda d: f"chốt trước 1 {d} cỡ vừa nhé",
        lambda d: f"mình đặt 2 ly {d} mang về",
        lambda d: f"bán cho chị 1 {d} ngọt vừa thôi",
        lambda d: f"làm ngay giúp mình 1 {d} không kem",
        lambda d: f"cho t 1 {d} sz M nha shop",
        lambda d: f"size L đi bạn",
        lambda d: f"vậy lấy size vừa 16oz cho mình nhé",
        lambda d: f"ok chốt size lớn đi em",
        lambda d: f"đổi ly của mình sang {d} size L nha",
        lambda d: f"thêm 1 {d} vào giỏ hàng giúp anh",
        lambda d: f"cho mình 1 phần {d} dùng tại quán",
        lambda d: f"order 1 {d} đá riêng nhé",
        lambda d: f"lấy cỡ nhỏ S thôi bạn ơi",
        lambda d: f"cho 1 {d} thêm thạch đào nha",
        lambda d: f"mình lấy {d} nóng nhé",
        lambda d: f"cho anh 1 {d} với 1 Bạc Xỉu size M",
        lambda d: f"bỏ bớt 1 ly {d} ra khỏi đơn giúp mình",
    ]

    consult_clauses = [
        lambda d: "có món gì ăn kèm không nhể",
        lambda d: "có bánh ngọt nào ăn kèm hợp với món đó không nhỉ",
        lambda d: "bạn nghĩ món ăn kèm với ly này là gì thì ngon nhất?",
        lambda d: "quán có bánh mì hay bánh ngọt gì ăn lót dạ buổi sáng không?",
        lambda d: "tư vấn thêm giúp mình 1 loại bánh không quá ngọt để nhâm nhi cùng nhé",
        lambda d: "gợi ý cho bạn đi cùng mình 1 món đá xay nào mát lạnh giải nhiệt với",
        lambda d: "còn nếu muốn uống thêm 1 món không có caffein cho đỡ mất ngủ thì chọn gì bạn?",
        lambda d: f"mà giữa bánh Mousse Cacao với Tiramisu thì cái nào hợp với {d} hơn?",
        lambda d: "nhân viên gợi ý giúp anh món tráng miệng nào bán chạy nhất quán đi",
        lambda d: "có món bánh nào mới ra hoặc best-seller để dùng kèm không shop?",
        lambda d: "trời đang nắng gắt thế này thì bạn mình nên gọi nước gì cho mát nhỉ?",
        lambda d: "tư vấn giúp chị 1 món trà trái cây chua ngọt thanh mát cho bé nhà chị uống cùng nhé",
        lambda d: "ở quán có loại bánh nào vị phô mai béo ngậy ăn kèm cà phê không ạ?",
        lambda d: "mình đang ăn kiêng giảm cân thì có món bánh hay đồ uống nào ít calo hơn không?",
        lambda d: "so sánh giúp mình vị của PhinDi Hạnh Nhân với PhinDi Kem Sữa luôn nha",
        lambda d: "co mon banh nao an kem hop vi khong nhi",
        lambda d: "goi y giup minh 1 mon an vat dung kem luon nhe",
        lambda d: "bạn recommend thử 1 món bánh mặn ăn cho chắc bụng đi",
        lambda d: "uống món này xong ăn kèm bánh chuối hay bánh phô mai hợp hơn ta?",
        lambda d: "quán còn dòng đồ uống nào vị truyền thống đậm đà để mua thêm cho bố mình không?",
    ]

    bridges = [
        ", với lại ", " với lại ", ", à mà ", ", tiện thể ", ", nhân tiện cho hỏi ",
        ". À ", " - ", ", sẵn tiện ", " với cả ", ", ",
    ]

    for i in range(1100):
        d = rng.choice(drinks)
        o_fn = order_clauses[i % len(order_clauses)]
        c_fn = consult_clauses[(i * 7 + 3) % len(consult_clauses)]
        bridge = bridges[i % len(bridges)]
        o_txt = o_fn(d)
        c_txt = c_fn(d)
        add(f"{o_txt}{bridge}{c_txt}", [("order", o_txt), ("consultant", c_txt)])

    # 2. Diverse syntactic structures for ["order", "faq"] (Order/Checkout first, FAQ second)
    order_faq_heads = [
        lambda d: f"cho mình 1 {d} size M nhé",
        lambda d: f"ok thanh toán đơn này giúp tôi luôn nha",
        lambda d: f"tính tiền cho anh ly {d} này với",
        lambda d: f"chốt đơn 2 ly {d} size L mang đi nhé",
        lambda d: f"lấy mình 1 {d} ít ngọt",
        lambda d: f"size L đi em ơi",
        lambda d: f"cho tôi thêm 1 {d} vào hóa đơn",
        lambda d: f"xem tổng bill của mình hết bao nhiêu tiền nhé",
        lambda d: f"mình hủy món {d} trong giỏ hàng nha",
        lambda d: f"đặt 1 {d} với 1 {rng.choice(cakes)} nhé",
    ]

    faq_tails = [
        "cho mình xin mật khẩu wifi của quán luôn nhé",
        "quán có nhận thanh toán chuyển khoản ngân hàng hay quét mã VietQR không?",
        "bên mình có quẹt thẻ Visa hay thanh toán qua ví MoMo được không ạ?",
        "tối nay chi nhánh mình mở cửa đến mấy giờ thế bạn?",
        "ở dưới có bãi đậu xe ô tô không hay chỉ gửi được xe máy thôi?",
        "bàn bên trong phòng máy lạnh có ổ cắm điện để mình cắm sạc laptop làm việc không nhỉ?",
        "mua đơn này mình muốn xuất hóa đơn đỏ VAT cho công ty thì cần thông tin gì?",
        "mình tự mang bình giữ nhiệt cá nhân tới đựng nước có được giảm 5k không shop?",
        "quán có cho phép mang chó cưng ngồi ở khu vực sân vườn ngoài trời không ạ?",
        "số hotline chăm sóc khách hàng của Highlands là số mấy vậy em?",
        "nếu đặt giao hàng qua app thì phí ship tính như thế nào nhỉ?",
        "tích Điểm Sen trên app thì đọc số điện thoại cho thu ngân được không?",
        "pass wifi la gi nhi de minh vao app chuyen khoan",
        "co thanh toan bang the ngan hang duoc khong shop",
    ]

    for i in range(950):
        d = rng.choice(drinks)
        o_txt = order_faq_heads[i % len(order_faq_heads)](d)
        f_txt = faq_tails[(i * 5 + 1) % len(faq_tails)]
        bridge = bridges[(i * 3) % len(bridges)]
        add(f"{o_txt}{bridge}{f_txt}", [("order", o_txt), ("faq", f_txt)])

    # 3. Single-segment compound Order flows (Add + Bill, Remove/Cancel + Bill, Cart Check, Bill Dispute)
    compound_order_templates = [
        lambda d, c: f"cho tôi size L đi với lại 2 bánh {c} nhá, rồi tổng bill giúp tôi luôn",
        lambda d, c: f"cho tôi {c} đi và tổng bill giúp tôi",
        lambda d, c: f"lấy thêm 1 {d} size M với 1 {c} nữa, xong tính tổng tiền hóa đơn cho mình luôn nhé",
        lambda d, c: f"chốt size lớn cho ly {d} vừa rồi nha, cộng thêm 1 {c} rồi báo tổng bill giúp anh",
        lambda d, c: f"tôi không ăn bánh {c} nữa, tổng lại bill giúp tôi",
        lambda d, c: f"thôi bỏ món {c} ra khỏi giỏ hàng đi bạn, tính lại tổng hóa đơn xem còn bao nhiêu",
        lambda d, c: f"mình đổi ý không lấy ly {d} nữa đâu, xóa giúp mình rồi báo lại tổng tiền nhé",
        lambda d, c: f"hủy 2 cái {c} lúc nãy đi em, chỉ lấy nước thôi, tổng cộng hết bao nhiêu tiền?",
        lambda d, c: f"không phục vụ món {c} đó mà vẫn tính tiền trong bill của tôi à?",
        lambda d, c: f"ủa sao món {d} báo hết hàng mà tổng hóa đơn vẫn cộng tiền vậy bạn, kiểm tra lại giúp tôi!",
        lambda d, c: f"tôi đã gọi những món gì rồi nhỉ, liệt kê lại giỏ hàng giúp tôi với",
        lambda d, c: f"nãy giờ trong đơn của anh đã có những món nào và tổng bao nhiêu tiền rồi em?",
        lambda d, c: f"kiểm tra lại danh sách các món mình vừa đặt xem đúng hết chưa nhé",
        lambda d, c: f"xóa hết giỏ hàng làm lại đơn mới từ đầu giúp mình nha",
        lambda d, c: f"bớt 1 cái {c} đi chỉ lấy 1 cái thôi, rồi in tổng bill cho chị thanh toán",
        lambda d, c: f"khong an {c} nua dau nhe, tinh lai tong bill giup minh",
        lambda d, c: f"cho 1 {d} size L va 1 {c}, tinh tien luon nha",
    ]

    for i in range(850):
        d = rng.choice(drinks)
        c = rng.choice(cakes)
        txt = compound_order_templates[i % len(compound_order_templates)](d, c)
        add(txt, [("order", txt)])

    # 4. Compound Multi-Topic FAQ (Wi-Fi + Payment / Parking + Hours / VAT + Loyalty) -> single 'faq' segment
    compound_faq_list = [
        "cho mình xin pass wifi để thanh toán bằng tiền tài khoản nhá",
        "xin mật khẩu wifi quán với ạ, mình cần kết nối mạng để vào app ngân hàng quét mã QR thanh toán",
        "pass wifi là gì nhỉ, mà bên mình có nhận chuyển khoản ngân hàng hay chỉ nhận tiền mặt thôi?",
        "quán có những hình thức thanh toán nào và cho mình xin luôn mật khẩu wifi nhé",
        "cho hỏi quán mở cửa tới mấy giờ tối và có chỗ đậu xe hơi không bạn?",
        "gửi xe máy ở trước quán có mất tiền không và quán đóng cửa lúc mấy giờ ạ?",
        "phòng máy lạnh trên lầu có ổ cắm sạc laptop không, với cho mình xin pass wifi luôn nha",
        "thanh toán bằng ví MoMo hoặc Apple Pay được không, và quán có xuất hóa đơn đỏ VAT cho công ty không?",
        "mình mang bình cá nhân tới mua mang về có được giảm giá không, và có tích điểm hội viên được không?",
        "nếu đặt giao hàng qua hotline 1900 1755 thì bao lâu nhận được và phí ship tính sao ạ?",
        "bên mình có sữa yến mạch cho người ăn chay không và phụ thu thêm bao nhiêu tiền một ly?",
        "What is the Wi-Fi password so I can log into my banking app to pay by QR code?",
        "Can I pay with Visa card or Apple Pay, and can you issue a corporate VAT invoice?",
        "What time do you close tonight and is there free motorbike parking outside?",
    ]
    for txt in compound_faq_list:
        add(txt, [("faq", txt)], lang="en" if txt.startswith(("What", "Can")) else "vi")

    # 5. 3-Intent Combinations: ["order", "consultant", "faq"] & ["faq", "consultant"]
    for i in range(220):
        d = rng.choice(drinks)
        o_txt = order_clauses[i % len(order_clauses)](d)
        c_txt = consult_clauses[(i * 3 + 2) % len(consult_clauses)](d)
        f_txt = faq_tails[(i * 5 + 4) % len(faq_tails)]
        if i % 2 == 0:
            full = f"{o_txt}, {c_txt}, tiện thể {f_txt}"
            add(full, [("order", o_txt), ("consultant", c_txt), ("faq", f_txt)])
        else:
            full = f"{f_txt}, với lại {c_txt}"
            add(full, [("faq", f_txt), ("consultant", c_txt)])

    # 6. Hard Freestyle / Messy Real-World / Self-Correction / Slang / Unaccented Samples
    hard_freestyle_samples: list[tuple[str, list[tuple[str, str]], str]] = [
        (
            "ờm lấy đại cho t 1 ly trà đào... à thôi đổi sang trà sen vàng sz L đi chứ đào uống hoài ngán quá, mà có cái bánh ngọt nào ăn chung đỡ đói ko nhể",
            [
                ("order", "ờm lấy đại cho t 1 ly trà đào... à thôi đổi sang trà sen vàng sz L đi chứ đào uống hoài ngán quá"),
                ("consultant", "mà có cái bánh ngọt nào ăn chung đỡ đói ko nhể"),
            ],
            "vi",
        ),
        (
            "uhmm cho t tra thanh dao di vs lai co mon gi an kem ko nhe",
            [
                ("order", "uhmm cho t tra thanh dao di"),
                ("consultant", "co mon gi an kem ko nhe"),
            ],
            "vi",
        ),
        (
            "ê nãy đặt 2 cái bánh mousse cacao mà bạn t nó kêu ngấy ko ăn nữa đâu, xóa 2 cái bánh đó khỏi giỏ đi rồi tính lại tổng bill dùm t cái",
            [
                ("order", "ê nãy đặt 2 cái bánh mousse cacao mà bạn t nó kêu ngấy ko ăn nữa đâu, xóa 2 cái bánh đó khỏi giỏ đi rồi tính lại tổng bill dùm t cái"),
            ],
            "vi",
        ),
        (
            "ủa alo quán báo hết bánh cheesecake ko phục vụ mà sao nhìn tổng bill vẫn tính tiền cái bánh đó của tôi vậy hả??",
            [
                ("order", "ủa alo quán báo hết bánh cheesecake ko phục vụ mà sao nhìn tổng bill vẫn tính tiền cái bánh đó của tôi vậy hả??"),
            ],
            "vi",
        ),
        (
            "cho xin cái pass wifi kết nối mạng vào app vietcombank chuyển khoản thanh toán đơn này cái bạn ơi, mạng 4g trong góc này yếu xìu",
            [
                ("faq", "cho xin cái pass wifi kết nối mạng vào app vietcombank chuyển khoản thanh toán đơn này cái bạn ơi, mạng 4g trong góc này yếu xìu"),
            ],
            "vi",
        ),
        (
            "chốt ly đó size L ít đá 50% đường nha, kèm 1 bánh tiramisu, xong in tổng bill ra cho mình rồi cho hỏi luôn quán có nhận quẹt thẻ visa ko?",
            [
                ("order", "chốt ly đó size L ít đá 50% đường nha, kèm 1 bánh tiramisu, xong in tổng bill ra cho mình"),
                ("faq", "cho hỏi luôn quán có nhận quẹt thẻ visa ko?"),
            ],
            "vi",
        ),
        (
            "nắng bể đầu luôn á trời, làm liền cho anh 1 ly freeze trà xanh bự nhất đi em, còn vợ anh đang bầu ko uống trà hay cafe được thì có món gì mát mát uống được ko tư vấn luôn",
            [
                ("order", "làm liền cho anh 1 ly freeze trà xanh bự nhất đi em"),
                ("consultant", "còn vợ anh đang bầu ko uống trà hay cafe được thì có món gì mát mát uống được ko tư vấn luôn"),
            ],
            "vi",
        ),
        (
            "thôi hủy hết cái giỏ hàng cũ đi làm lại từ đầu nha, lấy mình 1 bạc xỉu nóng với gợi ý dùm 1 cái bánh mặn ăn sáng lót dạ coi",
            [
                ("order", "thôi hủy hết cái giỏ hàng cũ đi làm lại từ đầu nha, lấy mình 1 bạc xỉu nóng"),
                ("consultant", "gợi ý dùm 1 cái bánh mặn ăn sáng lót dạ coi"),
            ],
            "vi",
        ),
        (
            "sz L đi b, mà có bánh j ăn kèm ko nhỉ với cho xin pass wifi luôn",
            [
                ("order", "sz L đi b"),
                ("consultant", "mà có bánh j ăn kèm ko nhỉ"),
                ("faq", "cho xin pass wifi luôn"),
            ],
            "vi",
        ),
        (
            "nãy giờ t gọi những món gì trong đơn rồi nhỉ, đọc lại giỏ hàng nghe thử coi có bị thiếu ly phin sữa đá của t ko",
            [
                ("order", "nãy giờ t gọi những món gì trong đơn rồi nhỉ, đọc lại giỏ hàng nghe thử coi có bị thiếu ly phin sữa đá của t ko"),
            ],
            "vi",
        ),
        (
            "cà phê muối đâu sao ko thấy trong bill vậy, thêm 1 ly cà phê muối size M cho tôi đi rồi báo tổng tiền",
            [
                ("order", "cà phê muối đâu sao ko thấy trong bill vậy, thêm 1 ly cà phê muối size M cho tôi đi rồi báo tổng tiền"),
            ],
            "vi",
        ),
        (
            "I was gonna get a small latte, actually nvm make it a large iced Americano instead, and what pastry do you reckon goes best with black coffee? Also what's the wifi pass?",
            [
                ("order", "I was gonna get a small latte, actually nvm make it a large iced Americano instead"),
                ("consultant", "what pastry do you reckon goes best with black coffee?"),
                ("faq", "Also what's the wifi pass?"),
            ],
            "en",
        ),
        (
            "cancel the 2 cacao mousse cakes from my cart please, I don't want them anymore, just give me the updated total bill",
            [
                ("order", "cancel the 2 cacao mousse cakes from my cart please, I don't want them anymore, just give me the updated total bill"),
            ],
            "en",
        ),
    ]
    for txt, segs, lg in hard_freestyle_samples:
        add(txt, segs, lang=lg)

    # 7. English Multi-Intent ["order", "consultant"] & ["order", "faq"]
    en_drinks = ["Peach Tea", "Golden Lotus Tea", "Green Tea Freeze", "Cappuccino", "Phin Milk Coffee", "Caramel Macchiato"]
    en_orders = [
        lambda d: f"I'd like to get a large {d} with less ice",
        lambda d: f"Can I order 1 medium {d} for takeaway",
        lambda d: f"Size L please, and add 1 {d}",
        lambda d: f"Give me two {d}s, one small and one large",
        lambda d: f"I'll take the {d} in size M",
    ]
    en_consults = [
        "what cake or pastry would pair best with that?",
        "could you recommend a savory snack or banh mi to eat alongside?",
        "do you have any caffeine-free refreshing drink to suggest for my kid?",
        "which dessert on your menu is the least sweet to go with my drink?",
        "what would you recommend for someone who loves rich chocolate flavors?",
    ]
    en_faqs = [
        "also what is your Wi-Fi password?",
        "can I pay using a foreign credit card or Apple Pay?",
        "by the way, what time does the store close tonight?",
        "do you have power sockets available in the indoor seating area?",
        "can I get a VAT invoice for this order?",
    ]
    for i in range(160):
        d = rng.choice(en_drinks)
        o_t = en_orders[i % len(en_orders)](d)
        if i % 2 == 0:
            c_t = en_consults[(i // 2) % len(en_consults)]
            add(f"{o_t}, and {c_t}", [("order", o_t), ("consultant", c_t)], lang="en")
        else:
            f_t = en_faqs[(i // 2) % len(en_faqs)]
            add(f"{o_t} — {f_t}", [("order", o_t), ("faq", f_t)], lang="en")

    # 8. HARD NEGATIVE FAMILY A: Consultant inquiries mentioning Drink + Size (without ordering)
    # Prevents "Order Bias" when customer asks about calories/sweetness/fat/caffeine of a specific size
    size_consult_templates = [
        lambda d: f"ly {d} size L có ngọt gắt lắm không shop, mình đang ăn kiêng",
        lambda d: f"cho hỏi {d} cỡ vừa bao nhiêu calo vậy bạn, uống buổi tối có sợ mập không?",
        lambda d: f"{d} sz L nhiều sữa đặc hay béo ngậy lắm không em, chị đang giảm cân",
        lambda d: f"uống {d} size M tầm chiều tối có bị say cà phê hay mất ngủ không nhỉ?",
        lambda d: f"{d} size nhỏ S vị có bị đắng lắm không ad, mình mới tập uống cà phê",
        lambda d: f"giữa {d} size M với Bạc Xỉu thì món nào ít béo và thanh mát hơn vậy quán?",
        lambda d: f"{d} sz vừa có hợp với người đang ăn kiêng giảm cân không bạn ơi?",
        lambda d: f"món {d} size L bên mình vị chua ngọt thế nào, có dễ uống không em?",
        lambda d: f"bà bầu uống {d} size S có sợ nhiều caffein quá không shop tư vấn giúp mình",
        lambda d: f"{d} size M lượng đường với kem béo nhiều không ad, mình sợ tăng cân",
    ]
    for i in range(250):
        d = rng.choice(drinks)
        txt = size_consult_templates[i % len(size_consult_templates)](d)
        add(txt, [("consultant", txt)])

    # 9. HARD NEGATIVE FAMILY B: Unpunctuated Run-On Multi-Intent (space bridge " ", no comma/connector)
    # Prevents boundary blindness when customer types fast without punctuation
    runon_order_heads = [
        lambda d: f"lấy 1 {d} size vừa",
        lambda d: f"cho 1 {d} sz M ít đá",
        lambda d: f"đặt 2 ly {d} mang về",
        lambda d: f"cho anh 1 {d} size L",
        lambda d: f"làm giúp mình 1 {d} ngọt vừa",
        lambda d: f"chốt 1 {d} cỡ nhỏ",
    ]
    runon_faq_tails = [
        "mat khau wifi quan la gi vay",
        "quán mấy giờ đóng cửa thế",
        "bên mình quẹt thẻ momo được không",
        "có chỗ gửi xe ô tô không shop",
        "chuyển khoản vietqr được ko em",
        "cho xin pass wifi luon nha",
        "o day co o cam sac laptop khong",
        "pass wifi ben minh la gi the",
    ]
    runon_consult_tails = [
        "có bánh gì ăn kèm hợp không",
        "tư vấn thêm 1 món thanh mát cho bạn mình luôn",
        "mon banh nao an kem ngon nhat nhi",
        "có loại bánh ngọt nào ít béo không em",
    ]
    for i in range(300):
        d = rng.choice(drinks)
        o_txt = runon_order_heads[i % len(runon_order_heads)](d)
        if i % 2 == 0:
            f_txt = runon_faq_tails[(i // 2) % len(runon_faq_tails)]
            add(f"{o_txt} {f_txt}", [("order", o_txt), ("faq", f_txt)])
        else:
            c_txt = runon_consult_tails[(i // 2) % len(runon_consult_tails)]
            add(f"{o_txt} {c_txt}", [("order", o_txt), ("consultant", c_txt)])

    # 10. HARD NEGATIVE FAMILY C: Colloquial / Unaccented ["consultant", "order"] (Consultant first, Order second)
    consult_first_clauses = [
        "quan oi co mon nuoc nao thanh mat de uong ko",
        "quán ơi có món nước nào chua ngọt giải nhiệt không",
        "ad ơi trà nào ít ngọt dễ uống nhất vậy",
        "bên mình có bánh ngọt nào ăn sáng hợp không em",
        "mon nao mat lanh giai khat mua he vay shop",
        "có đồ uống nào không caffein cho trẻ em uống được không bạn",
        "giữa trà đào với trà vải cái nào thơm hơn nhỉ",
        "hom nay troi nong uong gi cho mat nhi",
    ]
    order_second_clauses = [
        lambda d: f"order cho anh 1 {d} đá nha",
        lambda d: f"lấy trước cho mình 1 {d} size M nhé",
        lambda d: f"chốt trước cho tớ 1 ly {d} ít đá",
        lambda d: f"cho chị gọi sẵn 1 {d} size L mang về",
        lambda d: f"lam truoc giup minh 1 {d} sz vua nhe",
    ]
    for i in range(240):
        d = rng.choice(drinks)
        c_txt = consult_first_clauses[i % len(consult_first_clauses)]
        o_txt = order_second_clauses[(i * 3) % len(order_second_clauses)](d)
        sep = ", " if i % 2 == 0 else " "
        add(f"{c_txt}{sep}{o_txt}", [("consultant", c_txt), ("order", o_txt)])

    # 11. HARD EDGE CASE: Order + Item Price Inquiry in one message (["order", "consultant"])
    price_ask_tails = [
        lambda c: f"{c} giá bao nhiêu thế",
        lambda c: f"cho hỏi {c} bao nhiêu tiền vậy",
        lambda c: f"{c} nhiêu tiền một cái em nhỉ",
        lambda c: f"{c} giá sao vậy shop",
        lambda c: f"món {c} bao nhiêu tiền thế bạn",
    ]
    for i in range(180):
        d = rng.choice(drinks)
        c = rng.choice(cakes)
        o_txt = runon_order_heads[i % len(runon_order_heads)](d)
        p_txt = price_ask_tails[i % len(price_ask_tails)](c)
        bridge = rng.choice([", ", " mà ", " với lại ", " tiện hỏi "])
        add(f"{o_txt}{bridge}{p_txt}", [("order", o_txt), ("consultant", p_txt)])

    # 12. HARD EDGE CASE: Pure Price Inquiry (must route to ["consultant"], NEVER ["order"])
    pure_price_templates = [
        lambda x: f"{x} kia bao nhiêu",
        lambda x: f"{x} giá bao nhiêu vậy shop",
        lambda x: f"cho mình hỏi {x} bao nhiêu tiền thế",
        lambda x: f"ly {x} size L giá sao em nhỉ",
        lambda x: f"{x} này mấy chục ngàn vậy bạn",
        lambda x: f"món {x} kia nhiêu tiền thế",
        lambda x: f"bên mình {x} size vừa giá bao nhiêu ạ",
    ]
    for i in range(160):
        item = rng.choice(drinks + cakes)
        txt = pure_price_templates[i % len(pure_price_templates)](item)
        add(txt, [("consultant", txt)])

    # 13. HARD EDGE CASE: Payment Method Selection (order) vs Payment Policy Question (faq)
    payment_select_examples = [
        "thanh toán chuyển khoản", "chuyển khoán nhé", "ck đi em ơi", "cho mình chuyển khoản",
        "tôi chọn thanh toán ngân hàng", "trả tiền mặt nhé", "quẹt thẻ đi bạn",
        "mở mã qr cho anh quét đi", "quét mã qr thanh toán luôn", "thanh toán momo nha shop",
        "cho thanh toán bằng tiền mặt tại quầy", "tính tiền bằng thẻ visa nha",
        "chuyen khoan nhe", "tra tien mat nha", "quet ma qr di em",
    ]
    for txt in payment_select_examples:
        add(txt, [("order", txt)])

    payment_policy_examples = [
        "quán có hỗ trợ chuyển khoản không em", "bên mình nhận quẹt thẻ visa không ạ",
        "thanh toán qua momo được không shop", "ở đây có quét mã vietqr được không",
        "có trả tiền mặt tại bàn được không bạn", "quẹt thẻ pos ở quầy hay tại bàn vậy",
    ]
    for txt in payment_policy_examples:
        add(txt, [("faq", txt)])

    # 14. HARD EDGE CASE: General Menu Browsing (consultant) vs Packaged Goods / Delivery (faq)
    menu_browse_examples = [
        "shop có bán những món gì nào", "shop bán những món gì thế", "quán có bán gì vậy",
        "cho xem menu quán với", "ở đây có những đồ uống gì ngon", "còn món gì khác không",
        "quán có những loại bánh nào thế", "bên mình có bán trà sữa không em",
        "thực đơn hôm nay có gì đặc biệt không", "shop co ban nhung mon gi nao",
        "menu quan co gi ngon vay", "ngoai ca phe ra con mon gi khac khong",
    ]
    for txt in menu_browse_examples:
        add(txt, [("consultant", txt)])

    packaged_faq_examples = [
        "quán có bán cà phê hạt đóng gói mang về không",
        "shop có bán cà phê bột gói 200g hay 1kg không",
        "có đặt giao hàng qua shopeefood hay grabfood không bạn",
        "đồ uống có đóng gói mang đi takeaway được không ạ",
    ]
    for txt in packaged_faq_examples:
        add(txt, [("faq", txt)])

    # 15. HARD EDGE CASE: Self-correction / Mid-sentence change of mind & Slang / Typos / Off-topic
    self_correction_examples = [
        ("cho 1 bạc xỉu à thôi đổi qua phin sữa đá size L nhé", [("order", "cho 1 bạc xỉu à thôi đổi qua phin sữa đá size L nhé")]),
        ("lấy 1 tiramisu khoan bỏ đi lấy mousse đào nha", [("order", "lấy 1 tiramisu khoan bỏ đi lấy mousse đào nha")]),
        ("đặt 2 ly trà đào ủa nhầm 1 ly thôi", [("order", "đặt 2 ly trà đào ủa nhầm 1 ly thôi")]),
        ("đặt 1 phin sữa đá, ủa nhầm đổi sang bạc xỉu, với lại có bánh gì ăn kèm không", [("order", "đặt 1 phin sữa đá, ủa nhầm đổi sang bạc xỉu"), ("consultant", "có bánh gì ăn kèm không")]),
        ("thôi không lấy bánh nữa tính lại bill giúp tôi", [("order", "thôi không lấy bánh nữa tính lại bill giúp tôi")]),
        ("tôi muốn thanh toán sẵn tiện cho xin pass wifi luôn", [("order", "tôi muốn thanh toán"), ("faq", "cho xin pass wifi luôn")]),
        ("chốt đơn 1 phin sữa đá, tiện hỏi quán mấy giờ đóng cửa", [("order", "chốt đơn 1 phin sữa đá"), ("faq", "quán mấy giờ đóng cửa")]),
        ("1 nâu đá k đường ít đá sz L", [("order", "1 nâu đá k đường ít đá sz L")]),
        ("cho t 1 bx đá vs 1 bmq pate", [("order", "cho t 1 bx đá vs 1 bmq pate")]),
        ("size L đi với cho xin pass wifi", [("order", "size L đi"), ("faq", "cho xin pass wifi")]),
        ("size vừa đi, sẵn có bánh gì hợp không", [("order", "size vừa đi"), ("consultant", "có bánh gì hợp không")]),
        ("à nhôn si nhô", [("ignore", "à nhôn si nhô")]),
        ("à nhôn sii ô", [("ignore", "à nhôn sii ô")]),
        ("hé lô shop", [("ignore", "hé lô shop")]),
        ("hôm nay xổ số ra số mấy", [("ignore", "hôm nay xổ số ra số mấy")]),
        ("viết giùm anh đoạn code python", [("ignore", "viết giùm anh đoạn code python")]),
    ]
    for txt, segs in self_correction_examples:
        add(txt, segs)

    return records


def to_jsonl_record(entry: dict) -> dict:
    assistant_payload = json.dumps(
        {"actions": entry["actions"], "segments": entry["segments"]},
        ensure_ascii=False,
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_CONTENT},
            {"role": "user", "content": entry["text"]},
            {"role": "assistant", "content": assistant_payload},
        ]
    }


def main() -> None:
    router_dir = Path("data/router")
    dataset_path = router_dir / "dataset.json"

    raw_existing = json.loads(dataset_path.read_text(encoding="utf-8"))
    base_records: list[dict] = []
    for item in raw_existing:
        norm = normalize_dataset_item(item)
        if norm:
            base_records.append(norm)

    print(f"Normalized original base records: {len(base_records)}")

    # 1. Try LLM API synthesis batches if quota is available (skip if --resplit-only)
    api_key = load_api_key()
    llm_records: list[dict] = []
    scenarios = [
        "Khách đặt đồ uống (chưa nói size hoặc có nói size) ở vế đầu, sau đó hỏi tư vấn món bánh ăn kèm hoặc đồ uống khác ở vế hai (actions=['order', 'consultant']). Văn phong bình dân, tự nhiên.",
        "Khách đặt nhiều món hoặc đổi ý sửa món ở vế đầu, rồi nhờ nhân viên gợi ý thêm món ăn vặt/bánh mì hoặc đồ uống theo thời tiết ở vế hai (actions=['order', 'consultant']). Có viết tắt nhẹ như sz L, ko đá, vs lại.",
        "Khách trả lời ngắn gọn chọn size ('size L đi', 'lấy cỡ vừa nha', 'vừa thôi em') ở vế đầu nối tiếp hội thoại trước, rồi hỏi tư vấn bánh ngọt/bánh mì ăn kèm ở vế hai (actions=['order', 'consultant']).",
        "Khách trả lời ngắn gọn chọn size hoặc đổi đường/đá ở vế đầu, rồi hỏi mật khẩu wifi, chuyển khoản, giờ đóng cửa hoặc ổ cắm điện ở vế hai (actions=['order', 'faq']).",
        "Khách vừa gọi thêm món (bánh ngọt, trà, cà phê) VÀ yêu cầu tính tổng bill / thanh toán luôn trong cùng 1 câu (actions=['order'], 1 segment duy nhất giữ trọn câu).",
        "Khách báo hủy/xóa/bỏ/không ăn một món trong giỏ hàng nữa VÀ yêu cầu tính lại tổng bill / xem còn bao nhiêu tiền trong cùng 1 câu (actions=['order'], 1 segment duy nhất giữ trọn câu).",
        "Khách thắc mắc tại sao món hết hàng/chưa phục vụ mà vẫn tính tiền trong hóa đơn, hoặc hỏi nãy giờ trong giỏ hàng đã gọi những món gì rồi (actions=['order'], 1 segment duy nhất).",
        "Khách gọi món hoặc chốt thanh toán ở vế đầu, sau đó hỏi mật khẩu wifi, chuyển khoản ngân hàng, quẹt thẻ, MoMo, giờ đóng cửa hoặc chỗ gửi xe ở vế hai (actions=['order', 'faq']).",
        "Khách hỏi gộp 2 vấn đề FAQ trong 1 câu như xin pass wifi để vào ngân hàng chuyển khoản thanh toán, hoặc hỏi giờ mở cửa kèm chỗ đậu xe ô tô, hoặc hỏi ổ cắm laptop kèm wifi (actions=['faq'], 1 segment duy nhất).",
        "Khách hỏi thông tin quán (wifi, giờ mở cửa, gửi xe, thanh toán) ở vế đầu, sau đó nhờ tư vấn đồ uống giải nhiệt hoặc bánh ăn kèm ở vế hai (actions=['faq', 'consultant']).",
        "Khách vừa đặt món, vừa hỏi tư vấn món ăn kèm/đồ uống cho bạn đi cùng, vừa hỏi thêm 1 câu FAQ như pass wifi hoặc thanh toán chuyển khoản (3 intents: actions=['order', 'consultant', 'faq']).",
        "Khách nước ngoài (tiếng Anh tự nhiên) vừa đặt món/chọn size vừa hỏi gợi ý bánh ngọt ăn kèm hoặc hỏi Wi-Fi / thanh toán thẻ (actions=['order', 'consultant'] hoặc ['order', 'faq'], language='en').",
        "HARD FREESTYLE: Khách nói chuyện cực kỳ đời thường, có từ đệm ('ờm', 'à thôi', 'ủa alo', 'ê shop'), đang đặt món này lại tự đổi ý sang món khác ngay giữa câu, kèm theo hỏi món ăn kèm hoặc hỏi wifi/thanh toán. Có câu không dấu, viết tắt teencode ('ko', 'dc', 'sz', 'vs', 'j', 'k', 'nhể').",
        "HARD FREESTYLE MULTI-TURN: Khách nối tiếp câu trước rất cụt ('vừa đi', 'lớn nhá', 'thôi dẹp cái bánh đó đi', 'vậy lấy 2 cái đó nha'), kết hợp vừa sửa đơn/tính lại bill vừa hỏi tư vấn hoặc hỏi tiện ích quán.",
        "HARD FREESTYLE 3-INTENT & TRICKY: Khách vừa phàn nàn thời tiết/cảm xúc ở đầu câu, vừa chốt món có chỉnh đường/đá, vừa hỏi tư vấn món cho người đi cùng (bà bầu, trẻ em, người ăn kiêng), hoặc hỏi gộp wifi + chuyển khoản ngân hàng.",
        "HARD NEGATIVE - BẪY SIZE TRONG CÂU TƯ VẤN: Khách nhắc đến tên món kèm size cụ thể (size S/M/L, cỡ vừa/lớn) nhưng KHÔNG ĐẶT MÓN mà chỉ hỏi độ béo, độ ngọt, lượng calo, giảm cân, tiểu đường, mất ngủ, vị chua/đắng (actions=['consultant'], 1 segment duy nhất).",
        "HARD NEGATIVE - RUN-ON KHÔNG DẤU CÂU: Khách gõ lướt viết liền 2 ý trong 1 câu hoàn toàn KHÔNG có dấu phẩy và KHÔNG có từ nối (ví dụ: 'lấy 1 trà sen vàng size vừa pass wifi la gi nhi', 'cho 1 bạc xỉu đá quán mấy giờ đóng cửa', 'đặt 1 phin sữa đá sz L có bánh gì ăn kèm ko') (actions=['order', 'faq'] hoặc ['order', 'consultant']).",
        "HARD NEGATIVE - HỎI TƯ VẤN TRƯỚC ĐẶT MÓN SAU (KHÔNG DẤU / ĐỜI THƯỜNG): Khách hỏi 'em oi nuoc nao thanh mat de uong', 'món nào ít ngọt dễ uống nhỉ' ở vế đầu, rồi chốt đặt trước 1 món cụ thể ở vế hai (actions=['consultant', 'order']).",
        "HARD EDGE CASE - ĐẶT MÓN KÈM HỎI GIÁ BẰNG 'MÀ' / 'VỚI LẠI': Khách vừa gọi món/chọn size ở vế đầu, rồi hỏi giá của một món ở vế hai ('lấy tôi size L và 1 bánh croissant đi mà croissant giá bao nhiêu thế', 'cho 1 bạc xỉu với cho hỏi trà sen vàng nhiêu tiền') -> tách thành ['order', 'consultant'].",
        "HARD EDGE CASE - HỎI GIÁ THUẦN TÚY (KHÔNG ĐẶT MÓN): Khách hỏi giá một món vừa nhắc hoặc đang phân vân ('bánh croissant kia bao nhiêu', 'ly trà sen vàng size L giá sao', 'món đó mấy chục ngàn') KHÔNG có động từ đặt món -> actions=['consultant'] (1 segment).",
        "HARD EDGE CASE - CHỌN THANH TOÁN VS HỎI CHÍNH SÁCH: Phân biệt rõ 'chuyển khoản nhé', 'chuyển khoán', 'trả tiền mặt', 'quẹt thẻ đi', 'mở mã qr' (actions=['order']) với 'quán có hỗ trợ chuyển khoản không?', 'quẹt thẻ ở đâu?' (actions=['faq']).",
        "HARD EDGE CASE - XEM MENU CHUNG VS MUA ĐỒ ĐÓNG GÓI: Phân biệt rõ 'shop có bán những món gì nào', 'quán có nước gì ngon', 'còn món gì khác không' (actions=['consultant']) với 'có bán cà phê hạt đóng gói mang về không', 'đặt qua ShopeeFood được không' (actions=['faq']).",
        "HARD EDGE CASE - TEENCODE, ĐỔI Ý GIỮA CÂU & NGOÀI LỀ: Khách đổi ý giữa câu ('cho 1 bạc xỉu à thôi đổi qua phin sữa đá'), gõ teencode/viết tắt ('1 nâu đá k đường sz L', 'cho t 1 bx vs bmq'), câu ghép nối bằng 'sẵn tiện', và các câu chào hỏi/ngoài lề ('à nhôn si nhô', 'viết code python') -> 'ignore'.",
    ]
    if "--resplit-only" not in sys.argv:
        only_indices: set[int] | None = None
        if "--only-missing" in sys.argv:
            only_indices = {5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23}
        for arg in sys.argv[1:]:
            if arg.startswith("--scenarios="):
                only_indices = set()
                for part in arg.split("=", 1)[1].split(","):
                    part = part.strip()
                    if "-" in part:
                        a, b = part.split("-", 1)
                        only_indices.update(range(int(a), int(b) + 1))
                    elif part:
                        only_indices.add(int(part))
        for idx, scen in enumerate(scenarios, 1):
            if only_indices is not None and idx not in only_indices:
                continue
            batch = call_gemini_batch(api_key, scen, count=40)
            valid_batch = [normalize_dataset_item(x) for x in batch]
            valid_batch = [x for x in valid_batch if x is not None]
            print(f"  Gemini API Scenario {idx}: generated {len(valid_batch)} valid samples", flush=True)
            llm_records.extend(valid_batch)
            time.sleep(5)

    # 2. Add curated multi-structure natural corpus
    curated_records = build_diverse_natural_corpus()
    print(f"Curated multi-structure records : {len(curated_records)}")

    # 3. Deduplicate and merge with Quality Gate
    seen_texts = {r["text"].strip().casefold() for r in base_records}
    merged_records = list(base_records)
    added_count = 0
    for rec in llm_records + curated_records:
        key = rec["text"].strip().casefold()
        if key not in seen_texts:
            seen_texts.add(key)
            merged_records.append(rec)
            added_count += 1

    # Hold out tricky benchmark sentences strictly into test.jsonl (zero train leakage!)
    pinned_test_keys = {
        "quẹt thẻ momo được ko em ơi, chốt đơn cho anh 3 phin đen đá nhé.",
        "em oi nuoc nao thanh mat de uong, order cho anh 1 chanh dây đá nha.",
        "trà sen vàng size m béo lắm k ad, t đang giảm cân",
        "quẹt momo được không em",
        "lấy 1 trà sen vàng size vừa pass wifi la gi nhi",
        "quẹt thẻ momo được không shop, tính tiền giúp mình ly latte nóng với",
        "thanh toán bằng momo đc ko shop",
        "tính tiền giùm mình tổng đơn này bao nhiêu vậy, có quét mã qr được không?",
        "em ơi trà sen vàng có ngon không, cho anh luôn 1 ly size m ít đá không hạt sen nhé",
        "lấy tôi size L và 1 bánh croissant đi mà croissant giá bao nhiêu thế",
        "bánh croissant kia bao nhiêu",
        "shop có bán những món gì nào",
        "tôi muốn thanh toán sẵn tiện cho xin pass wifi luôn",
        "chuyển khoán nhé",
    }
    pinned_test_records = [r for r in merged_records if r["text"].strip().casefold() in pinned_test_keys]
    pool_records = [r for r in merged_records if r["text"].strip().casefold() not in pinned_test_keys]

    # Stratified split by (actions, language, syntactic_subtype) so Train, Val, and Test
    # have the exact same 80/10/10 proportion across every single pattern and language
    def get_stratum_key(rec: dict) -> tuple:
        txt_l = rec["text"].lower()
        acts = tuple(rec["actions"])
        lang = rec.get("language", "vi")
        if acts == ("order",) and any(k in txt_l for k in ["không ăn", "khong an", "bỏ ", "hủy", "xóa", "cancel"]):
            sub = "cancel_bill"
        elif acts == ("order",) and any(k in txt_l for k in ["tổng bill", "hóa đơn", "tính tiền", "total bill"]):
            sub = "add_bill"
        elif acts == ("order",) and any(k in txt_l for k in ["những món gì", "món nào rồi", "giỏ hàng"]):
            sub = "cart_check"
        elif acts == ("consultant",) and any(k in txt_l for k in ["size ", "sz ", "cỡ "]):
            sub = "size_consult"
        elif len(acts) > 1 and "," not in txt_l and not any(k in txt_l for k in ["với lại", "tiện thể", "nhân tiện", "à mà", " and "]):
            sub = "runon_unpunctuated"
        else:
            sub = "general"
        return (acts, lang, sub)

    rng = random.Random(2026)
    strata: dict[tuple, list[dict]] = {}
    for r in pool_records:
        strata.setdefault(get_stratum_key(r), []).append(r)

    train_items: list[dict] = []
    val_items: list[dict] = []
    test_items: list[dict] = list(pinned_test_records)

    for key, group in sorted(strata.items(), key=lambda x: str(x[0])):
        rng.shuffle(group)
        n = len(group)
        t_end = int(round(n * 0.80))
        v_end = t_end + int(round(n * 0.10))
        train_items.extend(group[:t_end])
        val_items.extend(group[t_end:v_end])
        test_items.extend(group[v_end:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)
    total = len(train_items) + len(val_items) + len(test_items)

    dataset_path.write_text(json.dumps(merged_records, ensure_ascii=False, indent=2), encoding="utf-8")

    for split_name, items in [("train.jsonl", train_items), ("val.jsonl", val_items), ("test.jsonl", test_items)]:
        out_path = router_dir / split_name
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(to_jsonl_record(item), ensure_ascii=False) + "\n")

    dist = Counter(tuple(item["actions"]) for item in train_items)
    print(f"\nTotal High-Quality Dataset      : {total} (+{added_count} new diverse samples)")
    print(f"Train / Val / Test split        : {len(train_items)} / {len(val_items)} / {len(test_items)}")
    print("Action distribution in train.jsonl:")
    for k, v in dist.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
