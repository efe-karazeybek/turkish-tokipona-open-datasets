import os
import json
import time
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class DatasetEntry(BaseModel):
    turkish_sentence: str
    toki_pona_sentence: str
    toki_pona_literal_tr: str
    category: str
    grammar_verified: bool

class BatchOutput(BaseModel):
    items: list[DatasetEntry]

os.makedirs("datasets", exist_ok=True)
file_path = "datasets/tr_tokipona_corpus.jsonl"

existing_tr = set()
if os.path.exists(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                existing_tr.add(json.loads(line)["turkish_sentence"].strip().lower())
            except Exception:
                pass

prompt = """
Türkçe ve Toki Pona açık kaynak yapay zeka eğitim veri seti için 20 adet tamamen özgün,
birbirinden farklı günlük konuşma, felsefe, doğa, bilim, tarih ve teknoloji cümlesi üret.
Kurallar:
1. Türkçe cümleler doğal, imla kurallarına %100 uygun ve akıcı olsun.
2. Toki Pona çevirileri klasik 'pu' kelimeleri ve doğru 'li / e / la / pi' gramer yapısıyla kurulsun.
3. Kelime kelime Türkçe karşılığını (literal) da ekle.
4. Her cümleyi gramer açısından kendi içinde denetle ve sadece hatasızsa grammar_verified=true yap.
"""

# Biri yoğun olursa (503) otomatik diğerine geçen yedekli model zinciri
models_to_try = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]

response = None
for attempt in range(4):
    model_name = models_to_try[attempt % len(models_to_try)]
    try:
        print(f"Deneme {attempt + 1} - Model: {model_name}")
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": BatchOutput,
                "temperature": 0.95,
            },
        )
        break
    except Exception as e:
        print(f"Geçici yoğunluk veya hata ({model_name}): {e}")
        time.sleep(10)

if response is None:
    raise RuntimeError("Tüm denemeler sunucu yoğunluğuna takıldı, bir sonraki cron döngüsünde tekrar çalışacak.")

data = json.loads(response.text)
added_count = 0

with open(file_path, "a", encoding="utf-8") as f:
    for item in data["items"]:
        tr_clean = item["turkish_sentence"].strip()
        if item["grammar_verified"] and tr_clean.lower() not in existing_tr:
            item["timestamp"] = datetime.now(timezone.utc).isoformat()
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            existing_tr.add(tr_clean.lower())
            added_count += 1

print(f"Başarıyla {added_count} yeni benzersiz satır eklendi. Toplam veri: {len(existing_tr)}")
