import os
import json
import time
from collections import Counter
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class Global27Entry(BaseModel):
    tr: str              # Türkçe
    tok: str             # Toki Pona
    tok_literal_tr: str  # Toki Pona kelime kelime Türkçe karşılığı
    en: str              # 1. İngilizce
    zh: str              # 2. Mandarin Çincesi
    hi: str              # 3. Hintçe
    es: str              # 4. İspanyolca
    ar: str              # 5. Standart Arapça
    fr: str              # 6. Fransızca
    bn: str              # 7. Bengalce
    pt: str              # 8. Portekizce
    ur: str              # 9. Urduca
    id: str              # 10. Endonezce
    de: str              # 11. Standart Almanca
    ja: str              # 12. Japonca
    pcm: str             # 13. Nijerya Pidgin
    arz: str             # 14. Mısır Arapçası
    mr: str              # 15. Marathi
    te: str              # 16. Telugu
    ha: str              # 17. Hausa
    ta: str              # 18. Tamilce
    pnb: str             # 19. Batı Pencapçası (Shahmukhi)
    sw: str              # 20. Swahili
    tl: str              # 21. Tagalog
    ko: str              # 22. Korece
    fa: str              # 23. Farsça
    jv: str              # 24. Cava Dili
    it: str              # 25. İtalyanca
    category: str
    grammar_verified: bool

class BatchOutput(BaseModel):
    items: list[Global27Entry]

os.makedirs("datasets", exist_ok=True)
now_utc = datetime.now(timezone.utc)
month_tag = now_utc.strftime("%Y_%m")
file_path = f"datasets/top25_tr_tok_corpus_{month_tag}.jsonl"

existing_tr = set()
category_counts = Counter()

for fname in os.listdir("datasets"):
    if fname.endswith(".jsonl"):
        fpath = os.path.join("datasets", fname)
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    base_tr = obj.get("tr") or obj.get("turkish_sentence", "")
                    if base_tr:
                        existing_tr.add(base_tr.strip().lower())
                    category_counts[obj.get("category", "Genel")] += 1
                except Exception:
                    pass

themes = [
    "günlük konuşma, mutfak, seyahat, duygular, sosyal ilişkiler ve mizah",
    "bilim, felsefe, doğa olayları, tarih, teknoloji ve soyut kavramlar"
]

models_to_try = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]

total_added = 0

for batch_idx, theme in enumerate(themes, start=1):
    prompt = f"""
    Açık kaynak çok dilli yapay zeka eğitim veri seti için 6 adet tamamen özgün,
    birbirinden farklı ve doğal cümle üret; her birini aşağıdaki 27 dile paralel olarak çevir.
    Odak Teması: {theme}.
    Diller:
    - tr: Türkçe
    - tok: Toki Pona (klasik 'pu' kelimeleri ve doğru 'li / e / la / pi' grameri ile)
    - tok_literal_tr: Toki Pona cümlenin kelime kelime Türkçe karşılığı
    - en: İngilizce
    - zh: Çince (Basitleştirilmiş Mandarin)
    - hi: Hintçe
    - es: İspanyolca
    - ar: Standart Arapça (Modern Standart Arapça)
    - fr: Fransızca
    - bn: Bengalce
    - pt: Portekizce
    - ur: Urduca
    - id: Endonezce
    - de: Almanca
    - ja: Japonca
    - pcm: Nijerya Pidgin İngilizcesi
    - arz: Mısır Arapçası
    - mr: Marathi
    - te: Telugu
    - ha: Hausa
    - ta: Tamilce
    - pnb: Batı Pencapçası
    - sw: Swahili
    - tl: Tagalog
    - ko: Korece
    - fa: Farsça
    - jv: Cava Dili
    - it: İtalyanca
    Kurallar:
    1. Tüm dillerde anlam bütünlüğü ve doğallık %100 korunsun; mekanik kelime çevirisi yapma.
    2. Her cümleyi tüm dillerde kendi içinde denetle ve sadece hatasızsa grammar_verified=true yap.
    """

    response = None
    for attempt in range(4):
        model_name = models_to_try[(attempt + batch_idx) % len(models_to_try)]
        try:
            print(f"Paket {batch_idx}/2 - Deneme {attempt + 1} ({model_name})")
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
            print(f"Geçici yoğunluk ({model_name}): {e}")
            time.sleep(8)

    if response is None:
        print(f"Paket {batch_idx} sunucu yoğunluğu nedeniyle atlandı.")
        continue

    try:
        data = json.loads(response.text)
    except Exception as e:
        print(f"JSON ayrıştırma hatası (Paket {batch_idx}): {e}")
        continue

    with open(file_path, "a", encoding="utf-8") as f:
        for item in data.get("items", []):
            tr_clean = item["tr"].strip()
            tok_clean = item["tok"].strip()
            if item.get("grammar_verified") and tr_clean and tok_clean and tr_clean.lower() not in existing_tr:
                item["timestamp"] = datetime.now(timezone.utc).isoformat()
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                existing_tr.add(tr_clean.lower())
                category_counts[item.get("category", "Genel")] += 1
                total_added += 1

    time.sleep(4)

stats_lines = [
    "# En Çok Konuşulan 25 Dil + Türkçe & Toki Pona - Canlı İstatistikler",
    "",
    f"- **Son Güncelleme (UTC):** `{now_utc.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- **Toplam Benzersiz Çok Dilli Cümle Seti:** `{len(existing_tr):,}`",
    f"- **Toplam Paralel Dil Cümlesi (27 Dil):** `{len(existing_tr) * 27:,}`",
    f"- **Son Döngüde Eklenen Set:** `+{total_added}`",
    "",
    "## Kapsanan 27 Dil",
    "`tr` (Türkçe), `tok` (Toki Pona), `en` (İngilizce), `zh` (Çince), `hi` (Hintçe), `es` (İspanyolca), `ar` (Standart Arapça), `fr` (Fransızca), `bn` (Bengalce), `pt` (Portekizce), `ur` (Urduca), `id` (Endonezce), `de` (Almanca), `ja` (Japonca), `pcm` (Nijerya Pidgin), `arz` (Mısır Arapçası), `mr` (Marathi), `te` (Telugu), `ha` (Hausa), `ta` (Tamilce), `pnb` (Batı Pencapçası), `sw` (Swahili), `tl` (Tagalog), `ko` (Korece), `fa` (Farsça), `jv` (Cava Dili), `it` (İtalyanca)",
    "",
    "## Kategori Dağılımı",
    "| Kategori | Cümle Seti |",
    "| :--- | :---: |",
]
for cat, count in category_counts.most_common():
    stats_lines.append(f"| {cat} | {count:,} |")

with open("STATS.md", "w", encoding="utf-8") as sf:
    sf.write("\n".join(stats_lines) + "\n")

print(f"Tamamlandı: +{total_added} yeni 27 dilli set eklendi. Genel Toplam: {len(existing_tr)}")
