import os
import json
import time
from collections import Counter
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class TrEnTokEntry(BaseModel):
    tr: str              # Doğal Türkçe cümle
    en: str              # Doğal İngilizce karşılığı
    tok: str             # Saf Toki Pona (klasik pu kelimeleri)
    tok_literal_tr: str  # Toki Pona kelime kelime Türkçe karşılığı
    category: str
    grammar_verified: bool

class BatchOutput(BaseModel):
    items: list[TrEnTokEntry]

os.makedirs("datasets", exist_ok=True)
now_utc = datetime.now(timezone.utc)
month_tag = now_utc.strftime("%Y_%m")
file_path = f"datasets/tr_en_tok_corpus_{month_tag}.jsonl"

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
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

total_added = 0

for batch_idx, theme in enumerate(themes, start=1):
    gen_prompt = f"""
    Açık kaynak Türkçe - İngilizce - Toki Pona paralel yapay zeka eğitim veri seti için
    40 adet tamamen özgün, birbirinden farklı ve doğal cümle üret.
    Odak Teması: {theme}.

    KESİN TOKİ PONA GRAMER VE SÖZLÜK KURALLARI:
    1. Sadece klasik 120-137 'pu' kelimesini kullan (nimi sin veya uydurma birleşik kelimeler kullanma).
    2. Doğru tamlamalar kur: çorba = telo moku, tuz = namako / namako walo, kahve = telo pimeja / telo wawa, telefon/ekran = ilo sitelen, istasyon = tomo tawa.
    3. 'mi' ve 'sina' tek başına özne olduğunda ASLA 'li' ekleme (örneğin 'mi moku', 'sina pona'). Üçüncü tekil/çoğul öznelerde mutlaka 'li' kullan ('ona li pona', 'jan ni li toki').
    4. Geçişli fiillerden önce mutlaka 'e' edatını kullan ('mi moku e telo moku').
    5. Bağlam için 'la', tamlama gruplaması için 'pi' edatını doğru kullan.
    6. Tırnak işareti (\" veya ') KULLANMA; aktarma cümlelerini 'toki e ni: ...' yapısıyla kur.
    7. Türkçe (tr) ve İngilizce (en) cümleler tam anlamdaş ve doğal olsun; 'tok_literal_tr' ise Toki Pona cümlenin birebir kelime analizini versin.
    """

    response = None
    for attempt in range(4):
        model_name = models_to_try[(attempt + batch_idx) % len(models_to_try)]
        try:
            print(f"Paket {batch_idx}/2 - Üretim Denemesi {attempt + 1} ({model_name})")
            response = client.models.generate_content(
                model=model_name,
                contents=gen_prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": BatchOutput,
                    "temperature": 0.9,
                },
            )
            break
        except Exception as e:
            print(f"Geçici yoğunluk ({model_name}): {e}")
            time.sleep(8)

    if response is None:
        continue

    # 2. AŞAMA: UZMAN DENETÇİ (CRITIC) İLE TOKİ PONA GRAMER KONTROLÜ VE DÜZELTME
    critic_prompt = f"""
    Aşağıdaki JSON veri setini sıkı bir Toki Pona dilbilimcisi gözüyle denetle:
    - 'mi li' veya 'sina li' hatası varsa düzelt.
    - Tırnak işareti varsa kaldır.
    - Anlamı Türkçe/İngilizce cümleden sapmış veya yanlış tamlama kurulmuş Toki Pona cümlelerini en doğal 'pu' yapısıyla yeniden yaz ve 'tok_literal_tr' alanını güncelle.
    - Düzeltilemeyecek kadar bozuk bir satır varsa 'grammar_verified': false yap, kusursuz olanları true bırak.

    Denetlenecek Veri:
    {response.text}
    """

    verified_response = None
    for attempt in range(3):
        model_name = models_to_try[attempt % len(models_to_try)]
        try:
            print(f"Paket {batch_idx}/2 - Gramer Denetimi ({model_name})")
            verified_response = client.models.generate_content(
                model=model_name,
                contents=critic_prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": BatchOutput,
                    "temperature": 0.2,
                },
            )
            break
        except Exception as e:
            print(f"Denetim yoğunluğu ({model_name}): {e}")
            time.sleep(6)

    final_text = verified_response.text if verified_response else response.text

    try:
        data = json.loads(final_text)
    except Exception as e:
        print(f"JSON ayrıştırma hatası (Paket {batch_idx}): {e}")
        continue

    with open(file_path, "a", encoding="utf-8") as f:
        for item in data.get("items", []):
            tr_clean = item["tr"].strip()
            tok_clean = item["tok"].strip().replace('"', '').replace("'", "")
            item["tok"] = tok_clean
            if item.get("grammar_verified") and tr_clean and tok_clean and tr_clean.lower() not in existing_tr:
                item["timestamp"] = datetime.now(timezone.utc).isoformat()
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                existing_tr.add(tr_clean.lower())
                category_counts[item.get("category", "Genel")] += 1
                total_added += 1

    time.sleep(4)

stats_lines = [
    "# Türkçe - İngilizce - Toki Pona Otonom Veri Fabrikası",
    "",
    f"- **Son Güncelleme (UTC):** `{now_utc.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- **Toplam Benzersiz Paralel Set (TR / EN / TOK):** `{len(existing_tr):,}`",
    f"- **Toplam Cümle Kaydı (3 Dil):** `{len(existing_tr) * 3:,}`",
    f"- **Son Döngüde Eklenen Set:** `+{total_added}`",
    "",
    "## Kategori Dağılımı",
    "| Kategori | Cümle Seti |",
    "| :--- | :---: |",
]
for cat, count in category_counts.most_common():
    stats_lines.append(f"| {cat} | {count:,} |")

with open("STATS.md", "w", encoding="utf-8") as sf:
    sf.write("\n".join(stats_lines) + "\n")

print(f"Tamamlandı: +{total_added} yeni TR-EN-TOK seti eklendi. Genel Toplam: {len(existing_tr)}")
