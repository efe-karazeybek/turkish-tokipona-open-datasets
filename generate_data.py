import os
import re
import json
import time
from collections import Counter
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Klasik pu + yaygın Sitelen Pona UCSUR glif haritası
SITELEN_PONA_MAP = {
    "a": "\U000F1900", "akesi": "\U000F1901", "ala": "\U000F1902", "alasa": "\U000F1903",
    "ale": "\U000F1904", "ali": "\U000F1904", "anpa": "\U000F1905", "ante": "\U000F1906",
    "anu": "\U000F1907", "awen": "\U000F1908", "e": "\U000F1909", "en": "\U000F190A",
    "esun": "\U000F190B", "ijo": "\U000F190C", "ike": "\U000F190D", "ilo": "\U000F190E",
    "insa": "\U000F190F", "jaki": "\U000F1910", "jan": "\U000F1911", "jelo": "\U000F1912",
    "jo": "\U000F1913", "kala": "\U000F1914", "kalama": "\U000F1915", "kama": "\U000F1916",
    "kasi": "\U000F1917", "ken": "\U000F1918", "kepeken": "\U000F1919", "kili": "\U000F191A",
    "kiwen": "\U000F191B", "ko": "\U000F191C", "kon": "\U000F191D", "kule": "\U000F191E",
    "kulupu": "\U000F191F", "kute": "\U000F1920", "la": "\U000F1921", "lape": "\U000F1922",
    "laso": "\U000F1923", "lawa": "\U000F1924", "len": "\U000F1925", "lete": "\U000F1926",
    "li": "\U000F1927", "lili": "\U000F1928", "linja": "\U000F1929", "lipu": "\U000F192A",
    "loje": "\U000F192B", "lon": "\U000F192C", "luka": "\U000F192D", "lukin": "\U000F192E",
    "lupa": "\U000F192F", "ma": "\U000F1930", "mama": "\U000F1931", "mani": "\U000F1932",
    "meli": "\U000F1933", "mi": "\U000F1934", "mije": "\U000F1935", "moku": "\U000F1936",
    "moli": "\U000F1937", "monsi": "\U000F1938", "mu": "\U000F1939", "mun": "\U000F193A",
    "musi": "\U000F193B", "mute": "\U000F193C", "nanpa": "\U000F193D", "nasa": "\U000F193E",
    "nasin": "\U000F193F", "nena": "\U000F1940", "ni": "\U000F1941", "nimi": "\U000F1942",
    "noka": "\U000F1943", "o": "\U000F1944", "olin": "\U000F1945", "ona": "\U000F1946",
    "open": "\U000F1947", "pakala": "\U000F1948", "pali": "\U000F1949", "palisa": "\U000F194A",
    "pan": "\U000F194B", "pana": "\U000F194C", "pi": "\U000F194D", "pilin": "\U000F194E",
    "pimeja": "\U000F194F", "pini": "\U000F1950", "pipi": "\U000F1951", "poka": "\U000F1952",
    "poki": "\U000F1953", "pona": "\U000F1954", "pu": "\U000F1955", "sama": "\U000F1956",
    "seli": "\U000F1957", "selo": "\U000F1958", "seme": "\U000F1959", "sewi": "\U000F195A",
    "sijelo": "\U000F195B", "sike": "\U000F195C", "sin": "\U000F195D", "sina": "\U000F195E",
    "sinpin": "\U000F195F", "sitelen": "\U000F1960", "sona": "\U000F1961", "soweli": "\U000F1962",
    "suli": "\U000F1963", "suno": "\U000F1964", "supa": "\U000F1965", "suwi": "\U000F1966",
    "tan": "\U000F1967", "taso": "\U000F1968", "tawa": "\U000F1969", "telo": "\U000F196A",
    "tenpo": "\U000F196B", "toki": "\U000F196C", "tomo": "\U000F196D", "tu": "\U000F196E",
    "unpa": "\U000F196F", "uta": "\U000F1970", "utala": "\U000F1971", "walo": "\U000F1972",
    "wan": "\U000F1973", "waso": "\U000F1974", "wawa": "\U000F1975", "weka": "\U000F1976",
    "wile": "\U000F1977", "namako": "\U000F1978", "kin": "\U000F1979", "oko": "\U000F197A",
    "kipisi": "\U000F197B", "leko": "\U000F197C", "monsuta": "\U000F197D", "tonsi": "\U000F197E",
    "jasima": "\U000F197F", "kijetesantakalu": "\U000F1980", "soko": "\U000F1981",
    "meso": "\U000F1982", "epiku": "\U000F1983", "kokosila": "\U000F1984", "lanpan": "\U000F1985",
    "n": "\U000F1986", "misikeke": "\U000F1987", "ku": "\U000F1988"
}

def to_sitelen_pona(sentence: str) -> str:
    tokens = re.findall(r"[A-Za-z]+|[.,!?:;]", sentence)
    out = []
    for tok in tokens:
        low = tok.lower()
        if low in SITELEN_PONA_MAP:
            out.append(SITELEN_PONA_MAP[low])
        elif tok[0].isupper() and tok.isalpha():
            # Özel isimler için cartouche [ ... ]
            out.append(f"[{tok}]")
        else:
            out.append(tok)
    return "".join(out)

class TrEnTokEntry(BaseModel):
    tr: str
    en: str
    tok: str
    tok_literal_tr: str
    category: str
    grammar_verified: bool

class BatchOutput(BaseModel):
    items: list[TrEnTokEntry]

os.makedirs("datasets", exist_ok=True)
now_utc = datetime.now(timezone.utc)
month_tag = now_utc.strftime("%Y_%m")
corpus_path = f"datasets/tr_en_tok_corpus_{month_tag}.jsonl"
instruct_path = f"datasets/llm_instruct_tuning_{month_tag}.jsonl"

existing_tr = set()
category_counts = Counter()

for fname in os.listdir("datasets"):
    if fname.startswith("tr_en_tok_corpus_") and fname.endswith(".jsonl"):
        fpath = os.path.join("datasets", fname)
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    base_tr = obj.get("tr", "")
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
    1. Sadece klasik 120-137 'pu' kelimesini kullan (uydurma kelimeler kullanma).
    2. Doğru tamlamalar kur: çorba = telo moku, tuz = namako / namako walo, kahve = telo pimeja / telo wawa, ekran/telefon = ilo sitelen.
    3. 'mi' ve 'sina' tek başına özne olduğunda ASLA 'li' ekleme ('mi moku', 'sina pona'). 3. şahıs öznelerde mutlaka 'li' kullan ('ona li pona').
    4. Geçişli fiillerden önce mutlaka 'e' edatını kullan ('mi moku e telo moku').
    5. Bağlam için 'la', tamlama gruplaması için 'pi' edatını doğru kullan.
    6. Tırnak işareti (\" veya ') KULLANMA; aktarma cümlelerini 'toki e ni: ...' yapısıyla kur.
    7. Türkçe (tr) ve İngilizce (en) cümleler tam anlamdaş ve doğal olsun; 'tok_literal_tr' ise Toki Pona cümlenin birebir kelime analizini versin.
    """

    response = None
    for attempt in range(4):
        model_name = models_to_try[(attempt + batch_idx) % len(models_to_try)]
        try:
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
        except Exception:
            time.sleep(8)

    if response is None:
        continue

    critic_prompt = f"""
    Aşağıdaki JSON veri setini sıkı bir Toki Pona dilbilimcisi gözüyle denetle:
    - 'mi li' veya 'sina li' hatası varsa düzelt.
    - Tırnak işareti varsa kaldır.
    - Anlamı Türkçe/İngilizce cümleden sapmış Toki Pona cümlelerini en doğal 'pu' yapısıyla yeniden yaz ve 'tok_literal_tr' alanını güncelle.
    - Bozuk satır varsa 'grammar_verified': false yap, kusursuz olanları true bırak.

    Denetlenecek Veri:
    {response.text}
    """

    verified_response = None
    for attempt in range(3):
        model_name = models_to_try[attempt % len(models_to_try)]
        try:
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
        except Exception:
            time.sleep(6)

    final_text = verified_response.text if verified_response else response.text

    try:
        data = json.loads(final_text)
    except Exception:
        continue

    with open(corpus_path, "a", encoding="utf-8") as cf, open(instruct_path, "a", encoding="utf-8") as inf:
        for item in data.get("items", []):
            tr_clean = item["tr"].strip()
            tok_clean = item["tok"].strip().replace('"', '').replace("'", "")
            en_clean = item["en"].strip()
            lit_clean = item["tok_literal_tr"].strip()

            if item.get("grammar_verified") and tr_clean and tok_clean and tr_clean.lower() not in existing_tr:
                sp_glyphs = to_sitelen_pona(tok_clean)
                record = {
                    "tr": tr_clean,
                    "en": en_clean,
                    "tok": tok_clean,
                    "sitelen_pona": sp_glyphs,
                    "tok_literal_tr": lit_clean,
                    "category": item.get("category", "Genel"),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
                cf.write(json.dumps(record, ensure_ascii=False) + "\n")

                # LLM Fine-Tuning (Instruction) Çiftleri
                instruct_pairs = [
                    {
                        "instruction": "Aşağıdaki Türkçe cümleyi klasik 'pu' kelimeleri kullanarak Toki Pona diline çevir.",
                        "input": tr_clean,
                        "output": tok_clean
                    },
                    {
                        "instruction": "Aşağıdaki Toki Pona cümleyi Türkçeye çevir ve kelime kelime gramer analizini yap.",
                        "input": tok_clean,
                        "output": f"Türkçe: {tr_clean}\nKelime Analizi: {lit_clean}\nSitelen Pona: {sp_glyphs}"
                    },
                    {
                        "instruction": "Translate the following English sentence into Toki Pona using classic pu vocabulary.",
                        "input": en_clean,
                        "output": tok_clean
                    }
                ]
                for pair in instruct_pairs:
                    inf.write(json.dumps(pair, ensure_ascii=False) + "\n")

                existing_tr.add(tr_clean.lower())
                category_counts[item.get("category", "Genel")] += 1
                total_added += 1

    time.sleep(4)

stats_lines = [
    "# Türkçe - İngilizce - Toki Pona & Sitelen Pona Açık Veri Fabrikası",
    "",
    f"- **Son Güncelleme (UTC):** `{now_utc.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- **Toplam Benzersiz Paralel Set (TR / EN / TOK / Sitelen Pona):** `{len(existing_tr):,}`",
    f"- **Toplam LLM Fine-Tuning Eğitim Çifti:** `{len(existing_tr) * 3:,}`",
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

print(f"Tamamlandı: +{total_added} paralel set ve +{total_added * 3} LLM eğitim çifti eklendi.")
