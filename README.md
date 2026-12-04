# 🌍 Turkish – English – Toki Pona & Sitelen Pona Open Parallel Corpus

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0%201.0-lightgrey.svg)](http://creativecommons.org/publicdomain/zero/1.0/)
[![Automated Factory](https://img.shields.io/badge/Pipeline-24%2F7%20Autonomous-brightgreen.svg)](#)

An open-source, continuously growing **multilingual parallel corpus** and **LLM instruction-tuning dataset** aligned across **Turkish (`tr`)**, **English (`en`)**, **Toki Pona (`tok`)**, and **Unicode UCSUR Sitelen Pona (`sitelen_pona`)** with word-by-word Turkish morphological glosses (`tok_literal_tr`).

Maintained by **[Efe Karazeybek](https://github.com/efe-karazeybek)** under the **CC0-1.0 Public Domain** license for unrestricted use in NLP research, machine translation, low-resource language modeling, and constructed language tools.

---

## 📊 Live Dataset Metrics
All real-time counts and category breakdowns are tracked automatically in **[STATS.md](./STATS.md)**.

---

## 🗂️ Dataset Structure

1. **`datasets/tr_en_tok_corpus_YYYY_MM.jsonl`** — Parallel 4-way aligned sentences:
   ```json
   {
     "tr": "Sabah kahvesini içerken yeni fikirler düşünmek bana huzur veriyor.",
     "en": "Thinking of new ideas while drinking morning coffee brings me peace.",
     "tok": "tenpo suno open la mi moku e telo pimeja wawa li pilin e sona sin. ni li pona tawa mi.",
     "sitelen_pona": "󱥫󱥤󱥇󱤡󱤴󱤶󱤉󱥪󱥏󱥵󱤧󱥎󱤉󱥡󱥝.󱥁󱤧󱥔󱥩󱤴.",
     "tok_literal_tr": "Sabah vaktinde ben güçlü siyah sıvı içiyorum ve yeni bilgi düşünüyorum. Bu bana iyi geliyor.",
     "category": "günlük konuşma",
     "timestamp": "2026-12-04T06:40:00+00:00"
   }
