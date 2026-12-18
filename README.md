# Bakı hava keyfiyyəti proqnozu

## Hourly Data Collection

Layihənin əsas qovluğunda mövcud virtual environment ilə bu əmri işə salın.

```bash
env/bin/python -m src.fetch_data
```

Skript 23 iyun 2022 – 14 dekabr 2026 aralığını Bakı vaxtı ilə saxlayır.
Tarixlər hər iki gün daxil olmaqla `src/fetch_data.py` faylındakı `START` və
`END` ilə seçilir. Koordinatlar 40.386992° N, 49.842946° E-dir.

| `data/raw/` faylı | Mənbə və göstəricilər |
| --- | --- |
| `weather.csv` | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) – temperatur (°C), nisbi rütubət (%), küləyin sürəti (km/saat) və istiqaməti (°), yağıntı (mm) |
| `air_quality.csv` | [Open-Meteo / CAMS](https://open-meteo.com/en/docs/air-quality-api) – atmosfer modelinin PM2.5 və PM10 hesablamaları (µg/m³) |
| `openaq_pm25.csv` | [OpenAQ / AirNow](https://explore.openaq.org/locations/353013) – Bakı stansiyasının PM2.5 ölçmələri (`value`, µg/m³) |

Hər üç cədvəldə vaxt sütunu `time` adlanır. Stansiyanın ölçmə aparmadığı
saatlar cədvəldə olmaya bilər. Target stansiyanın ölçdüyü PM2.5-dir.
Model hesablamaları ilə boş ölçmələri əvəz etmirik.

[OpenAQ arxivindən](https://docs.openaq.org/aws/about) yüklənən gündəlik
fayllar `data/raw/openaq/` qovluğunda saxlanır. Əmri yenidən işə salanda
skript bu fayllardan təkrar istifadə edir və üç CSV-ni yeniləyir.

## FastAPI

Server startup zamanı `data/processed/baku_hourly.csv` və `models/candidates.pkl`
fayllarını oxuyur. CSV-ni yaratmaq üçün `notebooks/01_eda.ipynb` lazımdır.
Model faylı yoxdursa, əvvəl `env/bin/python -m src.features`, sonra
`env/bin/python -m src.train` əmrlərini icra edin.

```bash
env/bin/python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

[Swagger UI](http://127.0.0.1:8000/docs) vasitəsilə endpoint-lərə sorğu göndərmək olur.

| GET | Response |
| --- | --- |
| `/health` | Model, son ölçmə vaxtı və son forecast time |
| `/latest` | OpenAQ arxivindəki son PM2.5 ölçməsi |
| `/predict` | Forecast time-dan düz 24 saat sonrakı PM2.5 prediction |
| `/explain` | Eyni prediction, base value və hər feature üçün SHAP contribution |

`/predict` və `/explain` üçün optional `at` parametri forecast time seçir.
Məsələn, [5 noyabr 2026 saat 22:00](http://127.0.0.1:8000/explain?at=2026-11-05T22:00:00)
üçün target time 6 noyabr saat 22:00-dır. Saat qurşağı göstərilməsə, Bakı vaxtı
qəbul edilir. Həmin saata tam input yoxdursa, API 404 qaytarır.

`at` verilməsə, bütün feature-lərin mövcud olduğu son saat seçilir. Bu saat
son ölçmədən geri qala bilər. Bütün nəticələr arxivə aiddir. Fayllar yenilənəndə
serveri yenidən başladın. SHAP contribution-ların cəmi ilə base value birlikdə
raw prediction verir. Mənfi prediction sıfıra düzəldilir.

## Local Agent · Tool Calling

`POST /chat` sualı qəbul edir və Bakı stansiyasının arxivindən cavab hazırlayır.
Backend uyğun tool-u birbaşa çağırır. Rəqəmlər stansiya ölçməsindən,
XGBoost və TreeSHAP nəticələrindən gəlir.

| Tool | Nümunə |
| --- | --- |
| `latest` | Son PM2.5 ölçməsi nədir? |
| `history` | Son 7 günün statistikasını göstər |
| `predict` | 24 saatlıq proqnozu göstər |
| `explain` | Proqnozu izah et |

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Proqnozu izah et","at":"2026-11-05T22:00:00"}'
```

Tarixi ayrıca `at` ilə göndərin. `predict` və `explain` üçün bu, forecast time,
`latest` və `history` üçün ölçmə vaxtıdır. `at` verilməsə, arxivdəki son uyğun
saat seçilir. “Sabah” da arxiv vaxtına görə hesablanır. Live data yoxdur.

Response daxilində `answer` Azərbaycan dilində cavabı, `tool` seçilmiş funksiyanı,
`data` isə nəticələri göstərir. `mode` tool seçiminin necə aparıldığını bildirir.

- `rules` — model seçilmədikdə açar sözlər istifadə olunur.
- `ollama` — lokal model [Tool Calling](https://docs.ollama.com/capabilities/tool-calling)
  ilə funksiyanı seçir. Cavabı backend formalaşdırır.
- `rules_fallback` — Ollama sorğusu alınmadıqda açar sözlər istifadə olunur.

Lokal Ollama üçün `127.0.0.1:11434` ünvanında server işləməlidir.
`ollama list` nəticəsindən Tool Calling dəstəkləyən modelin dəqiq adını
layihənin `.env` faylında `OLLAMA_MODEL` dəyişəninə yazın və FastAPI-ni
yenidən başladın. Hər sorğu müstəqildir.
