# Bakı hava keyfiyyəti · PM2.5 proqnozu

Bakıda bir stansiyanın ölçmələrinə və hava proqnozuna əsasən **24 saat sonra həmin stansiyada PM2.5 səviyyəsi nə qədər olacaq?** Bu layihə həmin sualı XGBoost ilə araşdırır. Streamlit dashboard-da keçmiş bir saatı seçib modelin verdiyi cavabı sonradan qeydə alınmış ölçmə ilə müqayisə etmək olur.

[Dashboard](#dashboard) · [Backtest](#backtest) · [Quraşdırma](#quraşdırma) · [Məlumat mənbələri](#məlumat-mənbələri) · [FastAPI](#fastapi)

![Bakı dashboard-u. Solda stansiyanın ölçmələri və 24 saat sonranın proqnozu, sağda Bakı AI Agent](docs/images/dashboard.png)

## Dashboard

Üç böyük rəqəm iki fərqli saata aiddir. Şəkildə **15 dekabr 2026, saat 22:00** seçilib. Bütün saatlar Bakı vaxtı ilə göstərilir. PM2.5 havadakı xırda hissəciklərin konsentrasiyasıdır və µg/m³ ilə ölçülür.

| Göstərici | Bakı vaxtı | PM2.5 (µg/m³) |
| --- | --- | ---: |
| Stansiya · seçilən saatın ölçməsi | 15 dekabr, 22:00 | 57,1 |
| Prediction · modelin 24 saat sonrası üçün hesabladığı dəyər | 16 dekabr, 22:00 | 51,6 |
| Actual · həmin saatda stansiyanın qeydə aldığı dəyər | 16 dekabr, 22:00 | 91,0 |

Bu nümunədə model azalma gözləyib, stansiyada isə kəskin artım qeydə alınıb. Yuvarlaqlaşdırmadan əvvəlki prediction ilə hesablanan **Absolute error 39,42 µg/m³** olub. Hədəf saatının ölçməsi çatışmayanda müqayisə də boş qalır.

### Tarix və saat seçimi

- **Son ölçmə** stansiyanın ən yeni ölçməsini açır. Arxiv bir neçə gün gecikə bilər. Səhifənin yenilənmə vaxtı ilə son ölçmənin vaxtını ayrı yoxlayın.
- **Tarix seç** əsas saatı dəyişir. Prediction və sağdakı **Bakı AI Agent** həmin saata bağlanır. Agent ölçməni, proqnozu, onun izahını və son yeddi günün statistikasını göstərə bilir.
- **1 gün, 3 gün, 7 gün** qrafikdə geriyə nə qədər baxıldığını seçir. Narıncı romb hər seçimdə yalnız 24 saat sonrakı bir nöqtəni göstərir.
- **CSV-ni endir** seçilmiş aralığın tarixçəsini fayla yazır.

### Havada nə dəyişdi?

Qrafikdə firuzəyi dairəyə basın və ya altındakı siyahıdan saat seçin. Dairə böyüyür və kart həmin saatı üç saat əvvəllə müqayisə edir. Bu seçim yalnız karta təsir edir. Əsas proqnoz və chat əvvəlki saatda qalır.

<img src="docs/images/conditions.png" width="620" alt="Saat 19:00-dan 22:00-a qədər PM2.5, külək, rütubət, temperatur və mineral tozun dəyişməsi">

Saat 19:00-dan 22:00-a qədər PM2.5 **52,8-dən 57,1-ə** qalxıb. Eyni vaxtda küləyin sürəti 1,5-dən 5,8 km/saata yüksəlib, istiqaməti şərqdən cənuba dəyişib. Deməli, bu üç saatda külək güclənsə də, PM2.5 təxminən 8% artıb.

Mineral toz və PM10 göstəricilərini regional CAMS modeli hesablayır. Onlar əlavə kontekst verir və prediction üçün istifadə olunmur. Tozla PM2.5-in eyni vaxtda artması çirklənmənin nə qədərinin tozdan, nəqliyyatdan və ya sənayedən gəldiyini müəyyən etməyə kifayət etmir.

### Model necə hesabladı?

<img src="docs/images/shap.png" width="720" alt="XGBoost və GFS proqnozuna ən çox təsir edən altı feature üçün SHAP qrafiki">

**SHAP** hər bir feature-in modelin başlanğıc dəyərini (*base value*) nə qədər dəyişdirdiyini göstərir. Müsbət dəyər proqnozu artırır, mənfi dəyər azaldır. Şəkildə başlanğıc dəyər 18,14, bütün feature-lərin ümumi təsiri təxminən +33,43 µg/m³ olub. İlk altı göstəricidən kənardakı təsirləri görmək üçün **Bütün feature-ləri göstər** seçimini açın.

| Feature | Mənası |
| --- | --- |
| `pm25_observed` | Seçilmiş saatda stansiyanın ölçdüyü PM2.5 |
| `pm25_lag_1h` və `pm25_lag_24h` | Seçilmiş saatdan 1 və 24 saat əvvəlki ölçmələr |
| `pm25_mean_24h` | Əvvəlki 24 saatın orta PM2.5 dəyəri (rolling mean) |
| `north_fc` | Hədəf saatı üçün proqnozlaşdırılan küləyin hansı tərəfdən gəldiyini göstərən komponent. +1 şimal, −1 cənub deməkdir |
| `hour` və `season` | Günün saatı və ilin fəsli |

Şəkildə `north_fc` modelin nəticəsini ən çox artıran feature-dir. SHAP modelin hesablamasını izah edir. Bu göstəricidən çirklənmənin fiziki səbəbini müəyyən etmək olmur.

## Backtest

**23 oktyabr – 17 dekabr 2026** tarixlərində 1 344 saatdan 1 176-sı üçün həm stansiya ölçməsi, həm də bütün modellərin prediction-ları mövcud olub. Modellər eyni saatlarda müqayisə edilib. Hər üç xəta göstəricisi µg/m³ ilə verilir və kiçik dəyər daha yaxşı nəticə deməkdir.

| Model | Nəyi yoxlayır? | MAE | RMSE | Peak MAE |
| --- | --- | ---: | ---: | ---: |
| Persistence | Dünənin eyni saatındakı ölçməni təkrarlayan baseline | 9,98 | 15,50 | 46,96 |
| Original | İlkin XGBoost | 7,89 | 11,67 | 47,99 |
| Retrained | Eyni feature-lər, daha yeni train datası | 7,75 | 11,69 | 48,06 |
| **Weather** | **XGBoost + 24 saat əvvəlki GFS hava proqnozu** | **5,90** | **9,51** | **39,24** |

**MAE** orta mütləq xətadır. **RMSE** böyük səhvlərə daha çox çəki verir. Weather modelində MAE ilkin modelə görə təxminən **25% azalıb**.

**Peak MAE** yalnız Actual ≥ 56 µg/m³ olan saatlardakı orta mütləq xətadır. Bu hədd ilkin train datasının 95-ci persentilidir. Weather modeli 24 pik saatın hamısında həddən aşağı proqnoz verib. Buna görə ümumi nəticə yaxşılaşsa da, kəskin artımlar hələ də çətinlik yaradır.

Saatlıq nəticələr `data/processed/retrain/predictions.csv` faylındadır. `target_time` üzrə `actual` ilə `Weather` sütunlarını müqayisə edin. `Original` ilkin modelin prediction-ıdır. Ümumi nəticələr eyni qovluqdakı `metrics.csv` faylında saxlanır.

## Quraşdırma

Aşağıdakı əmrlər macOS və Linux üçündür. macOS-da XGBoost üçün OpenMP kitabxanasını `brew install libomp` ilə quraşdırmaq olar.

```bash
git clone https://github.com/fardiab/baku-air-quality.git
cd baku-air-quality
python3 -m venv env
source env/bin/activate
python -m pip install -r requirements.txt
```

### İlk işə salma

Data və model faylları lokal yaradılır. Layihənin əsas qovluğunda internet bağlantısı ilə bu əmrləri ardıcıllıqla icra edin.

```bash
python -m src.fetch_data
python -m jupyter nbconvert --to html --execute notebooks/01_eda.ipynb --output-dir=data/processed --ExecutePreprocessor.timeout=180
python -m src.features
python -m src.train
python -m src.refresh
python -m streamlit run app/dashboard.py --server.address 127.0.0.1
```

[Lokal dashboard-u açın](http://127.0.0.1:8501). Streamlit model və CSV fayllarını birbaşa oxuyur. Sonrakı açılışlarda virtual environment-i aktivləşdirib son əmri işlətmək kifayətdir.

| Mərhələ | Nə edir? |
| --- | --- |
| [Data collection](src/fetch_data.py) | Stansiya və hava məlumatlarını `data/raw/` qovluğuna yükləyir |
| [EDA](notebooks/01_eda.ipynb) | Saatları uyğunlaşdırır, boşluqları yoxlayır, `baku_hourly.csv` yaradır |
| [Feature engineering](src/features.py) | Keçmiş ölçmələrdən lag və rolling mean hesablayır, 24 saat sonrakı ölçməni target kimi seçir |
| [Train](src/train.py) | İlkin modelləri və Weather modelini train edir, GFS arxivini lazım olduqda yükləyir |
| [Refresh](src/refresh.py) | Yeni ölçmələri, hava məlumatlarını və son proqnozu modeli yenidən train etmədən saxlayır |
| [Backtest](src/retrain.py) | `python -m src.retrain` ilə yenilənmiş arxiv üzərində müqayisə cədvəllərini yenidən yaradır |

İlkin arxiv 14 dekabrda bitir. Yuxarıdakı səkkiz həftənin hamısını müqayisəyə daxil etmək üçün `src.refresh` ilə 17 dekabrın sonunadək məlumat gəldikdən sonra `python -m src.retrain` işlədin.

## Məlumat mənbələri

`src.fetch_data` 23 iyun 2022 – 14 dekabr 2026 aralığını Bakı vaxtı ilə saxlayır.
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

[Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) arxivindən hədəf saatı üçün 24 saat əvvəl verilmiş GFS proqnozu götürülür. Beləliklə, modelə gələcəkdə faktiki qeydə alınmış hava ötürülmür. [CAMS məlumatlarını](src/air_context.py) ayrıca yeniləmək üçün `python -m src.air_context` işlədin.

Dashboard, FastAPI, agent və saatlıq proses eyni model seçimini tətbiq edir.
22 oktyabr 2026 saat 00:00-dan etibarən bütün GFS feature-ləri olan forecast
time üçün Weather əsas modeldir. Daha erkən saatlarda və ya GFS çatışmayanda
ilkin XGBoost istifadə olunur. SHAP seçilən modelə əsaslanır.

## Hourly refresh · macOS

OpenAQ API və Ollama konfiqurasiyası istəyə bağlıdır. Bu seçimlər üçün [.env.example](.env.example) faylındakı dəyişənləri lokal `.env` faylına əlavə edin.

İlk arxiv və model hazır olduqda layihənin əsas qovluğunda istifadə olunur.

| Əmr | Funksiya |
| --- | --- |
| `env/bin/python -m src.refresh` | Bir dəfə yeni ölçmələri və hava məlumatlarını götürür, prediction saxlayır |
| `env/bin/python -m src.schedule` | LaunchAgent-i aktivləşdirir. Login zamanı və hər saatın 10-cu dəqiqəsində işləyir |
| `env/bin/python -m src.schedule --remove` | Avtomatik yeniləməni dayandırır |

Mac açıq və istifadəçi hesabına giriş aktiv olmalıdır. OpenAQ arxivi bir neçə gün
gecikə bilər. `.env` faylında `OPENAQ_API_KEY` təyin edilərsə, əlavə olaraq
[OpenAQ hourly API](https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get)
üzərindən son 7 gün sorğulanır. Hava məlumatları Open-Meteo Forecast API-dən gəlir.
Model yenidən train edilmir. Son tam saat və ondan əvvəlki 24 saatın ölçmələri
istifadə olunur. 2 saat gecikmə olduqda xəbərdarlıq, 24 saat sonra isə müddətin
bitdiyi göstərilir.

`data/processed/` daxilində `hourly_updates.csv` yeni ölçmələri,
`latest_forecast.json` son prediction və SHAP nəticələrini,
`refresh.log` isə LaunchAgent çıxışını saxlayır. Dashboard hər 5 dəqiqədə
yenilənməni yoxlayır. FastAPI hər request zamanı son versiyanı oxuyur.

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
son ölçmədən geri qala bilər. SHAP contribution-ların cəmi ilə base value birlikdə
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

## License

Layihənin kodu və sənədləri [MIT License](LICENSE) ilə yayımlanır. Xarici mənbələrdən alınan məlumatlara müvafiq təminatçıların istifadə şərtləri tətbiq olunur.
