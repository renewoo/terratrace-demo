# TerraTrace — демо

TerraTrace помогает решить, какие километры нефтепровода проверять в первую очередь и почему.
Трасса режется на сегменты по 1 км, для каждого считается индекс риска `P × C / 100`
(P — вероятность отказа, C — тяжесть последствий для природы). Машинного обучения нет:
это прозрачная взвешенная модель, каждый вклад виден.

## Как устроен репозиторий

| Что | Файлы |
|---|---|
| Сайт (Streamlit) | `app.py`, `scoring.py` (модель риска), `report.py` (PDF) |
| Готовые слои, которые читает сайт | `analyzed_segments.geojson`, `flow_paths.geojson` (Коми), `regions/perm/`, `regions/usinsk/`, `passport_demo.csv` |
| Скрипты, которые эти слои собирают | `0_…7_*.py`, `run_region.py`, `prepare_*.py`, `import_ndwi_tiff.py`, `fix_ids.py` |

Сайт **ничего не пересчитывает**: он только читает готовые GeoJSON. Слои собираются заранее
на своём компьютере скриптами ниже, а результат кладётся в репозиторий.

## Запуск сайта

```
pip install -r requirements.txt
python -m streamlit run app.py
```

Российский хостинг (Timeweb Cloud и др.), где сайт открывается из России: см. [deploy/README.md](deploy/README.md).

## Пересборка слоёв

```
pip install -r requirements-build.txt
```

Все скрипты запускаются **из корня репозитория** и дописывают колонки в `analyzed_segments.geojson`.
Перед изменением каждый скрипт сам делает резервную копию (`*_backup_*.geojson`).

### Порядок для Коми (основная территория, файлы в корне)

| Шаг | Скрипт | Что добавляет | Что нужно |
|---|---|---|---|
| 1 | `1_geo_analysis.py` | режет трубы на сегменты по 1 км, расстояние до рек и болот | `pipelines.geojson`, `rivers.geojson`, `wetlands.geojson` в корне |
| 2 | `2b_sentinel_cdse.py` | NDWI/NDVI со спутника Sentinel-2 | бесплатный аккаунт Copernicus (см. ниже) |
| 2″ | `2c_sentinel_aws.py` | то же без аккаунта: открытый архив Sentinel-2 на Amazon | интернет до *.amazonaws.com, `pip install mgrs` |
| 2′ | `import_ndwi_tiff.py komi файл.tiff` | то же, если скрипт 2 не достучался до сервера | снимок, скачанный вручную из Copernicus Browser |
| 3 | `3_threats.py` | расстояние до дорог и просек, пересечения | интернет (OpenStreetMap) |
| 4 | `prepare_lithology.py` | вырезает кусок карты пород для наших районов | база GLiM в `geology/` |
| 5 | `4_geology.py` | грунт, мерзлота, оползни, карст, породы | файлы в `geology/` (см. ниже); грунт качается сам |
| 6 | `6_hydrology.py` | путь разлива до реки, уклон, `flow_paths.geojson` | интернет (рельеф качается сам) |
| 7 | `7_substance.py` | что течёт по трубе: нефть, газ, не указано | `pipelines.geojson` |
| 8 | `fix_ids.py` | уникальные номера сегментов у Перми и Усинска, сводка по слоям | — |
| 9 | `5_demo_passport.py` | **вымышленный** паспорт трубы `passport_demo.csv` | — |

### Новая территория (Пермь, Усинск и др.)

1. `python 0_download_osm.py perm` — скачивает трубы, реки, болота и дороги в `regions/perm/`
   (`python 0_download_osm.py perm scan` — только посмотреть, есть ли там трубы).
2. `python run_region.py perm` — по очереди запускает для территории шаги 1, 2b, 3, 4 и 6
   (работает внутри папки `regions/perm/`, геология берётся из общей папки `geology/`).
   Если шаг остановился, после исправления можно продолжить с него: `python run_region.py perm 4`.
3. Из корня: `python 7_substance.py`, `python fix_ids.py`, `python 5_demo_passport.py`.

### Целый субъект: вся Республика Коми, весь Пермский край

Overpass не любит большие территории, поэтому для целого субъекта трубы, реки, болота и дороги берутся из
[Overture Maps](https://docs.overturemaps.org/) — это та же OpenStreetMap с теми же тегами, выложенная архивом на Amazon S3
(без ключей и ограничений). Новые участки **дописываются в конец** файлов Коми и Перми: старые сегменты,
их номера (SEG-…, PERM-…) и значения не меняются. Газовые трубы не добавляются (у газа нет нефтяного разлива).

1. `python 0b_download_overture.py komi` (или `perm`) — граница субъекта, новые трубы (участки, которые уже есть
   в демо, вырезаются), реки, болота, дороги в папку `build/komi_full/`.
2. `python build_full_region.py komi` — шаги 1, 2c, 3, 4, 6 в этой папке и добавление новых участков
   (номера продолжаются: SEG-2925…, PERM-1817…), строки демо-паспорта для них дописываются в `passport_demo.csv`.
   Сток разлива для большой территории считается блоками 1×1° (`6_hydrology.py` делает это сам).
   Снимки Sentinel-2 берёт `2c_sentinel_aws.py` из открытого архива на Amazon (аккаунт Copernicus не нужен).
3. `python fill_geology.py` — дозаполнить грунт (SoilGrids) и мерзлоту у новых участков, если на шаге 2 их
   не удалось получить (нужен интернет до files.isric.org и файл мерзлоты в `geology/`).

`fix_ids.py` и `7_substance.py` после этого запускать не нужно: номера и вещество уже проставлены
(а `fix_ids.py` перезаписывает файлы целиком в одну строку).

### Проверка на реальных авариях (Альберта, Канада)

`prepare_alberta.py` готовит трубы и реальные разливы из открытых данных регулятора AER.
Нужны архивы `Pipelines_SHP.zip` и `FIS_EDD_SHP.zip` от AER в папке `truth/`.

## Большие исходные файлы (в репозиторий не кладутся)

| Файл / папка | Что это | Где взять |
|---|---|---|
| `pipelines.geojson`, `rivers.geojson`, `wetlands.geojson`, `roads.geojson` | трассы, реки, болота, дороги (Коми) | OpenStreetMap; для Коми скачаны вручную через Overpass. Для новых территорий их качает `0_download_osm.py` |
| `dem_tiles/`, `dem_cache.npz` | рельеф Copernicus DEM 30 м | качается сам скриптом `6_hydrology.py` с открытого [Copernicus DEM на AWS](https://copernicus-dem-30m.s3.amazonaws.com/), ключи не нужны |
| `geology/UiO_PEX_PERPROB_*.tif` | вероятность мерзлоты (Obu et al. 2018) | [ESA Permafrost CCI / AWI](https://apgc.awi.de/dataset/pex/resource/18fe2e48-fe60-4b0b-9469-7cb361542f61) |
| `geology/landslide.tif` | глобальная карта оползневой опасности NASA (Stanley & Kirschbaum 2017) | [NASA GPM Landslides](https://gpm.nasa.gov/landslides/projects.html) |
| `geology/WHYMAP_WOKAM/` | мировая карта карста WOKAM | [BGR WHYMAP](https://www.bgr.bund.de/whymap/EN/Maps_Data/Wokam/wokam_node_en.html) |
| `geology/LiMW_GIS 2015.gdb/` | мировая карта пород GLiM (Hartmann & Moosdorf 2012) | [PANGAEA](https://doi.pangaea.de/10.1594/PANGAEA.788537) или [Uni Hamburg](https://www.geo.uni-hamburg.de/geologie/forschung/aquatische-geochemie/glim.html) |
| `geology/lithology_north.gpkg` | кусок GLiM для наших районов | создаёт `prepare_lithology.py` |
| грунт | ISRIC SoilGrids 250 м | `4_geology.py` читает его прямо из интернета |
| `B03.tiff`, `B04.tiff`, `B08.tiff` | каналы Sentinel-2 | [Copernicus Browser](https://browser.dataspace.copernicus.eu/), вручную |

## Ключи и пароли

В коде ключей нет. Скрипты `2b_sentinel_cdse.py` и (отключённая часть) `3_threats.py` берут
ключ Copernicus Data Space из переменных окружения `CDSE_ID` и `CDSE_SECRET`, а если их нет,
спрашивают при запуске. Ключ создаётся бесплатно в личном кабинете Copernicus Data Space (OAuth client).

`4_geology.py` создаёт в папке файл `cacert.pem` (копия стандартных сертификатов, нужна на Windows
с русскими буквами в имени пользователя). В репозиторий он не попадает.

## Известные ограничения скриптов

- В `3_threats.py` часть про рельеф после `raise SystemExit(0)` не выполняется: уклон теперь
  считает `6_hydrology.py`. Код оставлен для истории.
- Окно дат снимка Sentinel-2 задано в `2b_sentinel_cdse.py` (`TIME_FROM`, `TIME_TO`).
- `5_demo_passport.py` создаёт **вымышленные** данные (колонка `is_demo = 1`). Их нельзя
  показывать как реальные или использовать для проверки модели.
