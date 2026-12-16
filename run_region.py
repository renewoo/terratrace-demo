"""
run_region.py — запускает по порядку все шаги обработки для одной территории.

Использование (из папки проекта):
  python run_region.py perm        все шаги с начала
  python run_region.py perm 3      начать с шага 3 (если предыдущие уже прошли)

Перед этим должна быть выполнена команда:  python 0_download_osm.py perm
Шаги: 1 геоанализ, 2b снимки Sentinel-2 (спросит ключи Copernicus), 3 дороги, 4 геология, 6 сток разлива.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["1_geo_analysis.py", "2b_sentinel_cdse.py", "3_threats.py", "4_geology.py", "6_hydrology.py"]


def main():
    if len(sys.argv) < 2:
        print("Укажите территорию, например: python run_region.py perm")
        return
    name = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    folder = ROOT / "regions" / name
    if not (folder / "pipelines.geojson").exists():
        print(f"Нет данных для «{name}». Сначала выполните: python 0_download_osm.py {name}")
        return
    os.environ["TERRATRACE_GEO"] = str(ROOT / "geology")      # общая папка с геологическими файлами
    os.environ["TERRATRACE_REGION"] = name
    os.environ["TERRATRACE_PREFIX"] = name.upper()[:4]        # приставка к номерам сегментов: PERM-0001
    os.chdir(folder)
    for step in [s for s in STEPS if int(s[0]) >= start]:
        print("\n" + "=" * 60 + f"\nШАГ {step}   (территория {name})\n" + "=" * 60)
        sys.argv = [step]
        try:
            runpy.run_path(str(ROOT / step), run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"\nШаг {step} остановился: {e.code}")
                print(f"Исправьте причину и продолжите с этого шага: python run_region.py {name} {int(step[0])}")
                return
    print("\nГОТОВО. Теперь из папки проекта: python 5_demo_passport.py, затем python -m streamlit run app.py")


if __name__ == "__main__":
    main()