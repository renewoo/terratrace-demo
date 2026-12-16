import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

print("Загружаю геоданные...")
pipelines = gpd.read_file("pipelines.geojson")
rivers = gpd.read_file("rivers.geojson")
wetlands = gpd.read_file("wetlands.geojson")

# Оставляем только линии для труб
pipelines = pipelines[pipelines.geometry.type.isin(["LineString", "MultiLineString"])].copy()

# Переводим всё в метрическую систему координат для Коми (UTM Zone 40N)
utm_crs = "EPSG:32640"
pipelines_utm = pipelines.to_crs(utm_crs)
rivers_utm = rivers.to_crs(utm_crs)
wetlands_utm = wetlands.to_crs(utm_crs)

# Объединяем реки и болота для быстрого расчета расстояний
rivers_union = rivers_utm.geometry.unary_union if not rivers_utm.empty else None
wetlands_union = wetlands_utm.geometry.unary_union if not wetlands_utm.empty else None

print("Нарезаю трубопроводы на сегменты по 1000 метров...")
segments = []
seg_counter = 1

for idx, row in pipelines_utm.iterrows():
    geom = row.geometry
    lines = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
    pipe_name = row.get("name", "Магистральный участок")
    if not isinstance(pipe_name, str):
        pipe_name = "Магистральный участок"
        
    for line in lines:
        length = line.length
        for start in np.arange(0, length, 1000):
            end = min(start + 1000, length)
            if end - start < 100:  # отбрасываем совсем мелкие обрезки короче 100 м
                continue
            coords = [line.interpolate(d) for d in np.linspace(start, end, num=10)]
            seg_geom = LineString(coords)
            
            dist_river = seg_geom.distance(rivers_union) if rivers_union else 9999.0
            dist_wetland = seg_geom.distance(wetlands_union) if wetlands_union else 9999.0
            
            # Расчет индекса внешней природной угрозы (0.0 - 1.0)
            if dist_river <= 100:
                river_risk = 0.85
            elif dist_river <= 500:
                river_risk = 0.55
            elif dist_river <= 1000:
                river_risk = 0.30
            else:
                river_risk = 0.10
                
            wetland_penalty = 0.20 if dist_wetland <= 200 else 0.0
            env_risk = round(min(1.0, river_risk + wetland_penalty), 2)
            
            segments.append({
                "segment_id": f"SEG-{seg_counter:04d}",
                "pipe_name": pipe_name,
                "length_m": round(end - start, 1),
                "dist_to_river_m": round(dist_river, 1),
                "dist_to_wetland_m": round(dist_wetland, 1),
                "env_risk": env_risk,
                "geometry": seg_geom
            })
            seg_counter += 1

result_gdf = gpd.GeoDataFrame(segments, crs=utm_crs)
# Возвращаем в стандартные координаты GPS (WGS84)
result_gdf = result_gdf.to_crs("EPSG:4326")
result_gdf.to_file("analyzed_segments.geojson", driver="GeoJSON")

print(f"Готово! Создано {len(result_gdf)} сегментов. Сохранено в analyzed_segments.geojson")