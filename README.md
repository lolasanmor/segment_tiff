# 🛰️ Segmentación Geoespacial de Imágenes TIFF con SAM

Este repositorio contiene una herramienta en **Python** para la **segmentación automática de objetos en imágenes georreferenciadas TIFF**, utilizando el modelo **Segment Anything Model (SAM)** de Meta.

El script permite extraer objetos (por ejemplo, edificaciones u otras estructuras) a partir de imágenes raster y exportarlos como **polígonos geoespaciales en formato GeoJSON**, conservando la referencia espacial original.

---

## 📌 Funcionalidades principales

- Segmentación automática de imágenes TIFF georreferenciadas.
- Uso del modelo **SAM (Segment Anything Model)** para detección de objetos.
- Conversión de máscaras de segmentación a **polígonos GeoJSON**.
- Preservación de **CRS y transformaciones espaciales**.
- Posibilidad de:
  - Recortar imágenes por bounding box.
  - Filtrar objetos pequeños por área mínima.
  - Generar visualizaciones del resultado.
- Compatible con CPU y GPU (CUDA).

---

## 🧠 Tecnologías utilizadas

- **Python 3**
- **PyTorch**
- **Segment Anything Model (SAM)**
- **Rasterio / GeoPandas / Shapely**
- **NumPy / Matplotlib**
- **TIFF y procesamiento geoespacial**

---

## 📂 Estructura del repositorio

```text
├── segment_tiff.py        # Script principal de segmentación
├── requirements.txt       # Dependencias del proyecto
└── README.md              # Documentación del proyecto
