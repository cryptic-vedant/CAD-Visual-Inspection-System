# CAD Visual Inspection System

## Project Overview
The CAD Visual Inspection System is a computer vision-based application designed to inspect physical components against CAD reference images.

It uses image processing techniques to align CAD images with real-world photographs, identify component regions, analyze their presence, and generate visual inspection reports.

## Key Features
- CAD component extraction using segmentation masks.
- Manual alignment of CAD and physical images.
- Component presence analysis using image processing.
- Front fastener detection and comparison.
- Visual highlighting of potentially missing components.
- Component-wise CSV and JSON inspection reports.
- Interactive Streamlit dashboard.

## Technologies Used
- Python
- OpenCV
- NumPy
- Pandas
- Streamlit

## Installation

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

## Inspection Pipeline
1. Load CAD reference images and segmentation masks.
2. Extract individual CAD components.
3. Align CAD images with physical inspection images.
4. Perform component presence analysis.
5. Generate annotated images and inspection reports.
6. Visualize the results through the Streamlit dashboard.

## Limitations
The current component-presence results are preliminary image-analysis estimates. Detection accuracy depends on image alignment, lighting, camera angle, and component visibility. Manual verification is recommended for uncertain results.

## Output
The application provides visual inspection images, component-wise reports, and an interactive dashboard for reviewing inspection results.