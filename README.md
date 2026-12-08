# CAD Visual Inspection System

## Overview

The CAD Visual Inspection System is a Python-based computer vision project designed to inspect physical components by comparing real-world images with CAD reference images.

The system uses image processing techniques to identify components, align CAD and real images, and generate a preliminary component presence inspection report.

## Problem Statement

The objective is to determine whether components listed in a CAD model are present or potentially absent in the corresponding physical assembly.

The project also proposes a high-level architecture for checking component positioning and dimensional deviations.

## Features

- CAD and real image comparison
- CAD component segmentation using pixel-value mapping
- Manual perspective alignment of CAD and real images
- Individual component extraction
- Component presence analysis using image-processing features
- Visual highlighting of likely present and potentially absent components
- Component bounding-box visualization
- CSV and JSON inspection reports
- Interactive inspection dashboard

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Streamlit
- Matplotlib

## Project Workflow

1. Load CAD reference images, real physical images and component masks.
2. Extract component information using the JSON pixel mapping.
3. Align CAD and real images using perspective transformation.
4. Extract individual components from the aligned mask.
5. Analyze component regions using edge density and grayscale contrast.
6. Classify components into preliminary inspection categories.
7. Generate visual inspection outputs and CSV/JSON reports.
8. Display inspection results through an interactive dashboard.

## Component Classification

The system generates the following inspection statuses:

- **Likely Present:** Image-processing features indicate that the component may be present.
- **Potentially Absent:** The detected image features do not sufficiently support component presence.
- **Needs Review:** The component requires manual verification.
- **Structural Component:** Identifies the main structure separately.
- **Not Represented in Mask:** No corresponding component pixels exist in the CAD mask.

These are preliminary classifications and should be verified against the physical assembly.

## Problem Statement 2: Proposed Architecture

The proposed architecture extends the current inspection workflow with:

1. Image preprocessing and alignment
2. Component extraction
3. Geometric comparison
4. Position and dimensional deviation analysis
5. Final inspection report

This architecture provides a possible direction for future development of automated geometric inspection.

## Installation

Clone the repository:

```bash
git clone https://github.com/cryptic-vedant/CAD-Visual-Inspection-System.git
cd CAD-Visual-Inspection-System
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Output

The project generates:

- Aligned CAD and real images
- Colored CAD component masks
- Component inspection overlays
- Component bounding-box visualizations
- CSV and JSON inspection reports

## Limitations and Future Improvements

- Improve component detection under different lighting conditions.
- Automate image alignment.
- Introduce more reliable component matching techniques.
- Implement geometric comparison for position and dimensional verification.
- Improve classification accuracy using additional image-processing or machine-learning methods.

## Author

**Vedant Tule**

B.Tech – Computer Science and Engineering (AI & ML)

Vellore Institute of Technology