# EDC-MF3DGNet

**Computational Platform for Endocrine-Disrupting Chemical (EDC) Prediction via Multi-Feature and 3D Geometry-Integrated Graph Neural Networks (MF3DGNet)**

## Overview

**EDC-MF3DGNet** is an R Shiny and Python (PyTorch) web application for screening potential endocrine-disrupting chemicals (EDCs) and predicting key toxicity mechanism nodes across nuclear receptor molecular initiating events (NR-MIEs), non-NR MIEs, hub key events (KEs), and adverse outcomes (AOs). It supports both SMILES input and interactive JSME structure sketching for single-chemical and batch ($\le 50$) predictions.

## Repository Structure

```text
EDC-MF3DGNet/
├── app.R                      # R Shiny web application
├── shiny_python_chem2.py      # Python backend for inference and visualization
├── function_code.py           # Core MF3DGNet model code
├── www/                       # Web assets (JSME editor, figures, and curated datasets)
├── models/                    # Pre-trained PyTorch model weights (.pth)
├── LICENSE                    # MIT License
└── README.md                  # Project documentation
```

## Quick Start

### Requirements
- **R** ($\ge$ 4.1.0): Required R packages are automatically checked and installed via `envchek()` on startup.
- **Python** ($\ge$ 3.8): Requires `torch`, `pandas`, `numpy`, `rdkit`, and `matplotlib`.

### Run the Application
```bash
git clone https://github.com/sankeggh/EDC-MF3DGNet.git
cd EDC-MF3DGNet
R -e "shiny::runApp('app.R', launch.browser = TRUE)"
```
*(Optional: Set `export PYTHON_PATH=$(which python3)` before launching if using a custom Python environment.)*

## Citation

If you use **EDC-MF3DGNet** in your research, please cite:

> <Authors>. (<Year>). <Title>. *Journal of Cheminformatics*. DOI: <DOI>

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- **Issues**: [GitHub Issues](https://github.com/sankeggh/EDC-MF3DGNet/issues)
- **Email**: gaohuan9312@163.com