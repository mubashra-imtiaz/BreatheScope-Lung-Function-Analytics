# 🫁 BreatheScope – Lung Function Analysis & FEV1 Prediction

**An Interactive Machine Learning Application for Lung Function Analysis and Smoking-Related Prediction**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-green.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Deployed-success.svg)](https://streamlit.io/)

🌐 **Live Application:** https://breathescope-lung-function-analytics-gagz6ttpu2nbkpvkzwnhx2.streamlit.app/

📂 **GitHub Repository:** https://github.com/mubashra-imtiaz/BreatheScope-Lung-Function-Analytics

---

## 📌 1. Project Overview

**BreatheScope** is an interactive, machine-learning-based web application developed to explore lung function, analyze smoking-related patterns, and predict Forced Expiratory Volume in the first second (FEV1).

The project uses data from the **National Health and Nutrition Examination Survey (NHANES) 2011–2012** to investigate relationships between demographic characteristics, body measurements, smoking history, and lung function.

The application combines data preprocessing, exploratory data analysis, statistical visualization, and machine learning into a single user-friendly platform built with Streamlit.

A key objective is to investigate whether incorporating smoking history alongside basic demographic and physical characteristics improves FEV1 prediction.

BreatheScope implements two Random Forest regression models:

1. **Basic Model:** Predicts FEV1 using age, sex, race/ethnicity, height, and weight.
2. **Smoking-Extended Model:** Uses the same basic variables with additional smoking-history information.

The application also allows users to explore datasets and obtain predictions for individual entries or uploaded CSV files.

## 🎯 2. Project Objectives

- Analyze lung function measurements using real-world NHANES data.
- Explore relationships between smoking habits and lung function.
- Identify patterns and differences among smoking groups.
- Develop two machine learning models for FEV1 prediction.
- Compare model performance with and without smoking-history variables.
- Provide interactive visualizations and data exploration tools.
- Allow users to generate predictions using their own information or uploaded datasets.
- Present machine learning results through an accessible web application.

## ✨ 3. Key Features

### 📊 Interactive Dashboard
- Overview of the dataset.
- Key statistical summaries.
- Interactive data exploration.
- Visual presentation of important project findings.

### 📁 Data Upload and Exploration
- Upload CSV datasets.
- Examine dataset structure and records.
- Inspect missing values and data quality.
- Explore uploaded data through summaries and visualizations.

### 🧹 Data Quality Analysis
- Examine missing observations.
- Identify invalid or inconsistent values.
- Apply data validation and cleaning procedures.
- Review data quality before analysis.

### 📈 Lung Function Analysis
- Explore lung function measurements.
- Investigate smoking-group differences.
- Analyze relationships between variables.
- Visualize statistical patterns.

### 🤖 Model Results
- Compare Basic and Smoking-Extended Random Forest models.
- Display model evaluation metrics.
- Examine prediction performance.
- Understand the effect of adding smoking-history variables.

### 🔮 FEV1 Prediction
Two prediction options are available:

**Individual Prediction**
- Enter an individual's demographic and physical information.
- Provide smoking history for the extended model.
- Generate predictions from both models.

**CSV-Based Prediction**
- Download a prediction template.
- Upload a CSV containing multiple individuals.
- Generate FEV1 predictions using both models.
- Download the resulting predictions as a CSV file.

The NHANES dataset is used to train the models, while predictions are generated for the information supplied by the user.

## 🗂️ 4. Dataset Description

The project uses the **NHANES 2011–2012 dataset**, combining information from four data files:

| Dataset | Description |
|---|---|
| DEMO_G | Demographic information |
| BMX_G | Body measurements |
| SMQ_G | Smoking questionnaire |
| SPX_G | Spirometry and lung function measurements |

These datasets are merged using participant identifiers and processed to create a unified dataset.

The final cleaned dataset contains **3,721 participants**.

### Important Variables

| Variable | Description |
|---|---|
| Age | Participant's age |
| Sex | Participant's sex |
| Race/Ethnicity | Participant's racial/ethnic category |
| Height | Height in centimeters |
| Weight | Weight in kilograms |
| Smoking Group | Never, former, or current smoker |
| Smoking History | Additional smoking-related information |
| FEV1 | Forced Expiratory Volume in one second |
| FVC | Forced Vital Capacity |

FEV1 is the target variable used for regression modelling. FVC is not used as a predictor.

## ⚙️ 5. Data Preprocessing

Before model development and analysis, the raw datasets undergo several preprocessing steps:

1. **Data Loading:** Import the four NHANES datasets.
2. **Data Merging:** Combine datasets using participant identifiers.
3. **Column Renaming:** Convert original NHANES variable names into meaningful column names.
4. **Special Code Handling:** Identify and clean special missing-value codes.
5. **Examination Filtering:** Retain participants with complete required examination information.
6. **Lung Function Validation:** Filter invalid FEV1 and FVC measurements.
7. **Quality Filtering:** Retain spirometry quality grades A and B.
8. **Age Filtering:** Include participants aged 20–79.
9. **Smoking Classification:** Categorize participants as never, former, or current smokers.
10. **Feature Preparation:** Prepare demographic, physical, and smoking-history variables for analysis and modelling.

The resulting cleaned dataset is used throughout the application.

## 🧠 6. Machine Learning Methodology

BreatheScope uses **Random Forest Regression**, an ensemble learning algorithm that combines predictions from multiple decision trees.

### Model 1: Basic Model

The Basic Model predicts FEV1 using:

- Age
- Sex
- Race/Ethnicity
- Height
- Weight

### Model 2: Smoking-Extended Model

The Smoking-Extended Model uses all Basic Model variables, together with:

- Smoking group
- Age started smoking
- Years smoked
- Cigarettes per day
- Years since quitting

Smoking-related features are derived from the available questionnaire information.

For example:
- Never-smokers are assigned zero years smoked.
- Current smokers' smoking duration is calculated using their current age and starting age.
- Former smokers' smoking duration is calculated using their starting and quitting ages.
- Quit duration is converted into years where applicable.

### Model Training

Both models are trained and evaluated using the same dataset split to ensure a fair comparison.

| Dataset | Participants |
|---|---:|
| Training Set (80%) | 2,976 |
| Testing Set (20%) | 745 |
| Total | 3,721 |

The preprocessing operations, including missing-value imputation, categorical encoding, and scaling, are incorporated into the machine learning pipeline to prevent data leakage.

Five-fold cross-validation is also used to assess model performance.

## 📊 7. Model Performance and Results

The two models are evaluated using three main regression metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.
- **R² (Coefficient of Determination):** Measures how much variation in the target variable is explained by the model.

### Performance Comparison

| Evaluation Metric | Basic Model | Smoking-Extended Model |
|---|---:|---:|
| MAE | 378 mL | 371 mL |
| RMSE | 487 mL | 478 mL |
| R² | 0.701 | 0.713 |

### Key Findings

- Both models demonstrate the ability to predict FEV1 from demographic and physical characteristics.
- The Smoking-Extended Model achieves slightly better performance across all three reported metrics.
- Adding smoking-history variables reduces RMSE by approximately 9 mL.
- The R² score increases from 0.701 to 0.713.

These results suggest that smoking-history information provides a modest improvement in predictive performance.

**Important:** The results demonstrate predictive associations, not proof that smoking caused a particular reduction in an individual's lung function.

## 🛠️ 8. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| Git & GitHub | Version control and collaboration |
| Streamlit Community Cloud | Application deployment |
| Google Colab | Development and experimentation |

## 👥 9. Team Members and Contributions

BreatheScope was developed collaboratively by three team members. Each member was assigned specific backend and frontend responsibilities, contributing to the development of an integrated data analytics and machine learning application.

### Member 1: Yusra Faheem(108) – Data Processing and Overview

**Backend Development**

- Developed the `DatasetLoader` class for loading and managing datasets.
- Implemented the `DataCleaner` class for data preprocessing and cleaning.
- Contributed to preparing the NHANES dataset for downstream analysis.

**Frontend Development**

- Developed the Data Upload and Quality interface.
- Implemented the Overview section.
- Contributed to dataset exploration and presentation.

### Member 2: Mubashra Imtiaz(031) – Machine Learning and Lung Analysis

**Backend Development**

- Developed the `LungFunctionModel` class.
- Implemented the Basic Random Forest Regression Model.
- Developed the Smoking-Extended Random Forest Regression Model.
- Implemented smoking-history feature engineering.
- Developed the `LungAnalyzer` function for lung function analysis.
- Implemented model training, prediction, and evaluation procedures.
- Evaluated models using MAE, RMSE, R², and cross-validation.
- Developed automated tests for the machine learning components.

**Frontend Development**

- Developed the Model Results interface.
- Implemented the individual FEV1 prediction form.
- Developed CSV-based prediction functionality.
- Integrated both machine learning models into the prediction interface.

### Member 3: Syeda Noor Fatima(042) – Analysis and Pipeline Integration

**Backend Development**

- Developed the `BreatheScopePipeline` class.
- Implemented the `save_output()` functionality.
- Contributed to backend pipeline integration and execution.

**Frontend Development**

- Developed the Smoking-Group Exploration section.
- Implemented interactive charts and visualization controls.
- Developed data download functionality.
- Contributed to integrating the analysis and visualization components into the application.

### Collaborative Contributions

All three members contributed to the overall development of BreatheScope through collaborative planning, testing, debugging, integration, and documentation.

The final application brings together the individual components into one deployed Streamlit platform.

## 📂 10. Project Structure

The project is organized into modular components to support maintainability and collaboration.

```text
BreatheScope/
│
├── app.py
├── model_pages.py
├── entry_forms.py
├── pipeline.py
├── run_pipeline.py
├── requirements.txt
│
├── DataToolkit/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_cleaner.py
│   ├── data_validator.py
│   ├── model.py
│   ├── backend.py
│   └── logger.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── cleaned_data.csv
│
├── tests/
│   └── test_model.py
│
└── README.md
```

*Note: The structure above represents the main project components. Additional modules and folders may be present in the repository.*

## 🚀 11. Installation and Local Execution

To run BreatheScope locally:

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd BreatheScope
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Ensure Dataset Availability

Place the required NHANES raw CSV files inside:

```text
data/raw/
```

Alternatively, if using the already processed dataset, ensure that:

```text
data/processed/cleaned_data.csv
```

is available.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser through the local Streamlit server.

## ☁️ 12. Deployment

BreatheScope is deployed using **Streamlit Community Cloud**.

The deployment process connects the GitHub repository to Streamlit Community Cloud, allowing the application to run online without requiring users to install Python or configure a local development environment.

**Live Application:** [Insert Your Streamlit Deployment URL]

## ⚠️ 13. Limitations and Considerations

- The models are trained using NHANES 2011–2012 data, representing a specific US adult population.
- Predictions may be less accurate for populations that differ from the training dataset.
- Smoking questionnaire information contains missing responses and limitations.
- Cigarettes-per-day information is not equally available for every smoking group.
- Adding smoking history produces only a modest improvement in the reported evaluation results.
- Model predictions are estimates and should not be interpreted as actual spirometry measurements.
- BreatheScope is an educational and analytical project, not a clinically validated diagnostic tool.

**Medical Disclaimer:** This application is intended for educational and research purposes only. It does not provide medical advice, diagnose respiratory conditions, or replace professional medical assessment or spirometry testing.

## 🤖 14. AI Tools and Assistance Declaration

AI-assisted tools were used during the development process to support debugging, code explanations, documentation, and problem-solving.

**Claude AI** was used as an AI-assisted development resource for guidance on troubleshooting, testing, and documentation.

The project team remains responsible for reviewing, understanding, testing, and explaining the submitted implementation.

AI assistance is acknowledged transparently in accordance with the academic project requirements.

## 🔮 15. Future Improvements

Potential future enhancements include:

- Exploring additional machine learning algorithms.
- Improving prediction accuracy through systematic feature analysis.
- Expanding model evaluation across different population groups.
- Adding more interactive statistical visualizations.
- Improving the handling of incomplete smoking-history information.
- Further validating model performance on independent datasets.
- Enhancing the application's accessibility and user experience.

## 🎓 16. Academic Project Information

**Project Name:** BreatheScope – Lung Function Analysis and FEV1 Prediction

**Project Type:** Machine Learning and Data Analytics Mini Project

**Data Source:** NHANES 2011–2012

**Application Framework:** Streamlit

**Machine Learning Approach:** Random Forest Regression

**Project Repository:** https://github.com/mubashra-imtiaz/BreatheScope-Lung-Function-Analytics

**Live Application:** https://breathescope-lung-function-analytics-gagz6ttpu2nbkpvkzwnhx2.streamlit.app/

---

### Developed with dedication by the BreatheScope Team 🫁

*Transforming health data into meaningful insights through data analytics and machine learning.*
