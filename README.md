
# Student Performance Prediction System

A machine learning-based application that predicts student academic performance by analyzing study habits, previous academic scores, extracurricular participation and other student-related factors.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

## Live Application

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://student-performance-predictor-aiml.streamlit.app/)

**Try the application:** https://student-performance-predictor-aiml.streamlit.app/
---

## Project Overview

The Student Performance Prediction System demonstrates how machine learning can be applied to educational data to understand factors associated with academic performance and estimate a student's Performance Index.

The project covers the complete machine learning workflow, from data understanding and preprocessing to exploratory data analysis, model development, evaluation and interactive prediction.

An interactive Streamlit dashboard allows users to enter student-related information and obtain predicted performance scores using the trained regression model.

## Project Objectives

- Understand and analyze student performance data.
- Clean and preprocess the dataset.
- Explore relationships between academic and lifestyle factors.
- Identify relevant features for performance prediction.
- Compare multiple regression algorithms.
- Evaluate model performance using appropriate regression metrics.
- Develop an interactive student performance prediction application.

## Application Preview

### Prediction Dashboard

![Student Performance Dashboard](Screenshots/Dashboard.png)

### Prediction Results

![Prediction Results](Screenshots/prediction_result.png)

### Model Information

![Model Information](Screenshots/model_information.png)

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python | Programming and implementation |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model training and evaluation |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Google Colab | Notebook development |
| Visual Studio Code | Application development |

## Dataset

The project uses a synthetic student performance dataset containing academic and lifestyle information.

| Dataset Information | Value |
| --- | ---: |
| Original records | 10,000 |
| Duplicate records removed | 127 |
| Cleaned records | 9,873 |
| Input features | 5 |
| Target variable | Performance Index |
| Training records | 7,898 |
| Testing records | 1,975 |

### Dataset Features

| Feature | Description |
| --- | --- |
| Hours Studied | Number of hours spent studying |
| Previous Scores | Previous academic examination scores |
| Extracurricular Activities | Participation in extracurricular activities |
| Sleep Hours | Number of hours spent sleeping |
| Sample Question Papers Practiced | Number of sample question papers completed |
| Performance Index | Target variable representing academic performance |

Both the original and cleaned datasets are available in the `Dataset` directory.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Dataset Collection] --> B[Data Understanding]
    B --> C[Data Cleaning]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Selection and Encoding]
    E --> F[Training and Testing Split]
    F --> G[Model Training]
    G --> H[Cross-Validation]
    H --> I[Model Selection]
    I --> J[Final Model Evaluation]
    J --> K[Performance Prediction]
    K --> L[Streamlit Application]
```

## Data Preprocessing

The preprocessing stage involved:

- Missing value detection and verification.
- Duplicate record identification and removal.
- Data type verification.
- Categorical value consistency checks.
- Numerical value validation.
- Outlier detection using the Interquartile Range method.
- Binary encoding of extracurricular activities.
- Separation of input features and target variable.

## Exploratory Data Analysis

Exploratory data analysis was performed to understand the distribution of student performance and the relationships between different input features.

### Performance Distribution

![Performance Distribution](Visualizations/performance_distribution.png)

### Study Hours and Student Performance

![Study Hours Analysis](Visualizations/study_hours_average.png)

### Correlation Analysis

![Correlation Heatmap](Visualizations/correlation_heatmap.png)

### Key Observations

- Previous Scores showed the strongest individual correlation with student performance.
- Hours Studied showed a moderate positive relationship with the Performance Index.
- Sleep Hours, extracurricular activities and practice papers showed weaker individual correlations.
- All five input features were retained in the final model.

## Model Development

The following regression models were implemented and compared:

- Dummy Regressor (Baseline)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

An 80:20 training and testing split was applied using a fixed random state.

Five-fold cross-validation was performed on the training dataset to compare the regression models.

### Cross-Validation Comparison

![Cross Validation Comparison](Visualizations/cross_validation_comparison.png)

## Final Model Selection

Linear Regression was selected as the final model based on its cross-validation performance.

| Cross-Validation Metric | Result |
| --- | ---: |
| Mean CV RMSE | 2.0373 |
| Mean CV R² Score | 0.9887 |

## Model Evaluation

The selected model was evaluated on the unseen testing dataset.

| Evaluation Metric | Result |
| --- | ---: |
| Mean Absolute Error (MAE) | 1.6470 |
| Mean Squared Error (MSE) | 4.3059 |
| Root Mean Squared Error (RMSE) | 2.0751 |
| R² Score | 0.9884 |

The Linear Regression model explained approximately 98.84% of the variation in the Performance Index on the testing dataset.

The Mean Absolute Error indicates that the predictions differed from actual performance scores by approximately 1.65 points on average.

### Actual vs Predicted Performance

![Actual vs Predicted Performance](Visualizations/actual_vs_predicted.png)

### Residual Analysis

![Residual Plot](Visualizations/residual_plot.png)

### Feature Contribution Analysis

![Feature Contribution Analysis](Visualizations/feature_contribution.png)

## Prediction Application

The Streamlit application provides an interactive interface for predicting student performance.

### Application Features

- Interactive student profile inputs.
- Machine learning-based performance prediction.
- Circular Performance Index indicator.
- Model evaluation metrics.
- Student profile summary.
- Responsive dashboard with academic-themed styling.
- Trained model integration without retraining.

## Project Structure

```text
Student_Performance_Prediction_System/
│
├── .streamlit/
│   └── config.toml
│
├── Dataset/
│   ├── Student_Performance.csv
│   └── Student_Performance_Cleaned.csv
│
├── Models/
│   └── student_performance_model.pkl
│
├── Results/
│   ├── feature_coefficients.csv
│   ├── feature_selection_comparison.csv
│   ├── final_model_results.csv
│   └── model_comparison.csv
│
├── Visualizations/
├── Screenshots/
├── Project Report/
├── Presentation/
│
├── Student_Performance_Prediction_System.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Download the repository

Clone or download the repository and open its main directory.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source venv/bin/activate
```

### 4. Install the required dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

## Limitations

- The model was trained on a synthetic student performance dataset.
- Only five input features are considered for prediction.
- Factors such as attendance, motivation, learning environment and teaching quality are not included.
- Model generalization to real-world student data has not been evaluated.
- Predicted scores represent estimates rather than guaranteed academic outcomes.

## Future Enhancements

- Incorporate real-world educational datasets.
- Include additional academic and behavioral features.
- Explore additional regression algorithms.
- Evaluate performance across different educational institutions.
- Develop personalized academic insights and recommendations.

## Conclusion

The Student Performance Prediction System demonstrates the practical application of machine learning in educational data analysis.

The project integrates data preprocessing, exploratory data analysis, regression model comparison, performance evaluation and an interactive prediction interface into a complete machine learning workflow.

The system serves as an educational demonstration of student performance prediction and provides a foundation for future improvements.

---

**Author:** Atmika Khandelwal
