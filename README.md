# Cab Fare Prediction Dashboard

## Overview
This project builds a machine learning model to predict cab fares based on trip details such as distance, pickup hour, and day of the week. It includes data preprocessing, model training, and an interactive dashboard for real-time predictions.

The objective is to demonstrate an end-to-end workflow from raw data to a deployable application.

## Features
- Fare prediction using a trained machine learning model  
- Interactive dashboard built with Streamlit  
- Dynamic metrics based on real data  
- Visual insights including distance vs fare and hourly trends  
- Automatic model training if not available  

## Tech Stack
- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- Streamlit  
- MySQL

## Project Structure

car-fare-prediction/
├── app.py
├── main.py
├── db_connection.py
├── requirements.txt
├── README.md
└── outputs/
    ├── fare_vs_distance.png
    ├── avg_fare_by_hour.png
    ├── correlation_heatmap.png
    └── cab_fare_model.pkl

## Workflow

### Data Preparation
- Selected relevant features from the dataset  
- Handled missing values  
- Created time-based features (hour, day of week)  
- Filtered invalid records  

### Model Development
- Linear Regression model  
- Train-test split  
- Model training and prediction  

### Evaluation
- Mean Absolute Error (MAE)  
- Root Mean Squared Error (RMSE)  

### Application
- Streamlit dashboard for user interaction  
- Real-time prediction based on input features  
- Visualization of key trends  

## Running the Project

### 1. Install dependencies
pip install -r requirements.txt

### 2. Train the model
python main.py

### 3. Run the dashboard
streamlit run app.py

## Example
Input:
- Distance: 3 miles  
- Hour: 10  
- Day: Monday  

Output:
- Estimated Fare: approximately 12.50 USD  

## Notes
- Dataset is not included due to size constraints  
- Model file is generated automatically if not present  

## Conclusion
This project demonstrates how machine learning can be used to build a practical prediction system and deliver it through an interactive dashboard.

## Author
  Mariya Roseline A
