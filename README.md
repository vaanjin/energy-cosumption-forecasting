# Energy Consumption Forecasting Project

© 2025 Nexus Learn. All rights reserved.
~This Energy Consumption Forecasting application was developed by Nexus Developer as part of Nexus Learn's educational initiatives. ~This project is intended exclusively for college educational purposes and academic learning.
~Unauthorized commercial use, redistribution, or modification without express permission from Nexus Learn is prohibited. The      
 forecasting methodologies, algorithms, and user interface are provided to demonstrate time series analysis techniques in an educational context.
~For inquiries regarding the use of this project beyond academic settings, please contact Nexus Learn administration.
 Project Objective: To provide students and educators with a practical implementation of energy consumption forecasting using time series analysis techniques, facilitating hands-on learning in data science, statistical modeling, and sustainable energy management.

## Developer Contact:
LinkedIn: https://www.linkedin.com/in/mohan-kumar-0mk07/

If you have any questions, concerns, or feedback regarding this project, including implementation details, troubleshooting assistance, or enhancement requests, please feel free to reach out directly to the developer through the LinkedIn profile provided above. Mohan is committed to supporting users of this application and can provide guidance on adapting the forecasting methodologies for specific energy consumption scenarios or educational contexts.


## Overview
This project provides a comprehensive tool for analyzing and forecasting energy consumption patterns. It uses time series analysis techniques to identify patterns, trends, and seasonality in historical energy consumption data and generates accurate forecasts for future consumption.

## Key Features
- Upload and analyze historical energy consumption data
- Preprocess data with options for resampling and handling missing values
- Visualize time series patterns through decomposition and statistical analysis
- Train and compare multiple forecasting models
- Generate and visualize future consumption forecasts
- Export forecast data for further analysis

## Algorithms and Models
The application implements three powerful time series forecasting models:

1. **ARIMA (Auto-Regressive Integrated Moving Average)**
   - Models temporal dependencies in stationary time series
   - Controls for trend through differencing

2. **SARIMA (Seasonal ARIMA)**
   - Extends ARIMA to handle seasonal patterns
   - Accounts for both short-term dependencies and recurring seasonal patterns

3. **Exponential Smoothing**
   - Applies exponentially decreasing weights to past observations
   - Supports trend and seasonal components with additive or multiplicative structures

## Requirements
- Python 3.8 or higher
- Required Python packages (see installation instructions)

## Installation Instructions

### 1. Extract the file from the zip
```
- move to a directory & have a single file of Energy Consumption Forecasting
- open the file in the vs code by clicking ctrl + k + o 
- open the vs code terminal by clicking ctrl + `
- paste the following commands in the terminal one by one & click enter 

```

### 2. Create and activate virtual environment
**For Windows:**
```bash
python -m venv energy_forecast_env ( paste this command first & click enter wait for some time, until the venv is created )
energy_forecast_env\Scripts\activate ( after venv creation, activate the venv by pasting this command & click enter)
```


### 3. Install dependencies ( next install the dependencies )
```bash
pip install streamlit pandas numpy matplotlib seaborn plotly statsmodels scikit-learn scipy ( this may take some time atleast 5 mins )
```

### 4. Run the application
```bash
streamlit run app.py ( or )
python -m streamlit run app.py

```

## Usage Guide

### Step 1: Data Upload & Preprocessing
- Upload your CSV file containing timestamp and energy consumption data
- Alternatively, use the example data option to explore the application
- Preprocess data by selecting resampling options and methods to handle missing values
- Split data into training and testing sets

### Step 2: Time Series Analysis
- Analyze decomposed components (trend, seasonal, and residual)
- View autocorrelation and partial autocorrelation plots
- Get recommendations for model parameters based on data patterns

### Step 3: Model Training
- Configure parameters for ARIMA, SARIMA, and Exponential Smoothing models
- Train all three models on your data
- Compare model performance metrics (RMSE, MAE, MAPE)

### Step 4: Model Evaluation
- Analyze actual vs. predicted values
- View error distributions and patterns
- Assess model residuals for randomness

### Step 5: Future Forecasting
- Generate forecasts for your desired time horizon
- Visualize forecasted consumption patterns
- Export forecasts as CSV files for external use

## Example Data
The application includes an option to generate synthetic example data with realistic patterns:
- Daily and weekly consumption patterns
- Seasonal variations (higher in winter, lower in summer)
- Random variations to simulate real-world noise

## Project Structure
- `app.py` - Streamlit interface for the application
- `model.py` - Core forecasting functionality and model implementation
- `generate_sample_data.py` - Script to generate example data for testing

## Benefits and Applications
- **Utility Companies**: Optimize resource allocation and grid management
- **Facility Managers**: Improve energy efficiency and reduce operational costs
- **Consumers**: Understand usage patterns and identify potential savings
- **Researchers**: Analyze energy consumption trends and test forecasting methods

## Troubleshooting
- If experiencing issues with model training, try adjusting the parameters to better match your data patterns
- For large datasets, consider resampling to a lower frequency to improve performance
- Ensure your data has a regular time frequency for best results

## Contributing
Contributions to improve the project are welcome. Please feel free to submit pull requests or open issues to suggest enhancements or report bugs.

## License
This project is licensed under the MIT License - see the LICENSE file for details.