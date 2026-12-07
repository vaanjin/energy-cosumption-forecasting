import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import io
import base64
from model import EnergyForecaster

# Set page configuration
st.set_page_config(
    page_title="Energy Consumption Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styles
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495e;
        margin-bottom: 1rem;
    }
    .chart-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background-color: #f1f8ff;
        border-radius: 5px;
        padding: 10px;
        margin: 5px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    .success-text {
        color: #28a745;
        font-weight: bold;
    }
    .error-text {
        color: #dc3545;
        font-weight: bold;
    }
    .info-box {
        background-color: #e8f4fd;
        border-left: 5px solid #3498db;
        padding: 10px;
        border-radius: 3px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'forecaster' not in st.session_state:
    st.session_state.forecaster = EnergyForecaster()
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'future_forecast' not in st.session_state:
    st.session_state.future_forecast = None
if 'tab_selection' not in st.session_state:
    st.session_state.tab_selection = "Data Upload & Preprocessing"


def main():
    # Header
    st.markdown("<h1 class='main-header'>⚡ Energy Consumption Forecaster</h1>", unsafe_allow_html=True)
    
    # Create sidebar
    with st.sidebar:
        st.markdown("## Navigation")
        tab_selection = st.radio("Choose a Step", [
            "Data Upload & Preprocessing", 
            "Time Series Analysis", 
            "Model Training", 
            "Model Evaluation",
            "Future Forecasting"
        ])
        st.session_state.tab_selection = tab_selection
        
        st.markdown("---")
        
        # Sidebar info
        st.markdown("## About")
        st.markdown("""
        This application helps you forecast energy consumption using time series analysis techniques including:
        - ARIMA (Auto-Regressive Integrated Moving Average)
        - SARIMA (Seasonal ARIMA)
        - Exponential Smoothing
        
        Upload your historical energy consumption data, analyze patterns, train models, and generate future forecasts.
        """)
        
        st.markdown("---")
        
        # Display app status
        st.markdown("## App Status")
        
        if st.session_state.data_loaded:
            st.markdown("✅ Data loaded")
            
            # Display basic data info
            data = st.session_state.forecaster.data
            st.markdown(f"**Records:** {len(data)}")
            st.markdown(f"**Date Range:** {data.index.min().date()} to {data.index.max().date()}")
            st.markdown(f"**Mean Consumption:** {data['consumption'].mean():.2f}")
        else:
            st.markdown("❌ No data loaded")
        
        if st.session_state.models_trained:
            st.markdown("✅ Models trained")
            
            # Display best model info
            best_model = st.session_state.forecaster.best_model
            metrics = st.session_state.forecaster.results[best_model]
            st.markdown(f"**Best Model:** {best_model}")
            st.markdown(f"**RMSE:** {metrics['rmse']:.2f}")
            st.markdown(f"**MAPE:** {metrics['mape']:.2f}%")
        else:
            st.markdown("❌ No models trained")
    
    # Main content based on selected tab
    if st.session_state.tab_selection == "Data Upload & Preprocessing":
        data_upload_preprocessing()
    elif st.session_state.tab_selection == "Time Series Analysis":
        time_series_analysis()
    elif st.session_state.tab_selection == "Model Training":
        model_training()
    elif st.session_state.tab_selection == "Model Evaluation":
        model_evaluation()
    elif st.session_state.tab_selection == "Future Forecasting":
        future_forecasting()


def data_upload_preprocessing():
    st.markdown("<h2 class='sub-header'>Data Upload & Preprocessing</h2>", unsafe_allow_html=True)
    
    # Data upload section
    st.markdown("### 1. Upload Energy Consumption Data")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <p>Upload your historical energy consumption data in CSV format.</p>
        <p>The file should contain at least:</p>
        <ul>
            <li>A timestamp/date column</li>
            <li>An energy consumption value column</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        # Example data option
        use_example = st.checkbox("Use example data instead")
        
        if use_example:
            # Generate example data
            st.markdown("Using example hourly energy consumption data")
            
            # Create example data (one year of hourly data)
            start_date = datetime(2022, 1, 1)
            periods = 24 * 365  # Hourly data for a year
            dates = [start_date + timedelta(hours=i) for i in range(periods)]
            
            # Create consumption with daily, weekly patterns and some trend
            hourly_pattern = np.sin(np.linspace(0, 2*np.pi, 24)) + 1  # Daily pattern
            weekly_pattern = np.sin(np.linspace(0, 2*np.pi, 7)) * 0.3 + 1  # Weekly pattern
            
            consumption = []
            for i in range(periods):
                hour_of_day = i % 24
                day_of_week = (i // 24) % 7
                
                # Base consumption with hourly and weekly patterns
                base = hourly_pattern[hour_of_day] * 100  # Base hourly pattern
                weekly_factor = weekly_pattern[day_of_week]  # Weekly factor
                
                # Add seasonality (higher in winter, lower in summer)
                day_of_year = (i // 24) % 365
                seasonal_factor = np.cos(day_of_year * 2*np.pi/365) * 20 + 200
                
                # Add some random variation
                random_factor = np.random.normal(0, 5)
                
                value = base * weekly_factor + seasonal_factor + random_factor
                consumption.append(value)
            
            # Create DataFrame
            example_data = pd.DataFrame({
                'timestamp': dates,
                'consumption': consumption
            })
            
            # Convert to CSV for download
            csv = example_data.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="example_energy_data.csv">Download example data</a>'
            st.markdown(href, unsafe_allow_html=True)
            
            # Load the example data
            success, message = st.session_state.forecaster.load_data(
                None, 
                date_column='timestamp', 
                target_column='consumption'
            )
            
            # Manually set the data
            st.session_state.forecaster.data = example_data.set_index('timestamp')
            st.session_state.data_loaded = True
    
    with col2:
        if uploaded_file is not None and not use_example:
            # Save the uploaded file to a temporary location
            bytes_data = uploaded_file.getvalue()
            
            # Create a BytesIO object
            data_bytes = io.BytesIO(bytes_data)
            
            # Preview the data
            df_preview = pd.read_csv(data_bytes, nrows=5)
            st.write("Data Preview:")
            st.dataframe(df_preview, use_container_width=True)
            
            # Reset the file pointer to the beginning
            data_bytes.seek(0)
            
            # Column selection
            st.markdown("### Select Columns")
            
            # Get column names
            column_names = df_preview.columns.tolist()
            
            # Let user select date column
            date_column = st.selectbox(
                "Select the date/timestamp column",
                options=column_names,
                index=0 if column_names else None
            )
            
            # Let user select consumption column
            consumption_column = st.selectbox(
                "Select the energy consumption column",
                options=[col for col in column_names if col != date_column],
                index=0 if len(column_names) > 1 else None
            )
            
            # Load button
            if st.button("Load Data"):
                with st.spinner("Loading data..."):
                    # Reset the file pointer again
                    data_bytes.seek(0)
                    
                    # Convert BytesIO to a temporary CSV file
                    temp_csv = io.StringIO(data_bytes.getvalue().decode("utf-8"))
                    
                    # Load the data
                    success, message = st.session_state.forecaster.load_data(
                        temp_csv, 
                        date_column=date_column, 
                        target_column=consumption_column
                    )
                    
                    if success:
                        st.session_state.data_loaded = True
                        st.success(message)
                    else:
                        st.error(message)
        
        # Display data info if loaded
        if st.session_state.data_loaded:
            data = st.session_state.forecaster.data
            
            st.markdown("### Data Information")
            
            # Display basic data statistics
            st.write(f"**Number of records:** {len(data)}")
            st.write(f"**Date range:** {data.index.min().date()} to {data.index.max().date()}")
            st.write(f"**Frequency:** {pd.infer_freq(data.index) or 'Irregular'}")
            
            # Display data statistics
            st.write("**Summary Statistics:**")
            st.dataframe(data.describe(), use_container_width=True)
            
            # Plot the time series
            st.markdown("### Time Series Plot")
            fig = px.line(
                data, 
                x=data.index, 
                y='consumption', 
                title='Energy Consumption Time Series',
                labels={'consumption': 'Energy Consumption', 'index': 'Date/Time'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    # Preprocessing section
    st.markdown("### 2. Data Preprocessing")
    
    if st.session_state.data_loaded:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Resampling Options**")
            
            # Resampling frequency selection
            resample_freq = st.selectbox(
                "Resample data frequency",
                options=[
                    ("No resampling", None),
                    ("Hourly", "H"),
                    ("Daily", "D"),
                    ("Weekly", "W"),
                    ("Monthly", "M")
                ],
                format_func=lambda x: x[0],
                index=0
            )[1]
            
            # Method to fill missing values
            fill_method = st.selectbox(
                "Method to fill missing values",
                options=[
                    ("Linear interpolation", "linear"),
                    ("Forward fill", "ffill"),
                    ("Backward fill", "bfill"),
                    ("Mean value", "mean")
                ],
                format_func=lambda x: x[0],
                index=0
            )[1]
        
        with col2:
            # Test size for train/test split
            test_size = st.slider(
                "Test set size (%)",
                min_value=10,
                max_value=40,
                value=20,
                step=5
            ) / 100
            
            # Preprocess button
            if st.button("Preprocess Data"):
                with st.spinner("Preprocessing data..."):
                    # Preprocess data
                    success, message = st.session_state.forecaster.preprocess_data(
                        resample_freq=resample_freq,
                        fill_method=fill_method
                    )
                    
                    if success:
                        st.success(message)
                        
                        # Split the data
                        split_success, split_message = st.session_state.forecaster.split_data(
                            test_size=test_size
                        )
                        
                        if split_success:
                            st.success(split_message)
                            
                            # Show updated data plot
                            train_data = st.session_state.forecaster.train_data
                            test_data = st.session_state.forecaster.test_data
                            
                            fig = go.Figure()
                            
                            # Add training data
                            fig.add_trace(go.Scatter(
                                x=train_data.index,
                                y=train_data['consumption'],
                                name='Training Data',
                                line=dict(color='blue')
                            ))
                            
                            # Add testing data
                            fig.add_trace(go.Scatter(
                                x=test_data.index,
                                y=test_data['consumption'],
                                name='Testing Data',
                                line=dict(color='red')
                            ))
                            
                            fig.update_layout(
                                title='Training/Testing Split',
                                xaxis_title='Date',
                                yaxis_title='Energy Consumption',
                                height=500
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.error(split_message)
                    else:
                        st.error(message)
    else:
        st.warning("Please load data first.")


def time_series_analysis():
    st.markdown("<h2 class='sub-header'>Time Series Analysis</h2>", unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or st.session_state.forecaster.train_data is None:
        st.warning("Please load and preprocess data first before analyzing time series.")
        return
    
    # Run the analysis
    if 'analysis_results' not in st.session_state or st.session_state.analysis_results is None:
        with st.spinner("Analyzing time series patterns..."):
            success, results = st.session_state.forecaster.analyze_time_series()
            
            if success:
                st.session_state.analysis_results = results
            else:
                st.error(results)
                return
    
    # Display time series components
    st.markdown("### Time Series Decomposition")
    st.markdown("Breakdown of the time series into trend, seasonal, and residual components")
    
    decomposition = st.session_state.analysis_results['decomposition']
    
    # Create figure for decomposition
    fig = go.Figure()
    
    # Add observed data
    fig.add_trace(go.Scatter(
        x=decomposition['observed'].index,
        y=decomposition['observed'],
        name='Observed',
        line=dict(color='blue')
    ))
    
    # Add trend
    fig.add_trace(go.Scatter(
        x=decomposition['trend'].index,
        y=decomposition['trend'],
        name='Trend',
        line=dict(color='red')
    ))
    
    # Layout
    fig.update_layout(
        title='Observed vs Trend',
        xaxis_title='Date',
        yaxis_title='Energy Consumption',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Create tabs for seasonal and residual components
    tab1, tab2 = st.tabs(["Seasonal Component", "Residual Component"])
    
    with tab1:
        # Plot seasonal component
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=decomposition['seasonal'].index,
            y=decomposition['seasonal'],
            name='Seasonal Component',
            line=dict(color='green')
        ))
        
        fig.update_layout(
            title='Seasonal Component',
            xaxis_title='Date',
            yaxis_title='Value',
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Find the frequency of the seasonality
        seasonal_data = decomposition['seasonal']
        unique_pattern_length = None
        
        # Try to find repeating pattern
        try:
            # Look at first 365 values maximum
            values_to_check = min(365, len(seasonal_data))
            values = seasonal_data.iloc[:values_to_check].values
            
            # Find pattern by autocorrelation
            for i in range(1, values_to_check // 2):
                if np.allclose(values[:i], values[i:2*i], rtol=1e-3, atol=1e-3):
                    unique_pattern_length = i
                    break
                    
            if unique_pattern_length:
                st.write(f"Detected seasonal pattern repeats approximately every {unique_pattern_length} periods")
                
                # If daily data, translate to meaningful pattern
                freq = pd.infer_freq(seasonal_data.index)
                if freq == 'D':
                    if unique_pattern_length == 7:
                        st.write("This indicates a **weekly pattern**")
                    elif unique_pattern_length in [28, 29, 30, 31]:
                        st.write("This indicates a **monthly pattern**")
                    elif unique_pattern_length in range(365, 366):
                        st.write("This indicates an **annual pattern**")
                elif freq == 'H':
                    if unique_pattern_length == 24:
                        st.write("This indicates a **daily pattern**")
                    elif unique_pattern_length == 168:  # 24*7
                        st.write("This indicates a **weekly pattern**")
        except Exception as e:
            st.write("Could not automatically determine seasonality pattern")
    
    with tab2:
        # Plot residual component
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=decomposition['residual'].index,
            y=decomposition['residual'],
            name='Residual Component',
            line=dict(color='purple')
        ))
        
        fig.update_layout(
            title='Residual Component (Random Variation)',
            xaxis_title='Date',
            yaxis_title='Value',
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Check for randomness in residuals
        residuals = decomposition['residual'].dropna()
        
        # Calculate basic stats
        mean_residual = residuals.mean()
        std_residual = residuals.std()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Mean", f"{mean_residual:.4f}")
        with col2:
            st.metric("Standard Deviation", f"{std_residual:.4f}")
        with col3:
            # Check if mean is close to zero
            if abs(mean_residual) < 0.1 * std_residual:
                st.markdown("✅ Residuals appear random")
            else:
                st.markdown("⚠️ Residuals may contain patterns")
    
    # Autocorrelation and Partial Autocorrelation
    st.markdown("### Correlation Analysis")
    st.markdown("Autocorrelation (ACF) and Partial Autocorrelation (PACF) help identify AR and MA terms for ARIMA models")
    
    # Create figure with subplots
    fig = go.Figure()
    
    # Add ACF
    acf_values = st.session_state.analysis_results.get('acf')
    if acf_values is not None:
        # Convert to DataFrame for easier plotting
        acf_df = pd.DataFrame({'lag': range(len(acf_values)), 'acf': acf_values})
        
        fig.add_trace(go.Bar(
            x=acf_df['lag'],
            y=acf_df['acf'],
            name='ACF',
            marker_color='blue'
        ))
        
        # Add significance level lines
        significance_level = 1.96 / np.sqrt(len(st.session_state.forecaster.train_data))
        
        fig.add_shape(type="line",
            x0=0, y0=significance_level, x1=40, y1=significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.add_shape(type="line",
            x0=0, y0=-significance_level, x1=40, y1=-significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.update_layout(
            title='Autocorrelation Function (ACF)',
            xaxis_title='Lag',
            yaxis_title='Correlation',
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Add PACF
    fig = go.Figure()
    
    pacf_values = st.session_state.analysis_results.get('pacf')
    if pacf_values is not None:
        # Convert to DataFrame for easier plotting
        pacf_df = pd.DataFrame({'lag': range(len(pacf_values)), 'pacf': pacf_values})
        
        fig.add_trace(go.Bar(
            x=pacf_df['lag'],
            y=pacf_df['pacf'],
            name='PACF',
            marker_color='green'
        ))
        
        # Add significance level lines
        significance_level = 1.96 / np.sqrt(len(st.session_state.forecaster.train_data))
        
        fig.add_shape(type="line",
            x0=0, y0=significance_level, x1=40, y1=significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.add_shape(type="line",
            x0=0, y0=-significance_level, x1=40, y1=-significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.update_layout(
            title='Partial Autocorrelation Function (PACF)',
            xaxis_title='Lag',
            yaxis_title='Correlation',
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations for ARIMA parameters
    st.markdown("### Model Parameter Recommendations")
    
    # Get recommended parameters based on ACF and PACF
    significant_acf = []
    significant_pacf = []
    
    if acf_values is not None and pacf_values is not None:
        significance_level = 1.96 / np.sqrt(len(st.session_state.forecaster.train_data))
        
        # Find significant lags in ACF (after lag 0)
        for i in range(1, min(15, len(acf_values))):
            if abs(acf_values[i]) > significance_level:
                significant_acf.append(i)
        
        # Find significant lags in PACF (after lag 0)
        for i in range(1, min(15, len(pacf_values))):
            if abs(pacf_values[i]) > significance_level:
                significant_pacf.append(i)
        
        # Make recommendations
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**AR(p) Parameter**")
            
            if len(significant_pacf) > 0:
                p_recommendation = max(min(3, max(significant_pacf)), 1)
                st.write(f"Recommended p: {p_recommendation}")
                st.write(f"Based on {len(significant_pacf)} significant PACF lags")
            else:
                st.write("Recommended p: 1")
                st.write("No significant PACF lags found")
        
        with col2:
            st.markdown("**MA(q) Parameter**")
            
            if len(significant_acf) > 0:
                q_recommendation = max(min(3, max(significant_acf)), 1)
                st.write(f"Recommended q: {q_recommendation}")
                st.write(f"Based on {len(significant_acf)} significant ACF lags")
            else:
                st.write("Recommended q: 1")
                st.write("No significant ACF lags found")
        
        with col3:
            st.markdown("**Differencing (d)**")
            
            # Check if the series appears to be stationary
            if abs(acf_values[1]) < 0.5:
                st.write("Recommended d: 0")
                st.write("Series appears stationary")
            else:
                st.write("Recommended d: 1")
                st.write("Series appears non-stationary")
        
        # Make seasonal recommendations
        st.markdown("**Seasonal Parameters**")
        
        # Check for seasonal patterns
        seasonal_period = None
        for lag in range(4, min(40, len(acf_values))):
            if acf_values[lag] > significance_level * 1.5:
                seasonal_period = lag
                break
        
        if seasonal_period:
            st.write(f"Detected seasonal period: {seasonal_period}")
            st.write(f"Recommended SARIMA parameters: (p,d,q)×({p_recommendation},1,{q_recommendation})₍{seasonal_period}₎")
        else:
            st.write("No strong seasonal pattern detected in ACF.")
            st.write("Consider using regular ARIMA model.")


def model_training():
    st.markdown("<h2 class='sub-header'>Model Training</h2>", unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or st.session_state.forecaster.train_data is None:
        st.warning("Please load and preprocess data first before training models.")
        return
    
    # ARIMA model parameters
    st.markdown("### ARIMA Model Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        p = st.number_input("p (AR order)", min_value=0, max_value=5, value=1, step=1)
    with col2:
        d = st.number_input("d (Differencing)", min_value=0, max_value=2, value=1, step=1)
    with col3:
        q = st.number_input("q (MA order)", min_value=0, max_value=5, value=1, step=1)
    
    # SARIMA model parameters
    st.markdown("### SARIMA Model Parameters")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        P = st.number_input("P (Seasonal AR)", min_value=0, max_value=3, value=1, step=1)
    with col2:
        D = st.number_input("D (Seasonal Differencing)", min_value=0, max_value=2, value=0, step=1)
    with col3:
        Q = st.number_input("Q (Seasonal MA)", min_value=0, max_value=3, value=1, step=1)
    with col4:
        m = st.number_input("m (Seasonal Period)", min_value=2, max_value=52, value=12, step=1)
    
    # Exponential Smoothing parameters
    st.markdown("### Exponential Smoothing Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        trend_options = [("None", None), ("Additive", "add"), ("Multiplicative", "mul")]
        trend = st.selectbox(
            "Trend Type",
            options=trend_options,
            format_func=lambda x: x[0],
            index=1
        )[1]
    
    with col2:
        seasonal_options = [("None", None), ("Additive", "add"), ("Multiplicative", "mul")]
        seasonal = st.selectbox(
            "Seasonal Type",
            options=seasonal_options,
            format_func=lambda x: x[0],
            index=1
        )[1]
    
    with col3:
        seasonal_periods = st.number_input("Seasonal Periods", min_value=2, max_value=52, value=12, step=1)
    
    damped = st.checkbox("Damped Trend", value=False)
    
    # Train models button
    if st.button("Train Models"):
        with st.spinner("Training models... This may take a minute."):
            # Train ARIMA
            arima_success, arima_message = st.session_state.forecaster.train_arima_model(order=(p, d, q))
            
            if arima_success:
                st.success(arima_message)
            else:
                st.error(arima_message)
            
            # Train SARIMA
            sarima_success, sarima_message = st.session_state.forecaster.train_sarima_model(
                order=(p, d, q),
                seasonal_order=(P, D, Q, m)
            )
            
            if sarima_success:
                st.success(sarima_message)
            else:
                st.error(sarima_message)
            
            # Train Exponential Smoothing
            es_success, es_message = st.session_state.forecaster.train_exp_smoothing_model(
                seasonal_periods=seasonal_periods,
                trend=trend,
                seasonal=seasonal,
                damped=damped
            )
            
            if es_success:
                st.success(es_message)
            else:
                st.error(es_message)
            
            # Select best model
            if arima_success and sarima_success and es_success:
                best_success, best_message = st.session_state.forecaster.select_best_model(criterion='rmse')
                
                if best_success:
                    st.success(best_message)
                    st.session_state.models_trained = True
                else:
                    st.error(best_message)
            
            # Display model comparison
            if st.session_state.models_trained:
                success, metrics_df = st.session_state.forecaster.get_evaluation_metrics()
                
                if success:
                    st.markdown("### Model Comparison")
                    st.dataframe(metrics_df.style.highlight_min(axis=0), use_container_width=True)
                    
                    # Create bar chart for model comparison
                    fig = go.Figure()
                    
                    # Add trace for each metric
                    metrics = ['RMSE', 'MAPE (%)']
                    for metric in metrics:
                        fig.add_trace(go.Bar(
                            x=metrics_df.index,
                            y=metrics_df[metric],
                            name=metric
                        ))
                    
                    fig.update_layout(
                        title='Model Performance Comparison',
                        xaxis_title='Model',
                        yaxis_title='Value',
                        barmode='group',
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error(metrics_df)  # In this case, metrics_df contains error message


def model_evaluation():
    st.markdown("<h2 class='sub-header'>Model Evaluation</h2>", unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("Please train models first before evaluating.")
        return
    
    # Model selection
    model_options = list(st.session_state.forecaster.models.keys())
    selected_model = st.selectbox(
        "Select Model to Evaluate",
        options=model_options,
        index=model_options.index(st.session_state.forecaster.best_model) if st.session_state.forecaster.best_model in model_options else 0
    )
    
    # Get forecast data for selected model
    forecasts = st.session_state.forecaster.forecasts.get(selected_model)
    
    if forecasts is not None:
        # Create dataframe with actual and predicted values
        evaluation_df = pd.DataFrame({
            'Actual': st.session_state.forecaster.test_data['consumption'],
            'Predicted': forecasts['predicted']
        })
        
        # Calculate error
        evaluation_df['Error'] = evaluation_df['Actual'] - evaluation_df['Predicted']
        evaluation_df['Abs Error'] = abs(evaluation_df['Error'])
        evaluation_df['Pct Error'] = abs(evaluation_df['Error'] / evaluation_df['Actual']) * 100
        
        # Display actual vs predicted plot
        st.markdown("### Actual vs Predicted Values")
        
        fig = go.Figure()
        
        # Add actual values
        fig.add_trace(go.Scatter(
            x=evaluation_df.index,
            y=evaluation_df['Actual'],
            name='Actual',
            line=dict(color='blue')
        ))
        
        # Add predicted values
        fig.add_trace(go.Scatter(
            x=evaluation_df.index,
            y=evaluation_df['Predicted'],
            name='Predicted',
            line=dict(color='red')
        ))
        
        fig.update_layout(
            title=f'{selected_model} Model: Actual vs Predicted',
            xaxis_title='Date',
            yaxis_title='Energy Consumption',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display error analysis
        st.markdown("### Error Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        # Get metrics for selected model
        metrics = st.session_state.forecaster.results[selected_model]
        
        with col1:
            st.metric("MAE", f"{metrics['mae']:.2f}")
        with col2:
            st.metric("MSE", f"{metrics['mse']:.2f}")
        with col3:
            st.metric("RMSE", f"{metrics['rmse']:.2f}")
        with col4:
            st.metric("MAPE", f"{metrics['mape']:.2f}%")
        
        # Plot error distribution
        st.markdown("### Error Distribution")
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=evaluation_df['Error'],
            nbinsx=20,
            marker_color='blue'
        ))
        
        fig.update_layout(
            title='Error Distribution',
            xaxis_title='Error',
            yaxis_title='Frequency',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Plot error over time
        st.markdown("### Error Over Time")
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=evaluation_df.index,
            y=evaluation_df['Error'],
            mode='lines',
            name='Error',
            line=dict(color='red')
        ))
        
        # Add zero line
        fig.add_shape(type="line",
            x0=evaluation_df.index[0], y0=0, 
            x1=evaluation_df.index[-1], y1=0,
            line=dict(color="black", width=1, dash="dash"),
        )
        
        fig.update_layout(
            title='Error Over Time',
            xaxis_title='Date',
            yaxis_title='Error',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display residual autocorrelation
        st.markdown("### Residual Autocorrelation")
        st.markdown("If residuals show significant autocorrelation, the model may not be capturing all patterns")
        
        # Calculate ACF of residuals
        from statsmodels.graphics.tsaplots import acf
        residual_acf = acf(evaluation_df['Error'].dropna(), nlags=40)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=list(range(len(residual_acf))),
            y=residual_acf,
            name='ACF',
            marker_color='blue'
        ))
        
        # Add significance level lines
        significance_level = 1.96 / np.sqrt(len(evaluation_df))
        
        fig.add_shape(type="line",
            x0=0, y0=significance_level, x1=40, y1=significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.add_shape(type="line",
            x0=0, y0=-significance_level, x1=40, y1=-significance_level,
            line=dict(color="red", width=1, dash="dash"),
        )
        
        fig.update_layout(
            title='Residual Autocorrelation Function',
            xaxis_title='Lag',
            yaxis_title='Correlation',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Check if residuals are white noise
        significant_acf = sum(1 for i in range(1, len(residual_acf)) if abs(residual_acf[i]) > significance_level)
        
        if significant_acf <= 2:
            st.success("Residuals appear to be white noise (good model fit)")
        else:
            st.warning(f"Residuals show autocorrelation at {significant_acf} lags (model may not capture all patterns)")


def future_forecasting():
    st.markdown("<h2 class='sub-header'>Future Forecasting</h2>", unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("Please train models first before generating forecasts.")
        return
    
    # Forecast settings
    st.markdown("### Forecast Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        forecast_periods = st.slider(
            "Forecast Horizon (periods)",
            min_value=1,
            max_value=365,
            value=30,
            step=1
        )
    
    with col2:
        # Display info about the best model
        best_model = st.session_state.forecaster.best_model
        st.markdown(f"**Using model:** {best_model}")
        
        metrics = st.session_state.forecaster.results[best_model]
        st.markdown(f"**Model RMSE:** {metrics['rmse']:.2f}")
        st.markdown(f"**Model MAPE:** {metrics['mape']:.2f}%")
    
    # Generate forecast button
    if st.button("Generate Forecast"):
        with st.spinner("Generating future forecast..."):
            success, future_forecast = st.session_state.forecaster.generate_future_forecast(periods=forecast_periods)
            
            if success:
                st.session_state.future_forecast = future_forecast
                st.success(f"Successfully generated {forecast_periods} period forecast")
            else:
                st.error(future_forecast)  # In this case, future_forecast contains error message
    
    # Display forecast if available
    if st.session_state.future_forecast is not None:
        st.markdown("### Future Forecast")
        
        # Get historical data
        historical = st.session_state.forecaster.data
        
        # Get forecast data
        forecast = st.session_state.future_forecast
        
        # Create figure
        fig = go.Figure()
        
        # Add historical data
        fig.add_trace(go.Scatter(
            x=historical.index,
            y=historical['consumption'],
            name='Historical Data',
            line=dict(color='blue')
        ))
        
        # Add forecast
        fig.add_trace(go.Scatter(
            x=forecast.index,
            y=forecast['forecasted_consumption'],
            name='Forecast',
            line=dict(color='red')
        ))
        
        # Add vertical line at forecast start
        fig.add_shape(type="line",
            x0=historical.index[-1], y0=0, 
            x1=historical.index[-1], y1=historical['consumption'].max() * 1.1,
            line=dict(color="black", width=1, dash="dash"),
        )
        
        fig.update_layout(
            title='Energy Consumption Forecast',
            xaxis_title='Date',
            yaxis_title='Energy Consumption',
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display forecast statistics
        st.markdown("### Forecast Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Min Consumption", 
                f"{forecast['forecasted_consumption'].min():.2f}",
                f"{(forecast['forecasted_consumption'].min() - historical['consumption'].mean()) / historical['consumption'].mean() * 100:.1f}%"
            )
        
        with col2:
            st.metric(
                "Max Consumption", 
                f"{forecast['forecasted_consumption'].max():.2f}",
                f"{(forecast['forecasted_consumption'].max() - historical['consumption'].mean()) / historical['consumption'].mean() * 100:.1f}%"
            )
        
        with col3:
            st.metric(
                "Mean Consumption", 
                f"{forecast['forecasted_consumption'].mean():.2f}",
                f"{(forecast['forecasted_consumption'].mean() - historical['consumption'].mean()) / historical['consumption'].mean() * 100:.1f}%"
            )
        
        with col4:
            st.metric(
                "Forecast Range", 
                f"{forecast['forecasted_consumption'].max() - forecast['forecasted_consumption'].min():.2f}"
            )
        
        # Display forecast data table
        st.markdown("### Forecast Data")
        
        # Format the forecast dataframe for display
        display_forecast = forecast.copy()
        display_forecast.index = display_forecast.index.strftime('%Y-%m-%d %H:%M:%S')
        display_forecast = display_forecast.rename(columns={'forecasted_consumption': 'Forecasted Consumption'})
        
        st.dataframe(display_forecast, use_container_width=True)
        
        # Download forecast as CSV
        csv = forecast.to_csv()
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="energy_forecast.csv">Download forecast as CSV</a>'
        st.markdown(href, unsafe_allow_html=True)
        
        # Add forecast interpretation
        st.markdown("### Forecast Interpretation")
        
        # Calculate expected trends and patterns
        current_mean = historical.iloc[-30:]['consumption'].mean() if len(historical) >= 30 else historical['consumption'].mean()
        forecast_mean = forecast['forecasted_consumption'].mean()
        
        percent_change = (forecast_mean - current_mean) / current_mean * 100
        
        if percent_change > 5:
            st.markdown(f"🔼 The forecast shows an expected **increase of {percent_change:.1f}%** in energy consumption.")
        elif percent_change < -5:
            st.markdown(f"🔽 The forecast shows an expected **decrease of {abs(percent_change):.1f}%** in energy consumption.")
        else:
            st.markdown(f"➡️ The forecast shows a **relatively stable** energy consumption pattern (change of {percent_change:.1f}%).")
        
        # Detect any seasonality in the forecast
        try:
            from scipy import signal
            
            # Try to detect cycles in the forecast
            if len(forecast) >= 7:
                forecasted_values = forecast['forecasted_consumption'].values
                peaks, _ = signal.find_peaks(forecasted_values, distance=3)
                
                if len(peaks) >= 2:
                    avg_period = np.mean(np.diff(peaks))
                    
                    if 6.5 <= avg_period <= 7.5:
                        st.markdown("🔄 The forecast shows a **weekly pattern** in energy consumption.")
                    elif 29 <= avg_period <= 31:
                        st.markdown("🔄 The forecast shows a **monthly pattern** in energy consumption.")
                    elif avg_period > 0:
                        st.markdown(f"🔄 The forecast shows a **cyclical pattern** approximately every {avg_period:.1f} periods.")
        except:
            pass  # If pattern detection fails, just skip it
        
        # Check for significant points - FIX: Add error handling for NaT values
        try:
            # Find indices of max and min values, skipping NaN values
            forecast_values = forecast['forecasted_consumption'].dropna()
    
            if not forecast_values.empty:
                max_point = forecast_values.idxmax()
                min_point = forecast_values.idxmin()
                
                # Additional check for valid values
                if (pd.notna(max_point) and pd.notna(min_point) and 
                    pd.notna(forecast.loc[max_point, 'forecasted_consumption']) and 
                    pd.notna(forecast.loc[min_point, 'forecasted_consumption'])):
                    
                    st.markdown(f"📈 **Highest expected consumption:** {forecast.loc[max_point, 'forecasted_consumption']:.2f} on {max_point.strftime('%Y-%m-%d')}")
                    st.markdown(f"📉 **Lowest expected consumption:** {forecast.loc[min_point, 'forecasted_consumption']:.2f} on {min_point.strftime('%Y-%m-%d')}")
                else:
                    st.warning("Cannot determine precise highest/lowest points due to invalid forecast values.")
            else:
                st.warning("Cannot determine highest/lowest points - insufficient valid forecast data.")
        except Exception as e:
            st.warning(f"Could not determine peak values in the forecast: {str(e)}")

        # Fix the percentage calculation to avoid NaN values
        try:
            current_mean = historical.iloc[-30:]['consumption'].mean() if len(historical) >= 30 else historical['consumption'].mean()
            forecast_mean = forecast['forecasted_consumption'].mean()
            
            if pd.notna(current_mean) and pd.notna(forecast_mean) and current_mean != 0:
                percent_change = (forecast_mean - current_mean) / current_mean * 100
                
                if percent_change > 5:
                    st.markdown(f"🔼 The forecast shows an expected **increase of {percent_change:.1f}%** in energy consumption.")
                elif percent_change < -5:
                    st.markdown(f"🔽 The forecast shows an expected **decrease of {abs(percent_change):.1f}%** in energy consumption.")
                else:
                    st.markdown(f"➡️ The forecast shows a **relatively stable** energy consumption pattern (change of {percent_change:.1f}%).")
            else:
                st.markdown("➡️ The forecast shows a **relatively stable** energy consumption pattern.")
        except Exception as e:
            st.markdown("➡️ The forecast shows a **relatively stable** energy consumption pattern.")


if __name__ == "__main__":
    main()