import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

class EnergyForecaster:
    """
    A class for forecasting energy consumption using various time series models.
    """
    
    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.models = {
            'ARIMA': None,
            'SARIMA': None,
            'Exponential Smoothing': None
        }
        self.results = {}
        self.best_model = None
        self.forecasts = {}
        
    def load_data(self, file_path, date_column='timestamp', target_column='consumption'):
        """
        Load and prepare energy consumption data from CSV file.
        
        Parameters:
        file_path (str): Path to the CSV file
        date_column (str): Name of the date/time column
        target_column (str): Name of the energy consumption column
        """
        try:
            # Load data
            if file_path is None:
                return True, "Example data will be used"
                
            self.data = pd.read_csv(file_path)
            
            # Convert date column to datetime
            self.data[date_column] = pd.to_datetime(self.data[date_column])
            
            # Set date as index
            self.data = self.data.set_index(date_column)
            
            # Ensure target column exists
            if target_column not in self.data.columns:
                raise ValueError(f"Target column '{target_column}' not found in the data")
            
            # Extract target variable
            self.data = self.data[[target_column]].rename(columns={target_column: 'consumption'})
            
            # Sort by date
            self.data = self.data.sort_index()
            
            return True, "Data loaded successfully"
        except Exception as e:
            return False, f"Error loading data: {str(e)}"
    
    def preprocess_data(self, resample_freq=None, fill_method='linear'):
        """
        Preprocess the energy consumption data.
        
        Parameters:
        resample_freq (str): Frequency to resample data (e.g., 'D' for daily, 'H' for hourly)
        fill_method (str): Method to fill missing values ('linear', 'ffill', 'bfill', 'mean')
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Please load data first.")
            
            # Resample data if specified
            if resample_freq:
                self.data = self.data.resample(resample_freq).mean()
            
            # Check for missing values
            missing_values = self.data.isna().sum().sum()
            
            # Fill missing values
            if missing_values > 0:
                if fill_method == 'linear':
                    self.data = self.data.interpolate(method='linear')
                elif fill_method == 'ffill':
                    self.data = self.data.fillna(method='ffill')
                elif fill_method == 'bfill':
                    self.data = self.data.fillna(method='bfill')
                elif fill_method == 'mean':
                    self.data = self.data.fillna(self.data.mean())
            
            return True, f"Data preprocessed successfully. Handled {missing_values} missing values."
        except Exception as e:
            return False, f"Error preprocessing data: {str(e)}"
    
    def split_data(self, test_size=0.2):
        """
        Split data into training and testing sets.
        
        Parameters:
        test_size (float): Proportion of data to use for testing (0.0 to 1.0)
        """
        try:
            if self.data is None:
                raise ValueError("No data loaded. Please load data first.")
            
            # Calculate split point
            split_idx = int(len(self.data) * (1 - test_size))
            
            # Split data
            self.train_data = self.data.iloc[:split_idx].copy()
            self.test_data = self.data.iloc[split_idx:].copy()
            
            return True, f"Data split into {len(self.train_data)} training samples and {len(self.test_data)} testing samples."
        except Exception as e:
            return False, f"Error splitting data: {str(e)}"
    
    def analyze_time_series(self):
        """
        Analyze time series data to identify patterns, trends, and seasonality.
        Returns visualization data for the Streamlit app.
        """
        if self.train_data is None:
            raise ValueError("No training data available. Please split data first.")
        
        analysis_results = {}
        
        # Perform seasonal decomposition
        try:
            # Identify appropriate seasonal period
            index_freq = pd.infer_freq(self.train_data.index)
            if index_freq in ['D', 'B']:  # Daily or Business daily
                seasonal_period = 7  # Weekly seasonality
            elif index_freq in ['H']:  # Hourly
                seasonal_period = 24  # Daily seasonality
            elif index_freq in ['M', 'MS', 'BM', 'BMS']:  # Monthly
                seasonal_period = 12  # Yearly seasonality
            else:
                # Default to 12 if frequency can't be determined
                seasonal_period = 12
            
            decomposition = seasonal_decompose(self.train_data['consumption'], 
                                              model='additive', 
                                              period=seasonal_period)
            
            # Store components for plotting
            analysis_results['decomposition'] = {
                'trend': decomposition.trend,
                'seasonal': decomposition.seasonal,
                'residual': decomposition.resid,
                'observed': decomposition.observed
            }
            
            # Calculate ACF and PACF - FIX: Remove return_figs and display parameters
            from statsmodels.tsa.stattools import acf, pacf

            # Calculate ACF and PACF directly using statsmodels functions
            acf_values = acf(self.train_data['consumption'].dropna(), nlags=40, fft=True)
            pacf_values = pacf(self.train_data['consumption'].dropna(), nlags=40)

            # No need to extract from plot objects
            analysis_results['acf'] = acf_values
            analysis_results['pacf'] = pacf_values

            # Close any open figures
            plt.close('all')
            
            
            analysis_results['acf'] = acf_values
            analysis_results['pacf'] = pacf_values
            
            # Calculate basic statistics
            analysis_results['stats'] = {
                'mean': self.train_data['consumption'].mean(),
                'std': self.train_data['consumption'].std(),
                'min': self.train_data['consumption'].min(),
                'max': self.train_data['consumption'].max(),
                'median': self.train_data['consumption'].median()
            }
            
            return True, analysis_results
        except Exception as e:
            return False, f"Error analyzing time series: {str(e)}"
    
    def train_arima_model(self, order=(1, 1, 1)):
        """
        Train an ARIMA model on the data.
        
        Parameters:
        order (tuple): ARIMA order parameters (p, d, q)
        """
        try:
            if self.train_data is None:
                raise ValueError("No training data available. Please split data first.")
            
            # Train ARIMA model
            model = ARIMA(self.train_data['consumption'], order=order)
            self.models['ARIMA'] = model.fit()
            
            # Generate in-sample predictions
            in_sample_predictions = self.models['ARIMA'].predict(start=0, end=len(self.train_data)-1)
            
            # Generate out-of-sample forecasts
            forecast_steps = len(self.test_data)
            forecasts = self.models['ARIMA'].forecast(steps=forecast_steps)
            
            # Store results
            self.forecasts['ARIMA'] = pd.DataFrame({
                'predicted': forecasts
            }, index=self.test_data.index)
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], forecasts)
            mse = mean_squared_error(self.test_data['consumption'], forecasts)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(self.test_data['consumption'], forecasts) * 100
            
            self.results['ARIMA'] = {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'in_sample': in_sample_predictions,
                'order': order
            }
            
            return True, f"ARIMA model trained successfully. RMSE: {rmse:.2f}, MAPE: {mape:.2f}%"
        except Exception as e:
            return False, f"Error training ARIMA model: {str(e)}"
    
    def train_sarima_model(self, order=(1, 1, 1), seasonal_order=(1, 0, 1, 12)):
        """
        Train a SARIMA model on the data.
        
        Parameters:
        order (tuple): ARIMA order parameters (p, d, q)
        seasonal_order (tuple): Seasonal order parameters (P, D, Q, s)
        """
        try:
            if self.train_data is None:
                raise ValueError("No training data available. Please split data first.")
            
            # Train SARIMA model
            model = SARIMAX(self.train_data['consumption'], 
                          order=order, 
                          seasonal_order=seasonal_order)
            self.models['SARIMA'] = model.fit(disp=False)
            
            # Generate in-sample predictions
            in_sample_predictions = self.models['SARIMA'].predict(start=0, end=len(self.train_data)-1)
            
            # Generate out-of-sample forecasts
            forecast_steps = len(self.test_data)
            forecasts = self.models['SARIMA'].forecast(steps=forecast_steps)
            
            # Store results
            self.forecasts['SARIMA'] = pd.DataFrame({
                'predicted': forecasts
            }, index=self.test_data.index)
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], forecasts)
            mse = mean_squared_error(self.test_data['consumption'], forecasts)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(self.test_data['consumption'], forecasts) * 100
            
            self.results['SARIMA'] = {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'in_sample': in_sample_predictions,
                'order': order,
                'seasonal_order': seasonal_order
            }
            
            return True, f"SARIMA model trained successfully. RMSE: {rmse:.2f}, MAPE: {mape:.2f}%"
        except Exception as e:
            return False, f"Error training SARIMA model: {str(e)}"
    
    def train_exp_smoothing_model(self, seasonal_periods=12, trend='add', seasonal='add', damped=False):
        """
        Train an Exponential Smoothing model on the data.
        
        Parameters:
        seasonal_periods (int): Number of periods in a season
        trend (str): Type of trend component ('add', 'mul', None)
        seasonal (str): Type of seasonal component ('add', 'mul', None)
        damped (bool): Whether to use a damped trend
        """
        try:
            if self.train_data is None:
                raise ValueError("No training data available. Please split data first.")
            
            # Train Exponential Smoothing model
            model = ExponentialSmoothing(
                self.train_data['consumption'],
                seasonal_periods=seasonal_periods,
                trend=trend,
                seasonal=seasonal,
                damped=damped
            )
            self.models['Exponential Smoothing'] = model.fit(optimized=True)
            
            # Generate in-sample predictions
            in_sample_predictions = self.models['Exponential Smoothing'].fittedvalues
            
            # Generate out-of-sample forecasts
            forecast_steps = len(self.test_data)
            forecasts = self.models['Exponential Smoothing'].forecast(steps=forecast_steps)
            
            # Store results
            self.forecasts['Exponential Smoothing'] = pd.DataFrame({
                'predicted': forecasts
            }, index=self.test_data.index)
            
            # Calculate metrics
            mae = mean_absolute_error(self.test_data['consumption'], forecasts)
            mse = mean_squared_error(self.test_data['consumption'], forecasts)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(self.test_data['consumption'], forecasts) * 100
            
            self.results['Exponential Smoothing'] = {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'in_sample': in_sample_predictions,
                'params': {
                    'seasonal_periods': seasonal_periods,
                    'trend': trend,
                    'seasonal': seasonal,
                    'damped': damped
                }
            }
            
            return True, f"Exponential Smoothing model trained successfully. RMSE: {rmse:.2f}, MAPE: {mape:.2f}%"
        except Exception as e:
            return False, f"Error training Exponential Smoothing model: {str(e)}"
    
    def select_best_model(self, criterion='rmse'):
        """
        Select the best performing model based on chosen criterion.
        
        Parameters:
        criterion (str): Metric to use for selection ('rmse', 'mae', or 'mape')
        """
        try:
            if not self.results:
                raise ValueError("No model results available. Please train models first.")
            
            # Extract performance metrics for each model
            metrics = {}
            for model_name, result in self.results.items():
                metrics[model_name] = result[criterion.lower()]
            
            # Select best model (lowest metric value)
            if criterion.lower() in ['rmse', 'mae', 'mse', 'mape']:
                self.best_model = min(metrics, key=metrics.get)
            else:
                raise ValueError(f"Invalid criterion: {criterion}. Use 'rmse', 'mae', or 'mape'.")
            
            return True, f"Best model selected: {self.best_model} with {criterion} of {metrics[self.best_model]:.2f}"
        except Exception as e:
            return False, f"Error selecting best model: {str(e)}"
    
    def generate_future_forecast(self, periods=30):
        """
        Generate future forecasts using the best model or a specified model.
        
        Parameters:
        periods (int): Number of periods to forecast
        
        Returns:
        DataFrame: Forecasted values
        """
        try:
            if self.best_model is None:
                raise ValueError("No best model selected. Please select best model first.")
            
            # Use the best model for forecasting
            model = self.models[self.best_model]
            
            # Generate forecast from the end of test data
            last_date = self.test_data.index[-1]
            
            # Create forecast index
            if isinstance(last_date, pd.Timestamp):
                # Infer frequency from data
                freq = pd.infer_freq(self.data.index)
                if freq is None:
                    # Try to determine frequency from consecutive indices
                    try:
                        freq = pd.infer_freq(self.data.index[-5:])
                    except:
                        # Default to daily if frequency can't be determined
                        freq = 'D'
                
                forecast_index = pd.date_range(start=last_date, periods=periods+1, freq=freq)[1:]
            else:
                forecast_index = np.arange(last_date + 1, last_date + periods + 1)
            
            # Generate forecasts
            if self.best_model == 'ARIMA' or self.best_model == 'SARIMA':
                forecasts = model.forecast(steps=periods)
            else:  # Exponential Smoothing
                forecasts = model.forecast(periods)
            
            # Ensure forecasts are not None or NaN
            if isinstance(forecasts, pd.Series):
                forecasts = forecasts.fillna(method='ffill')  # Fill forward any NaN values
                if forecasts.isna().all():  # If all values are still NaN
                    forecasts = pd.Series([self.train_data['consumption'].mean()] * len(forecast_index), index=forecast_index)
            else:
                # Convert to pandas Series if it's not already
                forecasts = pd.Series(forecasts, index=forecast_index).fillna(method='ffill')
                if forecasts.isna().all():  # If all values are still NaN
                    forecasts = pd.Series([self.train_data['consumption'].mean()] * len(forecast_index), index=forecast_index)
            
            # Create DataFrame with non-null values
            future_forecasts = pd.DataFrame({
                'forecasted_consumption': forecasts
            })
            
            # Debug output
            print(f"Generated {len(forecasts)} forecast values with {forecasts.isna().sum()} NaN values")
            
            return True, future_forecasts
        except Exception as e:
            # Print detailed debug information
            import traceback
            print(f"Error in generate_future_forecast: {str(e)}")
            print(traceback.format_exc())
            return False, f"Error generating future forecast: {str(e)}"
    
    def get_model_summary(self, model_name=None):
        """
        Get summary of a specific model or the best model.
        
        Parameters:
        model_name (str, optional): Name of model to summarize. If None, uses best_model.
        
        Returns:
        str: Model summary
        """
        try:
            if model_name is None:
                if self.best_model is None:
                    raise ValueError("No best model selected. Please select best model first.")
                model_name = self.best_model
            
            if model_name not in self.models:
                raise ValueError(f"Model '{model_name}' not found.")
            
            model = self.models[model_name]
            summary = model.summary()
            
            return True, summary
        except Exception as e:
            return False, f"Error getting model summary: {str(e)}"
    
    def get_evaluation_metrics(self):
        """
        Get evaluation metrics for all trained models.
        
        Returns:
        DataFrame: Comparison of model performance metrics
        """
        try:
            if not self.results:
                raise ValueError("No model results available. Please train models first.")
            
            # Extract metrics for each model
            metrics = {}
            for model_name, result in self.results.items():
                metrics[model_name] = {
                    'MAE': result['mae'],
                    'MSE': result['mse'],
                    'RMSE': result['rmse'],
                    'MAPE (%)': result['mape']
                }
            
            # Convert to DataFrame
            metrics_df = pd.DataFrame(metrics).T
            
            return True, metrics_df
        except Exception as e:
            return False, f"Error getting evaluation metrics: {str(e)}"