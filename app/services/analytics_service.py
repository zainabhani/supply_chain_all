# app/services/analytics_service.py
"""
Analytics Service for Data Analysis and Visualization
Provides statistical analysis, correlation detection, outlier identification, and visualization generation
"""

import logging
import json
import base64
import io
from typing import Dict, Any, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

# Try to import visualization libraries (optional dependencies)
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.utils import PlotlyJSONEncoder
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    go = None
    px = None

logger = logging.getLogger(__name__)


class AnalyticsService:
    """
    Service for performing data analytics, statistical analysis, and visualization
    """
    
    def __init__(self, visualization_backend: str = 'plotly'):
        """
        Initialize Analytics Service
        
        Args:
            visualization_backend: 'plotly' or 'matplotlib' (default: 'plotly')
        """
        self.visualization_backend = visualization_backend.lower()
        
        # Validate backend availability
        if self.visualization_backend == 'plotly' and not HAS_PLOTLY:
            logger.warning("Plotly not available, falling back to matplotlib")
            self.visualization_backend = 'matplotlib'
        
        if self.visualization_backend == 'matplotlib' and not HAS_MATPLOTLIB:
            logger.warning("Matplotlib not available, visualization will be disabled")
            self.visualization_backend = None
        
        logger.info(f"✅ Analytics Service initialized with backend: {self.visualization_backend}")
    
    def calculate_basic_stats(
        self, 
        data: Union[pd.DataFrame, pd.Series, List[float], np.ndarray],
        columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Calculate basic statistical measures for DataFrame columns
        
        Args:
            data: Input data (DataFrame, Series, list, or numpy array)
            columns: Optional list of column names to analyze (if data is DataFrame)
            
        Returns:
            Dictionary with success flag and statistics per column (JSON-serializable)
            Format: {"success": True, "statistics": {col_name: {mean, median, std, min, max}}}
        """
        try:
            # Handle DataFrame case
            if isinstance(data, pd.DataFrame):
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                
                if len(numeric_cols) == 0:
                    return {
                        'success': False,
                        'error': 'No numeric columns found in DataFrame'
                    }
                
                # Filter to requested columns if provided
                if columns:
                    numeric_cols = [col for col in numeric_cols if col in columns]
                    if len(numeric_cols) == 0:
                        return {
                            'success': False,
                            'error': f'None of the requested columns {columns} are numeric'
                        }
                
                # Calculate stats for each numeric column
                statistics = {}
                for col in numeric_cols:
                    series_clean = data[col].dropna()
                    
                    if len(series_clean) == 0:
                        continue
                    
                    statistics[col] = {
                        'mean': float(series_clean.mean()),
                        'median': float(series_clean.median()),
                        'std': float(series_clean.std()),
                        'min': float(series_clean.min()),
                        'max': float(series_clean.max()),
                        'count': int(len(series_clean))
                    }
                
                if not statistics:
                    return {
                        'success': False,
                        'error': 'No valid data points after removing NaN values'
                    }
                
                logger.info(f"✅ Calculated basic stats for {len(statistics)} columns")
                return {
                    'success': True,
                    'statistics': statistics
                }
            
            # Handle Series/list/array case (single column)
            elif isinstance(data, (list, np.ndarray, pd.Series)):
                if isinstance(data, pd.Series):
                    series = data
                else:
                    series = pd.Series(data)
                
                series_clean = series.dropna()
                
                if len(series_clean) == 0:
                    return {
                        'success': False,
                        'error': 'No valid data points after removing NaN values'
                    }
                
                col_name = series.name if hasattr(series, 'name') and series.name else 'value'
                statistics = {
                    col_name: {
                        'mean': float(series_clean.mean()),
                        'median': float(series_clean.median()),
                        'std': float(series_clean.std()),
                        'min': float(series_clean.min()),
                        'max': float(series_clean.max()),
                        'count': int(len(series_clean))
                    }
                }
                
                logger.info(f"✅ Calculated basic stats for {col_name}: {len(series_clean)} points")
                return {
                    'success': True,
                    'statistics': statistics
                }
            else:
                return {
                    'success': False,
                    'error': f'Unsupported data type: {type(data)}'
                }
            
        except Exception as e:
            logger.error(f"❌ Error calculating basic stats: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def calculate_correlation(
        self,
        data: pd.DataFrame,
        method: str = 'pearson',
        columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Calculate correlation matrix between numeric columns
        
        Args:
            data: DataFrame with numeric columns
            method: Correlation method ('pearson', 'kendall', 'spearman')
            columns: Optional list of specific columns to correlate
            
        Returns:
            Dictionary with correlation matrix and summary (JSON-serializable)
        """
        try:
            if not isinstance(data, pd.DataFrame):
                raise ValueError("Data must be a pandas DataFrame")
            
            # Select numeric columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if len(numeric_data.columns) < 2:
                return {
                    'error': 'Need at least 2 numeric columns for correlation analysis',
                    'correlation_matrix': {},
                    'summary': {}
                }
            
            # Filter to specific columns if provided
            if columns:
                available_cols = [col for col in columns if col in numeric_data.columns]
                if len(available_cols) < 2:
                    return {
                        'error': f'Less than 2 specified columns found. Available: {list(numeric_data.columns)}',
                        'correlation_matrix': {},
                        'summary': {}
                    }
                numeric_data = numeric_data[available_cols]
            
            # Calculate correlation matrix
            corr_matrix = numeric_data.corr(method=method)
            
            # Convert to JSON-serializable format
            corr_dict = {}
            for col1 in corr_matrix.columns:
                corr_dict[col1] = {}
                for col2 in corr_matrix.columns:
                    corr_dict[col1][col2] = float(corr_matrix.loc[col1, col2])
            
            # Find strong correlations (|r| > 0.7)
            strong_correlations = []
            for col1 in corr_matrix.columns:
                for col2 in corr_matrix.columns:
                    if col1 < col2:  # Avoid duplicates
                        corr_value = corr_matrix.loc[col1, col2]
                        if abs(corr_value) > 0.7:
                            strong_correlations.append({
                                'column1': col1,
                                'column2': col2,
                                'correlation': float(corr_value),
                                'strength': 'strong' if abs(corr_value) > 0.9 else 'moderate'
                            })
            
            # Sort by absolute correlation
            strong_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
            
            result = {
                'success': True,
                'method': method,
                'columns': list(corr_matrix.columns),
                'correlation_matrix': corr_dict,
                'summary': {
                    'total_pairs': len(strong_correlations),
                    'strong_correlations': strong_correlations[:10]  # Top 10
                }
            }
            
            logger.info(f"✅ Calculated {method} correlation for {len(corr_matrix.columns)} columns")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error calculating correlation: {e}")
            return {
                'success': False,
                'error': str(e),
                'correlation_matrix': {},
                'summary': {}
            }
    
    def detect_outliers(
        self,
        data: Union[pd.DataFrame, pd.Series, List[float], np.ndarray],
        column: Optional[str] = None,
        method: str = 'iqr',
        threshold: float = 1.5
    ) -> Dict[str, Any]:
        """
        Detect outliers in data using various methods
        
        Args:
            data: Input data
            column: Optional column name if data is DataFrame
            method: Detection method ('iqr', 'zscore', 'isolation_forest')
            threshold: Threshold for outlier detection (default: 1.5 for IQR)
            
        Returns:
            Dictionary with outlier information (JSON-serializable)
        """
        try:
            # Convert to Series if needed
            if isinstance(data, pd.DataFrame):
                if column is None:
                    numeric_cols = data.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) == 0:
                        raise ValueError("No numeric columns found")
                    series = data[numeric_cols[0]]
                    column = numeric_cols[0]
                else:
                    series = data[column]
            elif isinstance(data, (list, np.ndarray)):
                series = pd.Series(data)
            elif isinstance(data, pd.Series):
                series = data
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")
            
            series_clean = series.dropna()
            
            if len(series_clean) == 0:
                return {
                    'error': 'No valid data points',
                    'outlier_count': 0,
                    'outlier_indices': [],
                    'outlier_values': []
                }
            
            outliers_mask = None
            
            if method == 'iqr':
                # Interquartile Range method
                Q1 = series_clean.quantile(0.25)
                Q3 = series_clean.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outliers_mask = (series_clean < lower_bound) | (series_clean > upper_bound)
                
                method_params = {
                    'Q1': float(Q1),
                    'Q3': float(Q3),
                    'IQR': float(IQR),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound),
                    'threshold': threshold
                }
                
            elif method == 'zscore':
                # Z-score method
                mean = series_clean.mean()
                std = series_clean.std()
                
                if std == 0:
                    return {
                        'error': 'Standard deviation is zero, cannot calculate z-scores',
                        'outlier_count': 0,
                        'outlier_indices': [],
                        'outlier_values': []
                    }
                
                z_scores = np.abs((series_clean - mean) / std)
                outliers_mask = z_scores > threshold
                
                method_params = {
                    'mean': float(mean),
                    'std': float(std),
                    'threshold': threshold
                }
                
            elif method == 'isolation_forest':
                # Isolation Forest method (requires scikit-learn)
                try:
                    from sklearn.ensemble import IsolationForest
                    
                    # Reshape for sklearn
                    X = series_clean.values.reshape(-1, 1)
                    
                    # Fit isolation forest
                    iso_forest = IsolationForest(contamination=0.1, random_state=42)
                    outlier_labels = iso_forest.fit_predict(X)
                    
                    # -1 indicates outliers
                    outliers_mask = pd.Series(outlier_labels == -1, index=series_clean.index)
                    
                    method_params = {
                        'contamination': 0.1,
                        'method': 'isolation_forest'
                    }
                except ImportError:
                    logger.warning("scikit-learn not available, falling back to IQR method")
                    return self.detect_outliers(data, column, method='iqr', threshold=threshold)
            else:
                raise ValueError(f"Unknown method: {method}. Use 'iqr', 'zscore', or 'isolation_forest'")
            
            # Extract outlier information
            outlier_indices = series_clean[outliers_mask].index.tolist()
            outlier_values = series_clean[outliers_mask].tolist()
            
            # Convert indices to integers if possible
            try:
                outlier_indices = [int(idx) if isinstance(idx, (int, np.integer)) else str(idx) 
                                 for idx in outlier_indices]
            except (ValueError, TypeError):
                outlier_indices = [str(idx) for idx in outlier_indices]
            
            result = {
                'success': True,
                'method': method,
                'method_params': method_params,
                'outlier_count': int(len(outlier_values)),
                'outlier_percentage': float(len(outlier_values) / len(series_clean) * 100),
                'outlier_indices': outlier_indices,
                'outlier_values': [float(v) for v in outlier_values],
                'total_data_points': int(len(series_clean))
            }
            
            if column:
                result['column'] = str(column)
            
            logger.info(f"✅ Detected {result['outlier_count']} outliers using {method} method")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error detecting outliers: {e}")
            return {
                'success': False,
                'error': str(e),
                'outlier_count': 0,
                'outlier_indices': [],
                'outlier_values': []
            }
    
    def generate_visualization(
        self,
        data: Union[pd.DataFrame, pd.Series, List[float], np.ndarray],
        chart_type: str = 'line',
        column: Optional[str] = None,
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        columns: Optional[List[str]] = None,
        title: Optional[str] = None,
        width: int = 800,
        height: int = 600,
        return_format: str = 'base64'
    ) -> Dict[str, Any]:
        """
        Generate visualization chart
        
        Args:
            data: Input data
            chart_type: Type of chart ('line', 'bar', 'scatter', 'histogram', 'box', 'heatmap')
            column: Optional column name for single-column visualizations
            x_column: Optional x-axis column for DataFrame
            y_column: Optional y-axis column for DataFrame
            title: Chart title
            width: Chart width in pixels
            height: Chart height in pixels
            return_format: Return format ('json' for Plotly JSON, 'base64' for base64-encoded image)
            
        Returns:
            Dictionary with visualization data (JSON-serializable)
        """
        try:
            if self.visualization_backend is None:
                return {
                    'success': False,
                    'error': 'No visualization backend available. Install matplotlib or plotly.',
                    'chart_data': None
                }
            
            # Convert to DataFrame if needed
            if isinstance(data, (list, np.ndarray)):
                df = pd.DataFrame({'value': data})
                column = 'value'
            elif isinstance(data, pd.Series):
                df = pd.DataFrame({data.name or 'value': data})
                column = data.name or 'value'
            elif isinstance(data, pd.DataFrame):
                df = data.copy()
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")
            
            # Generate title if not provided
            if not title:
                title = f"{chart_type.title()} Chart"
                if column:
                    title += f" - {column}"
            
            if self.visualization_backend == 'plotly':
                return self._generate_plotly_chart(
                    df, chart_type, column, x_column, y_column, title, width, height, return_format
                )
            elif self.visualization_backend == 'matplotlib':
                return self._generate_matplotlib_chart(
                    df, chart_type, column, x_column, y_column, title, width, height, return_format
                )
            else:
                return {
                    'success': False,
                    'error': f'Unknown visualization backend: {self.visualization_backend}',
                    'chart_data': None
                }
                
        except Exception as e:
            logger.error(f"❌ Error generating visualization: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'success': False,
                'error': str(e),
                'chart_data': None
            }
    
    def _generate_plotly_chart(
        self,
        df: pd.DataFrame,
        chart_type: str,
        column: Optional[str],
        x_column: Optional[str],
        y_column: Optional[str],
        title: str,
        width: int,
        height: int,
        return_format: str
    ) -> Dict[str, Any]:
        """Generate Plotly chart"""
        try:
            fig = None
            
            if chart_type == 'line':
                if x_column and y_column:
                    fig = px.line(df, x=x_column, y=y_column, title=title)
                elif column:
                    fig = px.line(df, y=column, title=title)
                else:
                    # Use first numeric column
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        fig = px.line(df, y=numeric_cols[0], title=title)
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'bar':
                if x_column and y_column:
                    fig = px.bar(df, x=x_column, y=y_column, title=title)
                elif column:
                    fig = px.bar(df, y=column, title=title)
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        fig = px.bar(df, y=numeric_cols[0], title=title)
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'scatter':
                if x_column and y_column:
                    fig = px.scatter(df, x=x_column, y=y_column, title=title)
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    if len(numeric_cols) >= 2:
                        fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1], title=title)
                    else:
                        raise ValueError("Need at least 2 numeric columns for scatter plot")
                        
            elif chart_type == 'histogram':
                if column:
                    fig = px.histogram(df, x=column, title=title)
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        fig = px.histogram(df, x=numeric_cols[0], title=title)
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type in ['box', 'boxplot']:
                if column:
                    fig = px.box(df, y=column, title=title)
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        fig = px.box(df, y=numeric_cols[0], title=title)
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'heatmap':
                # Correlation heatmap for numeric columns
                numeric_df = df.select_dtypes(include=[np.number])
                if len(numeric_df.columns) < 2:
                    raise ValueError("Need at least 2 numeric columns for heatmap")
                
                corr_matrix = numeric_df.corr()
                fig = px.imshow(
                    corr_matrix,
                    labels=dict(x="Column", y="Column", color="Correlation"),
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    title=title,
                    color_continuous_scale='RdBu'
                )
            else:
                raise ValueError(f"Unsupported chart type: {chart_type}")
            
            if fig is None:
                raise ValueError("Failed to create chart")
            
            # Update layout
            fig.update_layout(
                width=width,
                height=height,
                title=title
            )
            
            # Return in requested format - Default to base64 for API compatibility
            if return_format == 'json':
                # Return Plotly JSON
                chart_json = json.loads(json.dumps(fig.to_dict(), cls=PlotlyJSONEncoder))
                return {
                    'success': True,
                    'backend': 'plotly',
                    'chart_type': chart_type,
                    'chart_data': chart_json,
                    'title': title,
                    'columns': list(df.columns)
                }
            else:  # Default to base64 for API compatibility
                # Convert to base64 image
                img_bytes = fig.to_image(format='png', width=width, height=height)
                img_base64 = base64.b64encode(img_bytes).decode('utf-8')
                return {
                    'success': True,
                    'image': img_base64,  # ForecastWithAPI.py expects 'image' key
                    'chart_type': chart_type,
                    'columns': list(df.columns),
                    'backend': 'plotly',
                    'format': 'base64',
                    'title': title
                }
                
        except Exception as e:
            logger.error(f"Error generating Plotly chart: {e}")
            raise
    
    def _generate_matplotlib_chart(
        self,
        df: pd.DataFrame,
        chart_type: str,
        column: Optional[str],
        x_column: Optional[str],
        y_column: Optional[str],
        title: str,
        width: int,
        height: int,
        return_format: str
    ) -> Dict[str, Any]:
        """Generate Matplotlib chart"""
        try:
            fig, ax = plt.subplots(figsize=(width/100, height/100))
            
            if chart_type == 'line':
                if x_column and y_column:
                    ax.plot(df[x_column], df[y_column])
                elif column:
                    ax.plot(df[column])
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        ax.plot(df[numeric_cols[0]])
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'bar':
                if x_column and y_column:
                    ax.bar(df[x_column], df[y_column])
                elif column:
                    ax.bar(range(len(df)), df[column])
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        ax.bar(range(len(df)), df[numeric_cols[0]])
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'scatter':
                if x_column and y_column:
                    ax.scatter(df[x_column], df[y_column])
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    if len(numeric_cols) >= 2:
                        ax.scatter(df[numeric_cols[0]], df[numeric_cols[1]])
                    else:
                        raise ValueError("Need at least 2 numeric columns")
                        
            elif chart_type == 'histogram':
                if column:
                    ax.hist(df[column].dropna(), bins=30)
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        ax.hist(df[numeric_cols[0]].dropna(), bins=30)
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type in ['box', 'boxplot']:
                if column:
                    ax.boxplot(df[column].dropna())
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        ax.boxplot(df[numeric_cols[0]].dropna())
                    else:
                        raise ValueError("No numeric columns found")
                        
            elif chart_type == 'heatmap':
                numeric_df = df.select_dtypes(include=[np.number])
                if len(numeric_df.columns) < 2:
                    raise ValueError("Need at least 2 numeric columns")
                corr_matrix = numeric_df.corr()
                im = ax.imshow(corr_matrix, cmap='RdBu', aspect='auto')
                ax.set_xticks(range(len(corr_matrix.columns)))
                ax.set_yticks(range(len(corr_matrix.columns)))
                ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
                ax.set_yticklabels(corr_matrix.columns)
                plt.colorbar(im, ax=ax)
            else:
                raise ValueError(f"Unsupported chart type: {chart_type}")
            
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Convert to base64
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)
            
            return {
                'success': True,
                'image': img_base64,  # ForecastWithAPI.py expects 'image' key
                'chart_type': chart_type,
                'columns': list(df.columns),
                'backend': 'matplotlib',
                'format': 'base64',
                'title': title
            }
            
        except Exception as e:
            logger.error(f"Error generating Matplotlib chart: {e}")
            raise


# Convenience function for quick analytics
def quick_stats(data: Union[pd.DataFrame, pd.Series, List[float], np.ndarray]) -> Dict[str, Any]:
    """
    Quick function to get basic statistics
    
    Args:
        data: Input data
        
    Returns:
        Basic statistics dictionary
    """
    service = AnalyticsService()
    return service.calculate_basic_stats(data)


# Example usage
if __name__ == "__main__":
    # Test the service
    service = AnalyticsService()
    
    # Create sample data
    sample_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=100, freq='D'),
        'sales': np.random.normal(1000, 200, 100),
        'revenue': np.random.normal(50000, 10000, 100),
        'customers': np.random.poisson(50, 100)
    })
    
    # Test basic stats
    print("Basic Stats:")
    stats = service.calculate_basic_stats(sample_data, 'sales')
    print(json.dumps(stats, indent=2))
    
    # Test correlation
    print("\nCorrelation:")
    corr = service.calculate_correlation(sample_data)
    print(json.dumps(corr, indent=2))
    
    # Test outliers
    print("\nOutliers:")
    outliers = service.detect_outliers(sample_data, 'sales')
    print(json.dumps(outliers, indent=2))
    
    # Test visualization
    print("\nVisualization:")
    viz = service.generate_visualization(sample_data, 'line', column='sales')
    print(f"Chart generated: {viz.get('title')}")

