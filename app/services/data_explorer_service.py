"""
Data Explorer Service - EDA functionality
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

class DataExplorerService:
    
    @staticmethod
    def get_overview(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get dataset overview including basic info
        """
        try:
            # Column information
            column_info = []
            for col in df.columns:
                col_type = str(df[col].dtype)
                null_count = int(df[col].isnull().sum())
                unique_count = int(df[col].nunique())
                
                col_info = {
                    "column": col,
                    "type": col_type,
                    "non_null": int(df[col].count()),
                    "null": null_count,
                    "null_percentage": round(null_count / len(df) * 100, 2),
                    "unique": unique_count
                }
                
                # Add samples for object columns
                if df[col].dtype in ['object', 'string']:
                    samples = df[col].dropna().head(3).tolist()
                    col_info["samples"] = samples
                elif df[col].dtype in ['int64', 'float64']:
                    col_info["min"] = float(df[col].min()) if not df[col].isnull().all() else None
                    col_info["max"] = float(df[col].max()) if not df[col].isnull().all() else None
                
                column_info.append(col_info)
            
            return {
                "success": True,
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
                "duplicates": int(df.duplicated().sum()),
                "columns": df.columns.tolist(),
                "column_info": column_info,
                "preview": df.head(100).to_dict('records')
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def get_statistics(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get descriptive statistics for numerical and categorical columns
        """
        try:
            result = {"success": True}
            
            # Numerical statistics
            num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if num_cols:
                num_stats = df[num_cols].describe().to_dict()
                result["numerical_statistics"] = num_stats
                result["numerical_columns"] = num_cols
            else:
                result["numerical_statistics"] = {}
                result["numerical_columns"] = []
            
            # Categorical statistics
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if cat_cols:
                cat_stats = {}
                for col in cat_cols:
                    value_counts = df[col].value_counts().head(10)
                    cat_stats[col] = {
                        "top_10_values": value_counts.index.tolist(),
                        "top_10_counts": value_counts.values.tolist(),
                        "unique_count": int(df[col].nunique())
                    }
                result["categorical_statistics"] = cat_stats
                result["categorical_columns"] = cat_cols
            else:
                result["categorical_statistics"] = {}
                result["categorical_columns"] = []
            
            return result
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def get_missing_data_analysis(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze missing data in dataset
        """
        try:
            missing = df.isnull().sum()
            missing_pct = (missing / len(df) * 100).round(2)
            
            missing_data = []
            for col in df.columns:
                missing_count = int(missing[col])
                if missing_count > 0:  # Only include columns with missing data
                    missing_data.append({
                        "column": col,
                        "missing_count": missing_count,
                        "missing_percentage": float(missing_pct[col])
                    })
            
            # Sort by missing count descending
            missing_data.sort(key=lambda x: x["missing_count"], reverse=True)
            
            # Missing data pattern for first 100 rows
            missing_matrix = df.head(100).isnull().astype(int).to_dict('list')
            
            return {
                "success": True,
                "total_missing": int(df.isnull().sum().sum()),
                "missing_data": missing_data,
                "missing_matrix": missing_matrix,
                "columns_with_missing": len(missing_data)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def get_distribution_data(df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """
        Get distribution data for a specific column (histogram and boxplot data)
        """
        try:
            if column not in df.columns:
                return {"error": f"Column '{column}' not found"}
            
            if not pd.api.types.is_numeric_dtype(df[column]):
                return {"error": f"Column '{column}' is not numerical"}
            
            # Histogram data
            hist, bin_edges = np.histogram(df[column].dropna(), bins=30)
            
            # Boxplot data
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            
            return {
                "success": True,
                "column": column,
                "histogram": {
                    "counts": hist.tolist(),
                    "bin_edges": bin_edges.tolist()
                },
                "boxplot": {
                    "min": float(df[column].min()),
                    "q1": float(Q1),
                    "median": float(df[column].median()),
                    "q3": float(Q3),
                    "max": float(df[column].max()),
                    "iqr": float(IQR)
                },
                "statistics": {
                    "mean": float(df[column].mean()),
                    "std": float(df[column].std()),
                    "count": int(df[column].count())
                }
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def get_correlation_matrix(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get correlation matrix for numerical columns
        """
        try:
            num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if len(num_cols) < 2:
                return {"error": "Need at least 2 numerical columns for correlation"}
            
            corr_matrix = df[num_cols].corr()
            
            # Convert to dict
            corr_dict = {}
            for col in corr_matrix.columns:
                corr_dict[col] = {k: float(v) for k, v in corr_matrix[col].items()}
            
            return {
                "success": True,
                "correlation_matrix": corr_dict,
                "columns": num_cols
            }
        except Exception as e:
            return {"success": False, "error": str(e)}