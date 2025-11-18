"""
Validation Service - Data quality validation
"""
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple

class ValidationService:
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame, 
                          required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Validate dataframe and return warnings/critical issues
        """
        try:
            warnings = []
            critical_issues = []
            
            # Check for empty dataframe
            if df.empty:
                critical_issues.append("Dataset is empty")
                return {
                    "is_valid": False,
                    "warnings": warnings,
                    "critical_issues": critical_issues
                }
            
            # Check for required columns
            if required_columns:
                missing_cols = set(required_columns) - set(df.columns)
                if missing_cols:
                    critical_issues.append(f"Missing required columns: {', '.join(missing_cols)}")
            
            # Check for excessive missing data
            missing_pct = (df.isnull().sum() / len(df) * 100)
            high_missing = missing_pct[missing_pct > 50].index.tolist()
            if high_missing:
                warnings.append(f"Columns with >50% missing data: {', '.join(high_missing)}")
            
            # Check for duplicate rows
            dup_count = df.duplicated().sum()
            if dup_count > 0:
                dup_pct = round(dup_count / len(df) * 100, 2)
                if dup_pct > 10:
                    warnings.append(f"{dup_count} duplicate rows ({dup_pct}%)")
                else:
                    warnings.append(f"{dup_count} duplicate rows")
            
            # Check for single-value columns
            single_value_cols = []
            for col in df.columns:
                if df[col].nunique() == 1:
                    single_value_cols.append(col)
            if single_value_cols:
                warnings.append(f"Columns with only one unique value: {', '.join(single_value_cols)}")
            
            # Check data types
            object_cols = df.select_dtypes(include=['object']).columns.tolist()
            if len(object_cols) > len(df.columns) * 0.8:
                warnings.append(f"High proportion of object columns ({len(object_cols)}/{len(df.columns)})")
            
            is_valid = len(critical_issues) == 0
            
            return {
                "success": True,
                "is_valid": is_valid,
                "warnings": warnings,
                "critical_issues": critical_issues,
                "total_rows": len(df),
                "total_columns": len(df.columns)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "is_valid": False
            }
    
    @staticmethod
    def get_validation_status(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get current validation status with detailed info
        """
        validation_result = ValidationService.validate_dataframe(df)
        
        if not validation_result.get("success"):
            return validation_result
        
        return {
            "success": True,
            "is_valid": validation_result["is_valid"],
            "warnings": validation_result["warnings"],
            "critical_issues": validation_result["critical_issues"],
            "summary": {
                "total_rows": validation_result["total_rows"],
                "total_columns": validation_result["total_columns"],
                "warning_count": len(validation_result["warnings"]),
                "critical_count": len(validation_result["critical_issues"])
            }
        }