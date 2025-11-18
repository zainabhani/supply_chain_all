# Complete Model Selection Logic Analysis

## Overview

The model selection system uses a **two-tier approach**:
1. **Rule Engine** (`rule_engine.py`) - Evaluates YAML-based rules
2. **Rule Engine Service** (`rule_engine_service.py`) - Wraps the engine with caching and recommendations
3. **Fallback Logic** - Heuristic-based selection when no rules match

---

## 1. Rule Engine Selection Process

### Location: `app/knowledge_base/rule_layer/rule_engine.py`

**Method:** `select_model(dataset_info)` (lines 204-263)

**Process Flow:**

1. **Sanitize dataset info** (line 207)
   - Removes DataFrame objects
   - Ensures required keys exist

2. **Evaluate selection rules** (lines 210-246)
   - Iterates through `self.selection_rules` (loaded from YAML)
   - For each rule:
     - Evaluates `condition` using `_evaluate_condition()`
     - If condition matches:
       - Extracts model name from `action`
       - Verifies model exists in repository
       - Returns selection result

3. **Fallback if no rules match** (lines 248-251)
   - Calls `_fallback_model_selection()`
   - Uses heuristic-based logic

---

## 2. Prophet Selection Rules (from YAML)

### Location: `app/knowledge_base/rule_layer/model_selection_rules.yaml`

### Rule 1: `prophet_aggregate_forecasting` (Priority: 8)
```yaml
name: prophet_aggregate_forecasting
priority: 8
description: Select Prophet for aggregate-level time series data
condition: >
  dataset_info.get('frequency') in ['daily', 'weekly', 'monthly']
  and dataset_info.get('row_count', 0) >= 30
  and dataset_info.get('granularity') not in ['shop_level', 'store_level']
action: "model_name = 'Supply_Chain_Prophet_Forecaster'"
message: Prophet selected - handles aggregate time series with trends and seasonality
```

**Criteria:**
- ✅ Frequency: `daily`, `weekly`, or `monthly`
- ✅ Row count: `>= 30`
- ✅ Granularity: NOT `shop_level` or `store_level` (aggregate data only)

**When it triggers:**
- Aggregate-level time series (not shop/store specific)
- Sufficient data (30+ rows)
- Regular time frequency

---

### Rule 2: `prophet_missing_data_handling` (Priority: 7)
```yaml
name: prophet_missing_data_handling
priority: 7
description: Select Prophet for data with missing values
condition: >
  dataset_info.get('missing_percentage', 0) > 0.1
  and dataset_info.get('frequency') in ['daily', 'weekly', 'monthly']
action: "model_name = 'Supply_Chain_Prophet_Forecaster'"
message: Prophet selected - robust to missing data
```

**Criteria:**
- ✅ Missing percentage: `> 0.1` (more than 10% missing)
- ✅ Frequency: `daily`, `weekly`, or `monthly`

**When it triggers:**
- Data has significant missing values (>10%)
- Time series frequency is regular

---

### Rule 3: `fallback_prophet` (Priority: 1 - LOWEST)
```yaml
name: fallback_prophet
priority: 1
description: Prophet as last resort for any time series data
condition: "dataset_info.get('row_count', 0) >= 20"
action: "model_name = 'Supply_Chain_Prophet_Forecaster'"
message: Prophet selected as reliable fallback option
```

**Criteria:**
- ✅ Row count: `>= 20` (minimum threshold)

**When it triggers:**
- **LAST RESORT** - Only if no other rules match
- Any dataset with 20+ rows
- This is the **lowest priority** rule (priority: 1)

**⚠️ IMPORTANT:** This rule is very permissive and will match almost any dataset with sufficient rows. This explains why Prophet might be selected even for granular data.

---

## 3. Fallback Model Selection

### Location: `rule_engine.py` lines 315-395

**Method:** `_fallback_model_selection(dataset_info)`

**Heuristic Logic:**

1. **Monthly Shop Data** (lines 337-348)
   ```python
   if frequency == 'monthly' and any(col in columns for col in ['shop_id', 'store_id']) and row_count >= 12:
       model_name = 'Monthly_Shop_Sales_Forecaster'
   ```

2. **Daily Shop Data** (lines 350-360)
   ```python
   elif frequency == 'daily' and any(col in columns for col in ['shop_id', 'store_id']) and row_count >= 30:
       model_name = 'Daily_Shop_Sales_Forecaster'
   ```

3. **Daily Time Series (Prophet Fallback)** (lines 362-372)
   ```python
   elif frequency == 'daily' and row_count >= 50:
       model_name = 'Supply_Chain_Prophet_Forecaster'
   ```
   **Criteria:**
   - Frequency: `daily`
   - Row count: `>= 50`

4. **Last Resort** (lines 374-385)
   - Returns first available model from repository

---

## 4. Rule Evaluation Process

### Location: `rule_engine.py` lines 448-495

**Method:** `_evaluate_condition(condition, dataset_info)`

**Process:**
1. Replaces `dataset.get()` with `dataset_info.get()` in condition string
2. Creates safe evaluation context with built-in functions
3. Evaluates condition using `eval()` in safe namespace
4. Returns boolean result

**Example Evaluation:**
```python
# Condition from YAML:
condition = "dataset_info.get('frequency') in ['daily', 'weekly', 'monthly'] and dataset_info.get('row_count', 0) >= 30"

# Evaluated with:
dataset_info = {
    'frequency': 'daily',
    'row_count': 100,
    'granularity': 'aggregate'
}

# Result: True (matches prophet_aggregate_forecasting)
```

---

## 5. Data Characteristics That Influence Model Choice

### For Prophet Selection:

**Positive Factors:**
- ✅ **Frequency:** `daily`, `weekly`, or `monthly`
- ✅ **Row Count:** `>= 30` (aggregate rule) or `>= 20` (fallback)
- ✅ **Granularity:** NOT `shop_level` or `store_level` (for aggregate rule)
- ✅ **Missing Data:** `> 10%` missing (triggers missing data rule)

**Negative Factors:**
- ❌ **Granularity:** `shop_level` or `store_level` (excludes aggregate rule)
- ❌ **Row Count:** `< 20` (excludes all Prophet rules)
- ❌ **Frequency:** Not `daily`, `weekly`, or `monthly` (excludes most rules)

---

## 6. Why Prophet Was Selected for Your Data

Based on the rules, Prophet was likely selected because:

### Scenario A: Fallback Rule Matched
**Most Likely:** The `fallback_prophet` rule (priority: 1) matched because:
- Your dataset has `row_count >= 20`
- No other higher-priority rules matched (e.g., no shop_id columns for LightGBM rules)

**Evidence:**
- `fallback_prophet` has the lowest priority (1) but the most permissive condition
- It only requires `row_count >= 20`
- This rule will match almost any dataset with sufficient rows

### Scenario B: Aggregate Rule Matched
**Possible:** The `prophet_aggregate_forecasting` rule (priority: 8) matched if:
- Frequency: `daily`, `weekly`, or `monthly` ✅
- Row count: `>= 30` ✅
- Granularity: NOT `shop_level` or `store_level` ✅

### Scenario C: Missing Data Rule Matched
**Possible:** The `prophet_missing_data_handling` rule (priority: 7) matched if:
- Missing percentage: `> 0.1` ✅
- Frequency: `daily`, `weekly`, or `monthly` ✅

---

## 7. Fallback Mechanisms

### Level 1: Rule Engine Fallback (`_fallback_model_selection`)
- **Trigger:** No YAML rules match
- **Logic:** Heuristic-based selection
- **Prophet Condition:** `frequency == 'daily' and row_count >= 50`

### Level 2: Minimal Rule Engine Fallback
- **Location:** `rule_engine_service.py` lines 952-1052
- **Trigger:** Real RuleEngine fails to load
- **Logic:** Simple hardcoded rules
- **Prophet Condition:** `'date' in columns and any(col in columns for col in ['demand', 'sales']) and row_count >= 50`

### Level 3: Emergency Fallback
- **Location:** `rule_engine.py` lines 258-263
- **Trigger:** Exception during model selection
- **Logic:** Always returns `Supply_Chain_Prophet_Forecaster`
- **Confidence:** 0.1 (very low)

---

## 8. Rule Priority System

Rules are evaluated in **dictionary order** (not priority order), but priority is used for:
- Logging and reporting
- Confidence scoring
- Rule matching preference

**Priority Levels:**
- **Priority 8:** `prophet_aggregate_forecasting` (highest)
- **Priority 7:** `prophet_missing_data_handling`
- **Priority 1:** `fallback_prophet` (lowest)

**Note:** The first matching rule is selected, regardless of priority. However, rules are typically ordered in YAML with higher-priority rules first.

---

## 9. Model Verification

After a rule matches, the system verifies the model exists:

**Location:** `rule_engine.py` lines 223-241

```python
if self.model_repository and hasattr(self.model_repository, '_verify_model_exists'):
    if self.model_repository._verify_model_exists(model_name):
        return {
            'selected_model': model_name,
            'reason': message,
            'confidence': 0.9,
            'rule_used': rule_name
        }
```

**If model doesn't exist:**
- Logs warning
- Continues to next rule or fallback

---

## 10. Recommendations

### To Prevent Prophet Selection for Granular Data:

1. **Add a rule that excludes Prophet for granular data:**
   ```yaml
   - name: exclude_prophet_granular
     priority: 10  # Higher than fallback_prophet
     condition: >
       dataset_info.get('granularity') in ['shop_level', 'store_level', 'transaction_level']
       and dataset_info.get('row_count', 0) > 10000
     # ARCHIVED (2025-11-16): LSTM executor moved to archive/executors/deprecated/
     # action: "model_name = 'LSTM Daily TotalRevenue Forecaster'"
     # message: LSTM selected for granular transaction data
   ```

2. **Modify fallback_prophet to exclude granular data:**
   ```yaml
   - name: fallback_prophet
     priority: 1
     condition: >
       dataset_info.get('row_count', 0) >= 20
       and dataset_info.get('granularity') not in ['shop_level', 'store_level', 'transaction_level']
     action: "model_name = 'Supply_Chain_Prophet_Forecaster'"
   ```

3. **Increase fallback_prophet row count threshold:**
   ```yaml
   - name: fallback_prophet
     priority: 1
     condition: "dataset_info.get('row_count', 0) >= 100"  # Increased from 20
   ```

---

## Summary

**Prophet Selection Criteria:**
1. **Primary Rules:**
   - Aggregate time series (not shop/store level) with 30+ rows
   - Time series with >10% missing data
   
2. **Fallback Rule:**
   - Any dataset with 20+ rows (very permissive)

3. **Fallback Logic:**
   - Daily frequency with 50+ rows

**Most Likely Cause:**
The `fallback_prophet` rule (priority: 1) matched because your dataset has `row_count >= 20` and no other higher-priority rules matched. This rule is intentionally permissive as a "last resort" option.

