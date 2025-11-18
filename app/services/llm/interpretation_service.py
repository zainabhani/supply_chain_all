# app/services/llm/interpretation_service.py
"""
Enhanced LLM Interpretation Service
Provides rich, contextual interpretations of forecast results using NVIDIA Llama 3.1 + RAG
"""

import os
import json
import logging
import numpy as np
from typing import Dict, Any, List, Optional
from pathlib import Path

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Lazy import for HuggingFaceEmbeddings to avoid dependency issues
try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    RAG_AVAILABLE = True
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"⚠️ RAG dependencies not available: {e}")
    logger.warning("   Install with: pip install langchain-community sentence-transformers faiss-cpu")
    RAG_AVAILABLE = False
    HuggingFaceEmbeddings = None
    FAISS = None

logger = logging.getLogger(__name__)


class LLMInterpretationService:
    """
    Advanced LLM-based forecast interpretation service
    Uses RAG to provide domain-aware insights and recommendations
    """
    
    def __init__(
        self,
        nvidia_api_key: Optional[str] = None,
        vector_store_path: str = "vector_store",
        use_rag: bool = True
    ):
        """
        Initialize the interpretation service
        
        Args:
            nvidia_api_key: NVIDIA API key (defaults to env var)
            vector_store_path: Path to RAG vector store
            use_rag: Whether to use RAG for enhanced interpretations
        """
        self.nvidia_api_key = nvidia_api_key or os.getenv("NVIDIA_API_KEY")
        self.vector_store_path = vector_store_path
        self.use_rag = use_rag
        
        if not self.nvidia_api_key:
            logger.warning("⚠️ No NVIDIA API key provided - using simplified interpretations")
            self.llm = None
            self.retriever = None
        else:
            # Initialize LLM
            logger.info("🤖 Initializing NVIDIA Llama 3.1...")
            self.llm = ChatNVIDIA(
                model="meta/llama-3.1-70b-instruct",
                api_key=self.nvidia_api_key,
                temperature=0.7,
                max_tokens=1500
            )
            
            # Initialize RAG retriever if enabled
            if self.use_rag and Path(vector_store_path).exists() and RAG_AVAILABLE:
                try:
                    logger.info("📚 Loading RAG knowledge base...")
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2",
                        model_kwargs={'device': 'cpu'}
                    )
                    vectorstore = FAISS.load_local(
                        vector_store_path,
                        embeddings,
                        allow_dangerous_deserialization=True
                    )
                    self.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                    logger.info("✅ RAG retriever ready")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to load RAG vector store: {e}")
                    logger.warning("   RAG will be disabled. Service will continue without RAG.")
                    self.retriever = None
                    import traceback
                    logger.debug(traceback.format_exc())
            else:
                if not RAG_AVAILABLE:
                    logger.info("ℹ️ RAG dependencies not available - RAG disabled")
                elif not Path(vector_store_path).exists():
                    logger.info(f"ℹ️ RAG vector store not found at {vector_store_path} - RAG disabled")
                else:
                    logger.info("ℹ️ RAG disabled")
                self.retriever = None
        
        logger.info("✅ LLM Interpretation Service initialized")
    
    def _get_rag_context(self, query: str) -> str:
        """Retrieve relevant context from RAG knowledge base"""
        if not self.retriever:
            return ""
        
        try:
            docs = self.retriever.get_relevant_documents(query)
            context = "\n\n".join([doc.page_content for doc in docs[:2]])
            return context[:1500]  # Limit context size
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
            return ""
    
    def _analyze_forecast_patterns(self, forecast_values: List[float]) -> Dict[str, Any]:
        """Analyze statistical patterns in forecast"""
        if not forecast_values:
            return {}
        
        values = np.array(forecast_values)
        
        # Basic statistics
        mean_val = np.mean(values)
        std_val = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        
        # Trend analysis
        first_half = values[:len(values)//2]
        second_half = values[len(values)//2:]
        trend_change = ((np.mean(second_half) - np.mean(first_half)) / np.mean(first_half)) * 100
        
        if trend_change > 5:
            trend = "increasing"
            trend_desc = f"upward trend of {trend_change:.1f}%"
        elif trend_change < -5:
            trend = "decreasing"
            trend_desc = f"downward trend of {abs(trend_change):.1f}%"
        else:
            trend = "stable"
            trend_desc = "relatively stable pattern"
        
        # Volatility
        cv = (std_val / mean_val) * 100 if mean_val > 0 else 0
        if cv < 10:
            volatility = "low"
        elif cv < 25:
            volatility = "moderate"
        else:
            volatility = "high"
        
        # Detect anomalies
        z_scores = np.abs((values - mean_val) / std_val) if std_val > 0 else np.zeros_like(values)
        anomalies = np.where(z_scores > 2)[0].tolist()
        
        return {
            'mean': float(mean_val),
            'std': float(std_val),
            'min': float(min_val),
            'max': float(max_val),
            'range': float(max_val - min_val),
            'trend': trend,
            'trend_change_pct': float(trend_change),
            'trend_description': trend_desc,
            'volatility': volatility,
            'coefficient_of_variation': float(cv),
            'anomaly_count': len(anomalies),
            'anomaly_periods': anomalies[:5]  # First 5 anomalies
        }
    
    def _get_confidence_interpretation(self, confidence: float) -> Dict[str, str]:
        """Interpret confidence level"""
        if confidence >= 0.8:
            return {
                'level': 'high',
                'description': 'very reliable',
                'recommendation': 'Can be used confidently for critical planning decisions'
            }
        elif confidence >= 0.6:
            return {
                'level': 'medium',
                'description': 'reasonably reliable',
                'recommendation': 'Suitable for operational planning with regular monitoring'
            }
        elif confidence >= 0.4:
            return {
                'level': 'moderate',
                'description': 'use with caution',
                'recommendation': 'Consider as one input among multiple factors'
            }
        else:
            return {
                'level': 'low',
                'description': 'limited reliability',
                'recommendation': 'Use only for preliminary insights; seek additional data'
            }
    
    def _generate_llm_interpretation(
        self,
        forecast_data: Dict[str, Any],
        analysis_data: Dict[str, Any],
        patterns: Dict[str, Any],
        business_context: Optional[Dict[str, Any]]
    ) -> str:
        """Generate rich interpretation using LLM"""
        if not self.llm:
            return self._generate_fallback_interpretation(patterns)
        
        # Get RAG context
        rag_context = ""
        if self.retriever:
            model_name = analysis_data.get('selected_model', {}).get('model_name', 'Unknown')
            query = f"Explain {model_name} forecast results interpretation and business implications"
            rag_context = self._get_rag_context(query)
        
        # Build prompt
        prompt_template = PromptTemplate(
            input_variables=["forecast_summary", "patterns", "confidence", "business_context", "rag_context"],
            template="""You are an expert supply chain forecasting analyst. Interpret these forecast results for business stakeholders.

Forecast Summary:
{forecast_summary}

Statistical Patterns:
{patterns}

Model Confidence: {confidence}

Business Context:
{business_context}

Domain Knowledge:
{rag_context}

Provide a clear, actionable interpretation covering:
1. What the forecast shows (2-3 sentences)
2. Key patterns and trends (2-3 sentences)
3. Business implications (2-3 bullet points)
4. Risk factors to monitor (2-3 items)
5. Recommended actions (2-3 concrete steps)

Write in a professional but accessible tone. Focus on actionable insights.

Interpretation:"""
        )
        
        # Prepare inputs
        forecast_values = forecast_data.get('values', [])
        horizon = len(forecast_values)
        
        forecast_summary = f"""
Forecast Horizon: {horizon} periods
Average Forecasted Value: {patterns['mean']:.2f}
Total Forecasted Demand: {sum(forecast_values):.2f}
Range: {patterns['min']:.2f} to {patterns['max']:.2f}
Trend: {patterns['trend_description']}
"""
        
        patterns_text = f"""
Volatility: {patterns['volatility']} (CV: {patterns['coefficient_of_variation']:.1f}%)
Anomalies Detected: {patterns['anomaly_count']}
Trend: {patterns['trend']} ({patterns['trend_change_pct']:+.1f}% change)
"""
        
        confidence = analysis_data.get('combined_summary', {}).get('confidence', 0.5)
        
        context_text = json.dumps(business_context or {'source': 'general_forecast'}, indent=2)
        
        try:
            chain = LLMChain(llm=self.llm, prompt=prompt_template)
            response = chain.run(
                forecast_summary=forecast_summary,
                patterns=patterns_text,
                confidence=f"{confidence:.1%}",
                business_context=context_text,
                rag_context=rag_context[:800]
            )
            return response.strip()
        except Exception as e:
            logger.error(f"LLM interpretation failed: {e}")
            return self._generate_fallback_interpretation(patterns)
    
    def _generate_fallback_interpretation(self, patterns: Dict[str, Any]) -> str:
        """Generate interpretation without LLM"""
        return f"""
Forecast Analysis Summary:

The forecast shows a {patterns['trend_description']} over the prediction period, 
with average values around {patterns['mean']:.1f} units. 

Volatility is {patterns['volatility']}, indicating {'stable and predictable' if patterns['volatility'] == 'low' else 'moderate variation' if patterns['volatility'] == 'moderate' else 'significant fluctuation'} in the forecasted values.

Key Recommendations:
• Monitor actual performance against forecasts regularly
• Maintain appropriate safety stock based on volatility
• Review forecast accuracy and adjust planning as needed
"""
    
    def generate_business_forecast(
        self,
        business_data: Dict[str, Any],
        user_query: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate boardroom-ready business forecast report
        
        Args:
            business_data: Structured business forecast data from _prepare_business_forecast_data
            user_query: Optional user query for context
            
        Returns:
            Structured business report with executive summary, drivers, table, and recommendations
        """
        logger.info("📊 Generating business forecast report...")
        
        if not self.llm:
            return self._generate_fallback_business_report(business_data)
        
        # Build comprehensive prompt
        prompt_template = PromptTemplate(
            input_variables=["forecast_data"],
            template="""You are a Senior Business Forecasting Consultant with 15+ years of experience translating technical ML outputs into boardroom-ready strategic insights. Your clients are C-suite executives who need clear, actionable intelligence — not data science jargon.

INPUT DATA:
{forecast_data}

REQUIRED OUTPUT STRUCTURE (NON-NEGOTIABLE):

## Executive Summary (2-3 sentences)
[Core forecast outcome + reliability + business implication]

## Key Drivers & Methodology (bullet points)
- Driver 1: [Description] ([X]% impact)
- Driver 2: [Description] ([Y]% impact)  
- Driver 3: [Description] ([Z]% impact)
- Methodology: [Business-friendly description]

## Numerical Results Table (markdown)
| Time Period | Forecast Value | Confidence Range | Driver Contribution | vs Previous |
|-------------|----------------|------------------|---------------------|-------------|
[Table rows here - MUST include actual forecast values from predictions array]

## Scenario Planning & Recommendations
**What-if Scenario**: [One business scenario with consequence]

**Recommended Actions**:
- [Action 1]
- [Action 2]

CONVERSION RULES (STRICTLY ENFORCE):
- NEVER mention model names (Prophet/LSTM/XGBoost) - use "pattern recognition system", "time-series forecasting engine", "advanced sequence recognition"
- Convert confidence intervals to "reliability ranges" or "expected outcome bands"
- Use business terminology only (NO technical metrics like RMSE, MAE, MASE)
- Quantify everything with %, $, or units (NEVER say "significant increase" - use specific numbers)
- Feature importance → "Key driver contribution"
- Volatility → "Market instability" or "Demand fluctuation risk"
- Stationarity → "Consistent baseline behavior"

CRITICAL REQUIREMENTS:
1. The Numerical Results Table MUST include actual forecast values from the predictions array
2. Calculate "vs Previous" by comparing consecutive periods
3. Estimate driver contributions as percentages (must sum to reasonable total)
4. Use monetary values where possible (even if simulated)
5. Include ONE what-if scenario with business consequence
6. Provide TWO concrete business actions

Generate the complete report now:"""
        )
        
        # Format forecast data as JSON string
        forecast_data_json = json.dumps(business_data, indent=2, default=str)
        
        try:
            chain = LLMChain(llm=self.llm, prompt=prompt_template)
            response = chain.run(forecast_data=forecast_data_json)
            
            # Parse the LLM response into structured components
            parsed_report = self._parse_business_report(response, business_data)
            
            logger.info("✅ Business forecast report generated successfully")
            return parsed_report
            
        except Exception as e:
            logger.error(f"Business forecast generation failed: {e}")
            return self._generate_fallback_business_report(business_data)
    
    def _parse_business_report(self, llm_response: str, business_data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse LLM response into structured report components"""
        import re
        
        # Extract sections using regex
        exec_summary_match = re.search(r'## Executive Summary.*?\n(.*?)(?=##|$)', llm_response, re.DOTALL)
        drivers_match = re.search(r'## Key Drivers & Methodology.*?\n(.*?)(?=##|$)', llm_response, re.DOTALL)
        table_match = re.search(r'## Numerical Results Table.*?\n(.*?)(?=##|$)', llm_response, re.DOTALL)
        scenario_match = re.search(r'## Scenario Planning & Recommendations.*?\n(.*?)$', llm_response, re.DOTALL)
        
        # Extract executive summary
        executive_summary = exec_summary_match.group(1).strip() if exec_summary_match else "Forecast analysis completed successfully."
        
        # Extract drivers
        drivers_text = drivers_match.group(1).strip() if drivers_match else "- Analysis based on historical patterns and key market factors"
        
        # Extract table (preserve markdown format)
        results_table = table_match.group(1).strip() if table_match else self._generate_default_table(business_data)
        
        # Extract scenario and recommendations
        scenario_text = scenario_match.group(1).strip() if scenario_match else "**What-if Scenario**: Market conditions remain stable.\n\n**Recommended Actions**:\n- Monitor forecast accuracy regularly\n- Adjust plans based on actual performance"
        
        # Extract recommendations separately if present
        recommendations = []
        if scenario_text:
            # Try to extract recommendations section
            rec_match = re.search(r'\*\*Recommended Actions?\*\*:?\s*\n(.*?)(?=\*\*|$)', scenario_text, re.DOTALL)
            if rec_match:
                rec_text = rec_match.group(1).strip()
                # Extract bullet points
                recommendations = [line.strip('- •').strip() for line in rec_text.split('\n') if line.strip() and (line.strip().startswith('-') or line.strip().startswith('•'))]
            else:
                # Fallback: extract any bullet points from scenario_text
                recommendations = [line.strip('- •').strip() for line in scenario_text.split('\n') if line.strip() and (line.strip().startswith('-') or line.strip().startswith('•'))]
        
        # If no recommendations found, use defaults
        if not recommendations:
            recommendations = [
                "Monitor forecast accuracy regularly",
                "Adjust plans based on actual performance"
            ]
        
        # Convert technical terms to business language
        executive_summary = self._convert_to_business_terms(executive_summary)
        drivers_text = self._convert_to_business_terms(drivers_text)
        scenario_text = self._convert_to_business_terms(scenario_text)
        
        return {
            'executive_summary': executive_summary,
            'key_drivers': drivers_text,
            'results_table': results_table,
            'scenario_planning': scenario_text,
            'recommendations': recommendations,  # Add separate recommendations field
            'full_report': llm_response
        }
    
    def _generate_default_table(self, business_data: Dict[str, Any]) -> str:
        """Generate default table if LLM doesn't provide one"""
        predictions = business_data.get('forecast_results', {}).get('predictions', [])
        confidence_intervals = business_data.get('forecast_results', {}).get('confidence_intervals')
        horizon = len(predictions)
        
        if not predictions:
            return "| Time Period | Forecast Value | Confidence Range | Driver Contribution | vs Previous |\n|-------------|----------------|------------------|---------------------|-------------|"
        
        table_rows = []
        for i, pred in enumerate(predictions[:10]):  # Show first 10 periods
            period_label = f"Period {i+1}"
            value = f"{pred:.2f}"
            
            # Confidence range
            if confidence_intervals and i < len(confidence_intervals):
                ci = confidence_intervals[i]
                if isinstance(ci, (list, tuple)) and len(ci) == 2:
                    conf_range = f"{ci[0]:.2f} - {ci[1]:.2f}"
                else:
                    conf_range = "N/A"
            else:
                conf_range = "N/A"
            
            # Driver contribution (estimated)
            driver_pct = "Seasonality: 40%" if i < 3 else "Trend: 35%" if i < 7 else "Market: 25%"
            
            # vs Previous
            if i > 0:
                prev_val = predictions[i-1]
                change_pct = ((pred - prev_val) / prev_val * 100) if prev_val > 0 else 0
                vs_prev = f"{change_pct:+.1f}%"
            else:
                vs_prev = "N/A"
            
            table_rows.append(f"| {period_label} | {value} | {conf_range} | {driver_pct} | {vs_prev} |")
        
        table = "| Time Period | Forecast Value | Confidence Range | Driver Contribution | vs Previous |\n"
        table += "|-------------|----------------|------------------|---------------------|-------------|\n"
        table += "\n".join(table_rows)
        
        if horizon > 10:
            table += f"\n\n*Showing first 10 of {horizon} periods*"
        
        return table
    
    def _convert_to_business_terms(self, text: str) -> str:
        """Convert technical terms to business language - UPDATED with new models"""
        term_mapping = {
            'prophet': 'seasonal pattern analysis',
            'lstm': 'advanced sequence recognition',
            'xgboost': 'multi-factor impact modeling',
            'lightgbm': 'gradient-based forecasting',
            'catboost': 'automatic category intelligence',  # NEW
            'sklearn': 'ensemble learning system',  # NEW
            'histgradientboosting': 'gradient intelligence engine',  # NEW
            'confidence interval': 'reliability range',
            'confidence intervals': 'reliability ranges',
            '95% confidence': 'high-reliability',
            'rmse': 'historical accuracy score',
            'mae': 'average prediction variance',
            'mase': 'scaled accuracy metric',
            'feature importance': 'key driver contribution',
            'volatility': 'market instability',
            'stationarity': 'consistent baseline behavior',
            'regressor': 'influencing factor',
            'exogenous': 'external factor',
            'categorical features': 'category-based patterns',  # NEW
            'gradient boosting': 'progressive learning algorithm'  # NEW
        }
        
        text_lower = text.lower()
        for tech_term, business_term in term_mapping.items():
            if tech_term in text_lower:
                # Case-insensitive replacement
                import re
                pattern = re.compile(re.escape(tech_term), re.IGNORECASE)
                text = pattern.sub(business_term, text)
        
        return text
    
    
    def _generate_fallback_business_report(self, business_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate fallback business report without LLM"""
        predictions = business_data.get('forecast_results', {}).get('predictions', [])
        horizon = len(predictions)
        avg_value = np.mean(predictions) if predictions else 0
        total = sum(predictions) if predictions else 0
        
        executive_summary = (
            f"Our analysis projects {total:.0f} total units over the next {horizon} periods, "
            f"with an average of {avg_value:.2f} units per period. "
            f"The forecast is based on historical patterns and market analysis."
        )
        
        key_drivers = (
            "- **Historical Trends (40% impact)**: Patterns from past performance indicate consistent demand\n"
            "- **Seasonal Factors (30% impact)**: Time-based variations influence forecasted values\n"
            "- **Market Conditions (20% impact)**: External economic factors contribute to projections\n"
            "- **Methodology**: Advanced pattern recognition system trained on historical data"
        )
        
        results_table = self._generate_default_table(business_data)
        
        scenario_planning = (
            "**What-if Scenario**: If market conditions change by 15%, we could see a corresponding "
            "adjustment in forecasted values. This highlights the importance of regular monitoring."
        )
        
        recommendations = [
            "Monitor actual performance against forecasts weekly",
            "Adjust inventory and planning based on forecast trends"
        ]
        
        return {
            'executive_summary': executive_summary,
            'key_drivers': key_drivers,
            'results_table': results_table,
            'scenario_planning': scenario_planning,
            'recommendations': recommendations,  # Add separate recommendations field
            'full_report': f"{executive_summary}\n\n{key_drivers}\n\n{results_table}\n\n{scenario_planning}\n\n**Recommended Actions**:\n" + "\n".join(f"- {r}" for r in recommendations)
        }
    
    def interpret_forecast(
        self,
        forecast_result: Dict[str, Any],
        analysis_result: Dict[str, Any],
        business_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive interpretation of forecast results
        
        Args:
            forecast_result: Forecast output from forecasting service
            analysis_result: Analysis output including model selection
            business_context: Optional business context (inventory, budget, etc.)
        
        Returns:
            Detailed interpretation with insights and recommendations
        """
        logger.info("🔍 Generating forecast interpretation...")
        
        # Extract data
        forecast_values = forecast_result.get('values', [])
        confidence = analysis_result.get('combined_summary', {}).get('confidence', 0.5)
        selected_model = analysis_result.get('selected_model', {})
        
        if not forecast_values:
            logger.warning("No forecast values to interpret")
            return {
                'error': 'No forecast values available',
                'summary': 'Unable to generate interpretation'
            }
        
        # Analyze patterns
        patterns = self._analyze_forecast_patterns(forecast_values)
        
        # Get confidence interpretation
        confidence_interp = self._get_confidence_interpretation(confidence)
        
        # Generate LLM interpretation
        detailed_interpretation = self._generate_llm_interpretation(
            forecast_result,
            analysis_result,
            patterns,
            business_context
        )
        
        # Build structured output
        interpretation = {
            'summary': detailed_interpretation,
            'confidence_assessment': {
                'level': confidence_interp['level'],
                'score': float(confidence),
                'description': confidence_interp['description'],
                'recommendation': confidence_interp['recommendation']
            },
            'forecast_statistics': {
                'horizon_periods': len(forecast_values),
                'average_value': patterns['mean'],
                'total_forecasted': sum(forecast_values),
                'min_value': patterns['min'],
                'max_value': patterns['max'],
                'volatility': patterns['volatility'],
                'trend': patterns['trend']
            },
            'key_insights': self._generate_key_insights(patterns, confidence_interp),
            'business_implications': self._generate_business_implications(
                patterns,
                confidence_interp,
                business_context
            ),
            'risk_factors': self._identify_risk_factors(patterns, confidence),
            'recommended_actions': self._generate_recommendations(
                patterns,
                confidence_interp,
                business_context
            ),
            'model_information': {
                'model_name': selected_model.get('model_name', 'Unknown'),
                'model_confidence': selected_model.get('confidence', 0),
                'selection_reason': selected_model.get('reason', 'Not specified')
            }
        }
        
        logger.info("✅ Interpretation generated successfully")
        return interpretation
    
    def _generate_key_insights(
        self,
        patterns: Dict[str, Any],
        confidence: Dict[str, str]
    ) -> List[str]:
        """Generate key insights from patterns"""
        insights = []
        
        # Trend insight
        if patterns['trend'] == 'increasing':
            insights.append(
                f"Forecast shows {patterns['trend_description']}, "
                f"suggesting growing demand over the forecast period"
            )
        elif patterns['trend'] == 'decreasing':
            insights.append(
                f"Forecast indicates {patterns['trend_description']}, "
                f"signaling potential declining demand"
            )
        else:
            insights.append(
                "Forecast exhibits stable pattern with minimal trend, "
                "indicating consistent demand levels"
            )
        
        # Volatility insight
        if patterns['volatility'] == 'low':
            insights.append(
                "Low volatility suggests predictable patterns, "
                "enabling confident planning decisions"
            )
        elif patterns['volatility'] == 'high':
            insights.append(
                f"High volatility (CV: {patterns['coefficient_of_variation']:.1f}%) "
                "indicates significant variation; maintain higher safety buffers"
            )
        
        # Confidence insight
        insights.append(
            f"Model confidence is {confidence['level']}, "
            f"indicating {confidence['description']} predictions"
        )
        
        # Anomaly insight
        if patterns['anomaly_count'] > 0:
            insights.append(
                f"Detected {patterns['anomaly_count']} unusual period(s) "
                "that deviate from expected patterns - review carefully"
            )
        
        return insights[:4]  # Limit to 4 key insights
    
    def _generate_business_implications(
        self,
        patterns: Dict[str, Any],
        confidence: Dict[str, str],
        business_context: Optional[Dict[str, Any]]
    ) -> List[str]:
        """Generate business implications"""
        implications = []
        
        context_type = (business_context or {}).get('type', 'general')
        
        if context_type == 'inventory' or 'inventory' in str(business_context).lower():
            if patterns['trend'] == 'increasing':
                implications.append("Increase inventory levels to meet growing demand")
            implications.append(
                f"Maintain {patterns['volatility']} volatility buffer in safety stock"
            )
            implications.append("Review reorder points based on updated forecast")
        
        elif context_type == 'budget' or 'budget' in str(business_context).lower():
            total = sum([patterns['mean']] * 30)  # Approximate
            implications.append(f"Budget for approximately {total:.0f} total units")
            implications.append("Allocate contingency based on forecast uncertainty")
        
        elif context_type == 'production' or 'capacity' in str(business_context).lower():
            implications.append(
                f"Plan capacity for peak demand of {patterns['max']:.0f} units"
            )
            implications.append(
                f"Average production target: {patterns['mean']:.0f} units per period"
            )
        
        else:
            # General implications
            implications.extend([
                "Use forecast to align supply chain operations",
                f"Plan for average demand of {patterns['mean']:.0f} units per period",
                "Monitor actual vs forecast performance regularly"
            ])
        
        return implications[:3]
    
    def _identify_risk_factors(
        self,
        patterns: Dict[str, Any],
        confidence: float
    ) -> List[str]:
        """Identify risk factors"""
        risks = []
        
        if confidence < 0.6:
            risks.append(
                "Lower model confidence - results should be validated with domain experts"
            )
        
        if patterns['volatility'] == 'high':
            risks.append(
                "High forecast volatility increases risk of stock-outs or overstocking"
            )
        
        if patterns['anomaly_count'] > 0:
            risks.append(
                f"{patterns['anomaly_count']} anomalous period(s) detected - "
                "investigate potential causes"
            )
        
        if patterns['trend'] in ['increasing', 'decreasing']:
            risks.append(
                "Significant trend present - external factors may amplify or reverse trajectory"
            )
        
        # Generic risks
        risks.extend([
            "Market volatility and unexpected external events",
            "Changes in customer behavior or competitive landscape"
        ])
        
        return risks[:4]
    
    def _generate_recommendations(
        self,
        patterns: Dict[str, Any],
        confidence: Dict[str, str],
        business_context: Optional[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Monitoring recommendation
        if confidence['level'] in ['medium', 'moderate', 'low']:
            recommendations.append({
                'priority': 'high',
                'action': 'Implement weekly forecast monitoring',
                'detail': 'Track actual vs predicted values to validate accuracy'
            })
        
        # Volatility-based recommendation
        if patterns['volatility'] == 'high':
            recommendations.append({
                'priority': 'high',
                'action': 'Increase safety stock buffers',
                'detail': f"Maintain {patterns['coefficient_of_variation']:.0f}% additional buffer"
            })
        
        # Trend-based recommendation
        if patterns['trend'] == 'increasing':
            recommendations.append({
                'priority': 'medium',
                'action': 'Scale up capacity planning',
                'detail': f"Prepare for {patterns['trend_change_pct']:.1f}% demand growth"
            })
        elif patterns['trend'] == 'decreasing':
            recommendations.append({
                'priority': 'medium',
                'action': 'Optimize inventory levels',
                'detail': 'Reduce excess stock in anticipation of declining demand'
            })
        
        # Generic recommendations
        recommendations.extend([
            {
                'priority': 'medium',
                'action': 'Document forecast assumptions',
                'detail': 'Record business context and external factors for future reference'
            },
            {
                'priority': 'low',
                'action': 'Schedule forecast review',
                'detail': 'Establish regular cadence for forecast updates and refinements'
            }
        ])
        
        return recommendations[:4]


# Convenience function for quick interpretations
def interpret_forecast_quick(
    forecast_result: Dict[str, Any],
    analysis_result: Dict[str, Any],
    nvidia_api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Quick interpretation without initializing service
    
    Args:
        forecast_result: Forecast output
        analysis_result: Analysis output
        nvidia_api_key: Optional API key
    
    Returns:
        Interpretation results
    """
    service = LLMInterpretationService(nvidia_api_key=nvidia_api_key)
    return service.interpret_forecast(forecast_result, analysis_result)


# Example usage
if __name__ == "__main__":
    # Mock data for testing
    mock_forecast = {
        'values': [100 + i + (i % 7) * 5 for i in range(30)],
        'confidence_intervals': {
            'upper': [110 + i + (i % 7) * 5 for i in range(30)],
            'lower': [90 + i + (i % 7) * 5 for i in range(30)]
        }
    }
    
    mock_analysis = {
        'combined_summary': {'confidence': 0.75},
        'selected_model': {
            'model_name': 'Prophet',
            'confidence': 0.75,
            'reason': 'Best for daily data with seasonality'
        }
    }
    
    # Initialize service
    service = LLMInterpretationService()
    
    # Generate interpretation
    interpretation = service.interpret_forecast(
        mock_forecast,
        mock_analysis,
        business_context={'type': 'inventory', 'product': 'Widget A'}
    )
    
    # Display results
    print("\n" + "="*60)
    print("FORECAST INTERPRETATION")
    print("="*60 + "\n")
    print(interpretation['summary'])
    print("\n📊 Key Statistics:")
    print(json.dumps(interpretation['forecast_statistics'], indent=2))
    print("\n💡 Key Insights:")
    for insight in interpretation['key_insights']:
        print(f"  • {insight}")
    print("\n⚠️ Risk Factors:")
    for risk in interpretation['risk_factors']:
        print(f"  • {risk}")
    print("\n✅ Recommended Actions:")
    for rec in interpretation['recommended_actions']:
        print(f"  [{rec['priority'].upper()}] {rec['action']}: {rec['detail']}")